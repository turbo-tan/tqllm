#!/usr/bin/env python3
"""Which CUDA kernels have the same machine code in two builds, and which changed, per GPU architecture.

  kernel_diff.py snapshot BUILD -o a.json   read every object of a build (or one library / program / .cubin file)
  kernel_diff.py diff a.json b.json         compare two snapshots (or two builds: it takes the snapshots itself)
      [--json FILE] [--arch 86 120] [--all] [-q]

A snapshot is small, so one build directory serves both commits: build, snapshot, check out the other commit, build,
snapshot. Exit code of diff: 0 all kernels the same, 1 something changed, 2 the comparison could not be made.

The device code comes out of the objects with `cuobjdump -xelf all` (CUDA Binary Utilities: a cubin is an ELF file, the
code of kernel K is its section .text.K). The sections are compared as bytes, not as disassembled text. Of each kernel:
.text.K and its relocations, .nv.info.K (parameters, launch bounds, stack), registers and stack size from .nv.info, the
size of .nv.shared.K, .nv.constant*.K, and on sm_100 or newer the second copy the driver may finalize (.nv.capmerc.*,
.nv.merc.*); of every section also its alignment and flags, of every symbol its place, size and kind. A .cubin that holds no
kernel counts as one entry of its object. sm_120 and sm_120a are one architecture and different code.

Left out, because it differs without a meaning: section order, section and symbol numbers, file offsets, debug sections, the
notes with the compiler's version and options (a different toolkit is reported, not hidden), the per-compile hash nvcc puts
into the names of unnamed namespaces and static variables, and ptxas's running number of a division routine. Conservative: a
section this tool does not know, a constant or global variable of the file, device functions that were not inlined, and on
sm_100 or newer the ISA class of the file (.nv.compat) are shared by all kernels of the object, so a change there marks all of
them as changed.

What "same" does not say: host code (launch shape, arguments, which kernel is called) is not device code. For object files
diff therefore lists the objects whose host code differs as well. PTX is not compared, only machine code: a card whose
architecture is not in the build runs the PTX. cuBLAS is not looked at. Of a build directory only the objects of the current
build graph (Ninja or Makefiles) count, so an object left over from a deleted source is not read; both builds must be finished.
"""
import argparse, collections, concurrent.futures, hashlib, json, os, pathlib, re, shutil, struct, subprocess, sys, tempfile

VERSION = 2
# nvcc's per-compile names: _GLOBAL__N__<hash>_<n>_<file, n characters>_<hash of the file, or its first global symbol>
# [_<process id>], the same with _INTERNAL_; in C++ names with the length in front, in others (__nv_static_...) without
UNNAMED = re.compile(rb"(_GLOBAL__N_|_INTERNAL)_[0-9a-f]{8}_(\d+)_")
FILE_TAG = re.compile(rb"_[0-9a-f]{8}_(\d+)_")
# parts of a C++ name that hold digits and are no identifier: literals, substitutions, parameters, arrays, vectors
OTHER_DIGITS = re.compile(rb"L_Z|L[a-z]n?[0-9a-f]+E|S[0-9A-Z]*_|TL?\d*_|A\d*_|Dv\d+_|fp\d*_|fL\d+p\d*_|U[tl]\d*_|E\d*_|0")
IGNORED = re.compile(r"\.(debug_|rela?\.debug_|nv\.merc\.(rela?\.)?debug_|nv_debug|shstrtab|strtab|symtab|note\.nv\.|nv\.merc\.symtab)")
KERNEL_PART = re.compile(r"\.(text|nv\.info|nv\.shared|nv\.local|nv\.constant\d+|nv\.capmerc\.text|"
                         r"nv\.merc\.(?:nv\.info|text|nv\.shared|nv\.constant\d+)|(?:nv\.merc\.)?rela?\.text|"
                         r"(?:nv\.merc\.)?rela?\.nv\.constant\d+)\.(.+)", re.S)
SHT_REL, SHT_RELA, SHT_NOBITS, SHT_SYMTAB = 9, 4, 8, 2
SHT_MERC_RELA = 0x70000082
SHN_ABS = 0xfff1
NO_KERNEL = "(device code or data without a kernel)"
PARAM_CBANK = 0x0a      # EIATTR_PARAM_CBANK: symbol number of .nv.constant0.K, offset, size


class Bad(Exception):
    pass


def norm_mangled(name):
    """a C++ name (_Z...) read identifier by identifier: digits inside one identifier never count as the next one's length"""
    out, at, kept, literal = [], 2, 0, False
    while at < len(name):
        c = name[at:at + 1]
        if c.isdigit() and c != b"0":
            digits = re.compile(rb"\d+").match(name, at)
            start, end = digits.end(), digits.end() + int(digits[0])
            if literal and name[start:start + 1] == b"E":  # the value of an enum: L<type><number>E
                at, literal = start, False
                continue
            if end > len(name):
                break  # not a form this reads: the rest stays as it is
            m = UNNAMED.match(name, start, end)
            stop = m.end() + int(m[2]) + 1 if m else 0
            if m and stop <= end and name[stop - 1:stop] == b"_":
                out += [name[kept:at], b"N", m[1], b"#_", m[2], b"_", name[m.end():stop], b"#"]
                kept = end
            at = end
            continue
        m = OTHER_DIGITS.match(name, at)
        literal = literal or (c == b"L" and not m)
        at = m.end() if m else at + 1
    return b"".join(out) + name[kept:]


def norm_plain(name):
    """any other name: the hashes around a file name of the stated length"""
    out, at = [], 0
    for m in FILE_TAG.finditer(name):
        stop = m.end() + int(m[1])
        if m.start() < at or name[stop:stop + 1] != b"_":
            continue
        tail = re.compile(rb"_[0-9a-f]{8}(?![0-9A-Za-z])(_\d+(?![0-9A-Za-z]))?").match(name, stop)
        out += [name[at:m.start()], b"_#_", m[1], b"_", name[m.end():stop], b"_#"]
        at = tail.end() if tail else stop
    return b"".join(out) + name[at:]


def norm(name):
    """a symbol or section name, or data that holds such names, without nvcc's per-compile hashes (str or bytes)"""
    if isinstance(name, str):
        return norm(name.encode()).decode("utf-8", "replace")
    if not FILE_TAG.search(name):
        return name

    def word(m):
        if not FILE_TAG.search(m[0]):
            return m[0]
        cxx = m[0].find(b"_Z")
        return norm_plain(m[0]) if cxx < 0 else norm_plain(m[0][:cxx]) + norm_mangled(m[0][cxx:])

    return re.sub(rb"\w+", word, name)


def norm_helper(name):
    """also without ptxas's running number of a division or square root routine inside a kernel ($__internal_3_$...)"""
    return re.sub(r"\$__internal_\d+_\$", "$__internal_#_$", norm(name))


def digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        b = p if isinstance(p, bytes) else repr(p).encode()
        h.update(struct.pack("<Q", len(b)) + b)
    return h.hexdigest()[:16]


class Elf:
    """the little of ELF64 (little endian) the comparison needs"""

    def __init__(self, data):
        if data[:6] != b"\x7fELF\x02\x01":
            raise Bad("not a 64-bit little-endian ELF file")
        self.d = data
        self.machine, = struct.unpack_from("<H", data, 18)
        self.flags, = struct.unpack_from("<I", data, 48)
        shoff, = struct.unpack_from("<Q", data, 40)
        size, count, names = struct.unpack_from("<HHH", data, 58)
        raw = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * size) for i in range(count)] if shoff else []
        if shoff and count == 0:  # more sections than the header can say: the count is in section 0
            count = struct.unpack_from("<IIQQQQIIQQ", data, shoff)[5]
            raw = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * size) for i in range(count)]
        if names == 0xffff:
            names = raw[0][6]
        self.sec = [dict(name="", type=r[1], flags=r[2], off=r[4], size=r[5], link=r[6], info=r[7], align=r[8], ent=r[9]) for r in raw]
        for s, r in zip(self.sec, raw):
            s["name"] = self.string(raw[names][4] + r[0])
        self.tables = {}

    def string(self, at):
        return self.d[at:self.d.index(b"\0", at)].decode("utf-8", "replace")

    def data(self, s):
        return b"" if s["type"] == SHT_NOBITS else self.d[s["off"]:s["off"] + s["size"]]

    def symbols(self, index):
        """[(name, value, section number, type and binding, other, size)] of the symbol table in section `index`"""
        if index not in self.tables:
            s = self.sec[index]
            strings = self.sec[s["link"]]["off"]
            out = []
            for n, info, other, shndx, value, size in struct.iter_unpack("<IBBHQQ", self.data(s)):
                name = self.string(strings + n) if n else ""
                if not name and info & 15 == 3 and shndx < len(self.sec):  # a section symbol
                    name = self.sec[shndx]["name"]
                out.append((name, value, shndx, info, other, size))
            self.tables[index] = out
        return self.tables[index]

    def relocations(self, s, alias=None):
        """[(offset, type, symbol, value, addend)] with names in place of symbol numbers; `alias` renames one symbol"""
        syms = self.symbols(s["link"])
        rela = s["type"] in (SHT_RELA, SHT_MERC_RELA)
        out = []
        for r in struct.iter_unpack("<QQq" if rela else "<QQ", self.data(s)):
            if r[1] >> 32 >= len(syms):
                raise Bad(f"{s['name']}: symbol number out of range")
            name, value, shndx, *_ = syms[r[1] >> 32]
            out.append((r[0], r[1] & 0xffffffff, norm_helper(name.replace(alias, "<self>") if alias else name), value if shndx else -1,
                        r[2] if rela else 0))
        return sorted(out)


def nv_info(data):
    """entries (format, attribute, payload) of a .nv.info section: format 4 has a 16-bit size, the others 2 bytes"""
    at = 0
    while at < len(data):
        if at + 4 > len(data):
            raise Bad(".nv.info: cut off")
        fmt, attr, val = struct.unpack_from("<BBH", data, at)
        if fmt == 4:
            if at + 4 + val > len(data):
                raise Bad(".nv.info: cut off")
            yield fmt, attr, data[at + 4:at + 4 + val]
            at += 4 + val
        elif fmt in (1, 2, 3):
            yield fmt, attr, data[at + 2:at + 4]
            at += 4
        else:
            raise Bad(f".nv.info: unknown entry format {fmt}")


def read_cubin(data, variant=""):
    """{"kernels": {name: digest}, "size": {name: code bytes}, "toolkit": text} of one cubin; variant: "a" for sm_120a"""
    e = Elf(data)
    if e.machine != 190:
        raise Bad("not a CUDA ELF file")
    symtab = next((i for i, s in enumerate(e.sec) if s["type"] == SHT_SYMTAB), None)
    syms = e.symbols(symtab) if symtab is not None else []
    merc = next((i for i, s in enumerate(e.sec) if s["name"] == ".nv.merc.symtab"), None)
    merc_syms = e.symbols(merc) if merc is not None else []
    texts = [s["name"][len(".text."):] for s in e.sec if s["name"].startswith(".text.")]
    with_info = {s["name"][len(".nv.info."):] for s in e.sec if s["name"].startswith(".nv.info.")}
    # a kernel is a function with its own parameter block; everything else in .text.* is a function that was not inlined
    params = {m[1] for s in e.sec if (m := re.fullmatch(r"\.nv\.constant0\.(.+)", s["name"], re.S))}
    kernels = [t for t in texts if t in with_info and t in params]
    number = {s["name"]: i for i, s in enumerate(e.sec)}
    known, parts, module, toolkit = set(kernels), collections.defaultdict(list), [], []

    def info_part(s, name, table):
        for fmt, attr, val in nv_info(e.data(s)):
            if fmt == 4 and attr == PARAM_CBANK and len(val) == 8:
                n, = struct.unpack_from("<I", val)
                sym = table[n][0] if n < len(table) else f"symbol {n}"
                val = (norm(sym.replace(name, "<self>")), val[4:])
            parts[name].append((s["name"][:-len(name)], fmt, attr, val))

    for i, s in enumerate(e.sec):
        name = s["name"]
        if not name:
            continue
        if name == ".note.nv.tkinfo":
            toolkit = [t.decode() for t in re.findall(rb"[ -~]{4,}", e.data(s))]
        if IGNORED.match(name):
            continue
        m = KERNEL_PART.fullmatch(name)
        k = m[2] if m and m[2] in known else None
        # alignment (of shared memory: where the dynamic part begins), flags (sm_70: the number of barriers)
        (parts[k] if k else module).append(("section", norm(name[:-len(k)] if k else name), s["align"], s["flags"], s["type"]))
        if name in (".nv.info", ".nv.merc.nv.info"):  # per function: registers, stack, frame, with the symbol number first
            table = syms if name == ".nv.info" else merc_syms
            for fmt, attr, val in nv_info(e.data(s)):
                n = struct.unpack_from("<I", val)[0] if fmt == 4 and len(val) >= 4 else -1
                sym = table[n][0] if 0 <= n < len(table) else ""
                if sym in known:
                    parts[sym].append((name, fmt, attr, val[4:]))
                elif sym:
                    # an entry of a kernel's helper symbol (a local function, a label): counted for the kernel it is in
                    where = table[n][2]
                    sect = e.sec[where]["name"] if where < len(e.sec) else ""
                    owner = KERNEL_PART.fullmatch(sect)
                    row = (name, fmt, attr, norm_helper(sym.replace(owner[2], "<self>") if owner else sym), val[4:])
                    (parts[owner[2]] if owner and owner[2] in known else module).append(row)
                else:
                    module.append((name, fmt, attr, val))
        elif k and "nv.info." in name:
            info_part(s, k, merc_syms if name.startswith(".nv.merc.") else syms)
        elif s["type"] in (SHT_REL, SHT_RELA, SHT_MERC_RELA):
            (parts[k] if k else module).append((norm(name[:-len(k)] if k else name), e.relocations(s, k)))
        elif name == ".nv.callgraph":  # pairs of symbol numbers
            rows = []
            for a, b in struct.iter_unpack("<II", e.data(s)):
                rows.append(tuple(norm(syms[x][0]) if 0 < x < len(syms) else x for x in (a, b)))
            module.append((name, sorted(map(repr, rows))))
        else:
            data = e.data(s)
            if k and name.startswith(".nv.capmerc.text.") and data[:4] == struct.pack("<I", number.get(".text." + k, 0)):
                data = data[4:]  # the section number of .text.K comes first
            body = (s["size"], s["type"] == SHT_NOBITS, data)
            if k:
                # sh_info of a code section: barriers and registers in the top byte, the symbol number below
                parts[k].append((name[:-len(k)], s["info"] >> 24 if ".text." in name else 0, *body))
            else:
                module.append((norm(name), *body))
    # variables, functions and labels: place, size, kind (st_other: managed memory, kernel entry)
    for table in (syms, merc_syms):
        for name, value, shndx, info, other, size in table:
            if not name or info & 15 == 3:
                continue
            sect = e.sec[shndx]["name"] if shndx < len(e.sec) else ""
            owner = KERNEL_PART.fullmatch(sect)
            k = owner[2] if owner and owner[2] in known else None
            home = norm(sect[:-len(k)] if k else sect)
            (parts[k] if k else module).append(("symbol", table is merc_syms, norm_helper(name.replace(k, "<self>") if k else name),
                                                value, home, info, other, size))
    module.append(("file", variant, e.flags))
    mod = digest(*sorted(map(repr, module)))
    names = {k: norm(k) for k in kernels}
    twice = [n for n, c in collections.Counter(names[k] for k in kernels).items() if c > 1]
    if twice:
        raise Bad(f"two kernels have the same name without the compiler's hashes: {twice[0]}")
    out = {names[k]: digest(mod, *sorted(map(repr, parts[k]))) for k in kernels}
    size = {names[k]: next(s["size"] for s in e.sec if s["name"] == ".text." + k) for k in kernels}
    if not kernels:
        out, size = {NO_KERNEL: mod}, {NO_KERNEL: 0}  # device data or functions alone: compared as one entry
    return {"kernels": out, "size": size, "toolkit": " ".join(toolkit)}


def host_digest(data):
    """the host part of an object file: every loaded section but the embedded device code and the unwind tables"""
    e = Elf(data)
    out = []
    skip = re.compile(r"\.(rela?\.)?(nv_fatbin|nvFatBinSegment|eh_frame|comment|note)|\.rela?\.debug")
    for s in e.sec:
        if skip.match(s["name"]) or s["name"] == "__nv_module_id":
            continue
        if s["type"] in (SHT_REL, SHT_RELA):
            out.append((norm(s["name"]), e.relocations(s)))
        elif s["flags"] & 2:  # SHF_ALLOC
            out.append((norm(s["name"]), s["align"], s["flags"], s["size"] if s["type"] == SHT_NOBITS else norm(e.data(s))))
    return digest(*sorted(map(repr, out)))


def arch_of(filename):
    """("120", "a") of ...sm_120a.cubin: one architecture, but the two variants are different code"""
    m = re.search(r"sm_(\d+)([a-z]*)\.", filename)
    if not m:
        raise Bad(f"{filename}: no architecture in the name")
    return m[1], m[2]


def read_object(path, cuobjdump):
    """(device {arch: cubins}, host digest or None) of one object, library, program or .cubin file"""
    if path.suffix == ".cubin":
        arch, variant = arch_of(path.name)
        return {arch: [read_cubin(path.read_bytes(), variant)]}, None
    out = collections.defaultdict(list)
    data = path.read_bytes()
    device = b".nv_fatbin" in data or b"__nv_relfatbin" in data
    if device:
        with tempfile.TemporaryDirectory(prefix="kernel_diff_") as d:
            r = subprocess.run([cuobjdump, "-all", "-xelf", "all", str(path.resolve())], cwd=d, capture_output=True, text=True)
            files = sorted(pathlib.Path(d).iterdir())
            if r.returncode or len(files) != r.stdout.count("Extracting ELF"):
                if "does not contain device code" not in r.stdout + r.stderr:
                    raise Bad(f"{path}: cuobjdump failed: {(r.stderr or r.stdout).strip()[:300]}")
            for f in files:
                arch, variant = arch_of(f.name)
                out[arch].append(read_cubin(f.read_bytes(), variant))
    relocatable = data[:4] == b"\x7fELF" and struct.unpack_from("<H", data, 16)[0] == 1
    return dict(out), host_digest(data) if relocatable else None


def active_objects(build):
    """the object files the build graph names (an object of a deleted or renamed source stays on the disk); None: no CMake build"""
    ninja, cmake = build / "build.ninja", build / "CMakeCache.txt"
    if ninja.exists():
        text = re.sub(r"\$\n\s*", "", "\n".join(p.read_text() for p in [ninja, *build.glob("CMakeFiles/impl-*.ninja")]))
        outputs = (re.split(r"(?<!\$):", m[1])[0] for m in re.finditer(r"^build (.*)$", text, re.M))
        return {re.sub(r"\$(.)", r"\1", o) for line in outputs for o in re.split(r"(?<!\$) ", line) if o.endswith(".o")}
    if (build / "Makefile").exists() and cmake.exists():
        out = set()
        for p in build.rglob("build.make"):
            out |= {m[1].replace("\\ ", " ") for m in re.finditer(r"^((?:[^\s:#]|\\ )+\.o):", p.read_text(), re.M)}
        return {str(pathlib.Path(o)) for o in out}
    if cmake.exists():
        raise Bad(f"{build}: a CMake build without build.ninja or Makefile: which objects are current is unknown")
    return None


def snapshot(build, cuobjdump="cuobjdump", jobs=0):
    build = pathlib.Path(build)
    stale, missing = [], []
    if build.is_dir():
        files = sorted(p for p in build.rglob("*") if p.suffix in (".o", ".cubin") and p.is_file() and "CMakeScratch" not in p.parts
                       and "CompilerIdCUDA" not in p.parts)
        active = active_objects(build)
        if active is not None:
            stale = [p for p in files if p.suffix == ".o" and str(p.relative_to(build)) not in active]
            files = [p for p in files if p not in set(stale)]
            missing = sorted(o for o in active if o.endswith(".cu.o") and not (build / o).exists())
        keys = [re.sub(r"(^|/)CMakeFiles/", r"\1", str(p.relative_to(build))) for p in files]
        keys = [re.sub(r"\.sm_\d+a?\.cubin$", "", k) for k in keys]  # one object, one file per architecture
    else:
        files, keys = [build], ["program"]
    if not files or not files[0].exists():
        raise Bad(f"{build}: no object files (build first)")
    if any(p.suffix != ".cubin" for p in files) and not shutil.which(cuobjdump):
        raise Bad("cuobjdump not found (CUDA toolkit; --cuobjdump PATH)")
    objects, toolkits, host = collections.defaultdict(dict), set(), {}
    with concurrent.futures.ThreadPoolExecutor(jobs or os.cpu_count()) as pool:
        for key, (device, host_part) in zip(keys, pool.map(lambda p: read_object(p, cuobjdump), files)):
            if host_part:
                host[key] = host_part
            for arch, cubins in device.items():
                row = objects[key].setdefault(arch, collections.defaultdict(list))  # a .cubin file per variant: one object
                for c in cubins:
                    toolkits.add(c["toolkit"])
                    for k, dig in c["kernels"].items():
                        row[k].append(f"{dig}:{c['size'][k]}")
    return {"kernel_diff": VERSION, "toolkits": sorted(toolkits), "objects": {o: {a: {k: sorted(v) for k, v in sorted(row.items())} for a, row in by.items()} for o, by in objects.items()},
            "host": host,
            "stale": [str(p.relative_to(build)) for p in stale], "missing": missing,
            "no_code": sorted(k for k in host if k.endswith(".cu.o") and k not in objects)}


def load(path, cuobjdump="cuobjdump", jobs=0):
    p = pathlib.Path(path)
    if p.suffix == ".json":
        s = json.loads(p.read_text())
        if s.get("kernel_diff") != VERSION:
            raise Bad(f"{path}: not a snapshot of this version of the tool")
        return s
    return snapshot(p, cuobjdump, jobs)


def compare(a, b, archs=None):
    """{"archs": {arch: {"same": n, "changed" / "added" / "removed": [[object, kernel]], "moved": [[old, new]]}}, "host": {...}}"""
    out = {}
    if set(a["missing"]) != set(b["missing"]):
        odd = sorted(set(a["missing"]) ^ set(b["missing"]))
        raise Bad(f"{len(odd)} CUDA objects are built in one of the two builds only (first: {odd[0]}): finish both builds")
    every = {x for s in (a, b) for o in s["objects"].values() for x in o}
    absent = sorted(set(archs or ()) - every)
    if absent:
        raise Bad(f"sm_{absent[0]} is in neither build")
    for arch in sorted(every, key=int):
        if archs and arch not in archs:
            continue
        old, new = ({(o, k): v for o, by in s["objects"].items() for k, v in by.get(arch, {}).items()} for s in (a, b))
        if not old or not new:
            raise Bad(f"sm_{arch} is in one of the two builds only: build both for the same architectures, or use --arch")
        same = [x for x in old if x in new and old[x] == new[x]]
        changed = sorted(x for x in old if x in new and old[x] != new[x])
        added, removed = sorted(new.keys() - old.keys()), sorted(old.keys() - new.keys())
        by_code = collections.defaultdict(list)  # a new kernel with exactly the code of one that went away: moved or renamed
        for x in added:
            by_code[tuple(new[x])].append(x)
        moved = []
        for x in removed:  # one to one: the second new kernel with the same code stays "added"
            if by_code[tuple(old[x])]:
                moved.append((x, by_code[tuple(old[x])].pop(0)))
        gone, targets = {m[0] for m in moved}, {m[1] for m in moved}
        out[arch] = {"same": sum(k != NO_KERNEL for _, k in same), "changed": [list(x) for x in changed],
                     "added": [list(x) for x in added if x not in targets],
                     "removed": [list(x) for x in removed if x not in gone],
                     "moved": [[list(x), list(y)] for x, y in moved]}
    if not out:
        raise Bad("no CUDA kernels in these builds" if not every else "none of the chosen architectures is in the builds")
    ha, hb = a["host"], b["host"]
    host = {"changed": sorted(o for o in ha if o in hb and ha[o] != hb[o]), "added": sorted(hb.keys() - ha.keys()),
            "removed": sorted(ha.keys() - hb.keys()), "same": sum(ha[o] == hb.get(o) for o in ha)}
    return {"kernel_diff": VERSION, "archs": out, "host": host, "toolkit_differs": a["toolkits"] != b["toolkits"],
            "stale": sorted({*a["stale"], *b["stale"]}), "missing": sorted(a["missing"]),
            "no_code": sorted({*a["no_code"], *b["no_code"]})}


def differs(result):
    return any(r[c] for r in result["archs"].values() for c in ("changed", "added", "removed", "moved"))


def demangle(names):
    names = list(names)
    tool = shutil.which("c++filt") or shutil.which("cu++filt")
    if not tool or not names:
        return {n: n for n in names}

    def whole(m):  # a name norm() shortened, long enough again for the demangler
        name = f"{m[1]}_{'0' * 8}{m[2]}{'0' * 8}"
        return f"{len(name)}{name}"

    text = "\n".join(re.sub(r"N(_GLOBAL__N_|_INTERNAL)#(_\d+_\w+?_)#", whole, n) for n in names)
    r = subprocess.run([tool], input=text, capture_output=True, text=True)
    lines = r.stdout.splitlines()
    return dict(zip(names, lines)) if len(lines) == len(names) else {n: n for n in names}


def short(text):
    """a demangled kernel without return type and argument list: ns::kernel<args>"""
    depth, end = 0, len(text)
    for i, ch in enumerate(text):
        depth += (ch == "<") - (ch == ">")
        if ch == "(" and depth == 0 and not text.startswith("(anonymous", i) and i:
            end = i
            break
    head = text[:end]
    return head[5:] if head.startswith("void ") else head


def report(result, every=False):
    names = {x[1] for r in result["archs"].values() for c in ("changed", "added", "removed") for x in r[c]}
    names |= {x[1] for r in result["archs"].values() for m in r["moved"] for x in m}
    text = {k: short(v) for k, v in demangle(sorted(names)).items()}
    for arch, r in result["archs"].items():
        print(f"sm_{arch}: same {r['same']}, changed {len(r['changed'])}, added {len(r['added'])}, removed {len(r['removed'])}, "
              f"moved {len(r['moved'])} (same code, other name or file)")
    rows = collections.defaultdict(list)  # a line per kernel template and object, with its architectures
    for arch, r in result["archs"].items():
        for c in ("changed", "added", "removed"):
            for o, k in r[c]:
                rows[c, o, text[k] if every else text[k].split("<")[0]].append((arch, k))
        for (o, k), (o2, k2) in r["moved"]:
            f = (lambda t: t) if every else (lambda t: t.split("<")[0])
            rows["moved", o, f"{f(text[k])} -> {f(text[k2])} ({o2})"].append((arch, k))
    for (c, o, name), hits in sorted(rows.items()):
        n = collections.Counter(a for a, _ in hits)
        print(f"  {c:8}{name}  [{', '.join(f'sm_{a}' + (f' x{m}' if m > 1 else '') for a, m in n.items())}]  {o}")
    h = result["host"]
    if h["same"] or h["changed"] or h["added"] or h["removed"]:
        print(f"host code of the objects: same {h['same']}, changed {len(h['changed'])}, added {len(h['added'])}, "
              f"removed {len(h['removed'])}")
        for c in ("changed", "added", "removed"):
            for o in h[c]:
                print(f"  host {c:8}{o}")
    if result["toolkit_differs"]:
        print("note: the two builds come from different CUDA toolkits or compiler options")
    for c, what in (("stale", "objects on the disk that no target builds any more (not compared)"),
                    ("missing", "CUDA objects that neither build has (not compared)"),
                    ("no_code", "CUDA objects without machine code, for example PTX only (not compared)")):
        if result[c]:
            print(f"note: {len(result[c])} {what}, first: {result[c][0]}")
    print("Not compared: PTX in the objects (used on a card without machine code of its own), cuBLAS, launch shapes and arguments.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot", help="write the kernels of one build to a small file")
    s.add_argument("build")
    s.add_argument("-o", "--output", required=True)
    d = sub.add_parser("diff", help="compare two snapshots or builds")
    d.add_argument("old")
    d.add_argument("new")
    d.add_argument("--json", help="also write the result to this file (input of kernel_tests.py plan)")
    d.add_argument("--arch", nargs="+", help="only these architectures, e.g. 86 120")
    d.add_argument("--all", action="store_true", help="list each template instantiation, not one line per kernel")
    d.add_argument("-q", "--quiet", action="store_true", help="exit code only")
    for x in (s, d):
        x.add_argument("--cuobjdump", default="cuobjdump")
        x.add_argument("-j", "--jobs", type=int, default=0)
    a = p.parse_args(argv)
    try:
        if a.cmd == "snapshot":
            snap = snapshot(a.build, a.cuobjdump, a.jobs)
            pathlib.Path(a.output).write_text(json.dumps(snap, indent=0, sort_keys=True) + "\n")
            count = collections.Counter(x for o in snap["objects"].values() for x, ks in o.items() for k in ks if k != NO_KERNEL)
            print(f"{a.output}: {len(snap['objects'])} objects with device code; kernels "
                  + ", ".join(f"sm_{x} {n}" for x, n in sorted(count.items(), key=lambda t: int(t[0]))))
            return 0
        result = compare(load(a.old, a.cuobjdump, a.jobs), load(a.new, a.cuobjdump, a.jobs), a.arch and [x.replace("sm_", "") for x in a.arch])
    except (Bad, OSError, ValueError, KeyError, IndexError, struct.error) as err:
        print(f"kernel_diff.py: {type(err).__name__ + ': ' if not isinstance(err, Bad) else ''}{err}", file=sys.stderr)
        return 2
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(result, indent=1) + "\n")
    if not a.quiet:
        report(result, a.all)
    return int(differs(result))


if __name__ == "__main__":
    sys.exit(main())
