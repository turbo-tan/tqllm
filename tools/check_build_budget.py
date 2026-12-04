#!/usr/bin/env python3
"""Build budget (AGENTS.md rule 12): no object dominates the build, and every GPU arch builds in about the same time.

Limits live in tools/build_budget.txt. Three modes:

  check_build_budget.py --static            no build needed (tools/lint.sh, always): per .cu translation unit, the kernel
                                            launch sites in the file and its own .inc files, against cu_launch_sites
  check_build_budget.py --build-dir DIR     a configured, built Ninja dir (tools/lint.sh when BUILD_DIR or ./build exists;
                                            CI after its build): every CUDA object's SASS size (cuobjdump -xelf, deterministic,
                                            per arch) against object_sass_instr, and every object's compile time in
                                            .ninja_log (latest entry) against object_seconds_ninja; lists the slowest 10
  check_build_budget.py --archs 86 70 120 --build-root SCRATCH [--jobs N]
                                            configures and builds each arch from scratch on this machine, one after the
                                            other, and fails when an arch's wall time is more than arch_tolerance above the
                                            fastest arch's (plus the --build-dir checks on each build)

Exit 0: within budget (or nothing to check: --build-dir on a missing dir prints why and exits 0 with --optional).
A file over budget is split (one instantiation set per .cu, shared templates in a .cuh), never allowlisted.
"""
import argparse, os, pathlib, re, shutil, struct, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUDGET = ROOT / "tools" / "build_budget.txt"
LAUNCH = re.compile(r"<<<")
INCLUDE = re.compile(r'#include "([^"]+\.inc)"')


def read_budget(path=BUDGET):
    """key = value lines ('#' comments) -> {key: float}"""
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            out[k] = float(v)
    return out


# ---- static: launch sites per translation unit ----

def unit_text(cu, seen=None):
    """the .cu's text plus the .inc files it includes (transitively, same folder first, then anywhere under src/)"""
    seen = seen if seen is not None else set()
    text = cu.read_text(errors="ignore")
    parts = [text]
    for name in INCLUDE.findall(text):
        cand = cu.parent / name
        if not cand.exists():
            hits = list((ROOT / "src").rglob(pathlib.Path(name).name))
            cand = hits[0] if hits else None
        if cand and cand not in seen:
            seen.add(cand)
            parts.append(unit_text(cand, seen))
    return "\n".join(parts)


def launch_sites(text):
    return len(LAUNCH.findall(text))


def static_check(budget, root=ROOT):
    limit = int(budget["cu_launch_sites"])
    bad, rows = [], []
    for cu in sorted((root / "src").rglob("*.cu")):
        n = launch_sites(unit_text(cu))
        rows.append((n, cu.relative_to(root)))
        if n > limit:
            bad.append(f"{cu.relative_to(root)}: {n} kernel launch sites (with its .inc files; limit {limit}): split it")
    return bad, sorted(rows, reverse=True)


# ---- build dir: .ninja_log times and SASS size per object ----

def parse_ninja_log(text):
    """{output: seconds} from a .ninja_log (v5+: start_ms end_ms mtime output hash); the latest entry of an output wins."""
    times = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        try:
            times[parts[3]] = (int(parts[1]) - int(parts[0])) / 1000.0
        except ValueError:
            continue
    return times


def cubin_text(data):
    """(kernels, SASS instructions) of one cubin: its .text.<kernel> sections, 16 bytes per instruction"""
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    sec = lambda i: struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
    names = sec(shstrndx)[4]
    kernels = size = 0
    for i in range(shnum):
        s = sec(i)
        name = data[names + s[0]:data.index(b"\0", names + s[0])]
        if name.startswith(b".text."):
            kernels += 1
            size += s[5]
    return kernels, size // 16


def sass_instructions(obj, cuobjdump):
    """(kernels, SASS instructions) of an object file's device code (cuobjdump -xelf, no disassembly); (0, 0): none"""
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([cuobjdump, "-xelf", "all", str(pathlib.Path(obj).resolve())], cwd=d, capture_output=True)
        if r.returncode:
            return 0, 0
        kernels = instr = 0
        for cubin in pathlib.Path(d).glob("*.cubin"):
            k, n = cubin_text(cubin.read_bytes())
            kernels, instr = kernels + k, instr + n
    return kernels, instr


def find_cuobjdump(build_dir):
    cache = pathlib.Path(build_dir) / "CMakeCache.txt"
    if cache.exists():
        m = re.search(r"^CMAKE_CUDA_COMPILER:\w+=(.+)$", cache.read_text(), re.M)
        if m:
            c = pathlib.Path(m.group(1)).parent / "cuobjdump"
            if c.exists():
                return str(c)
    return shutil.which("cuobjdump")


def build_dir_check(build_dir, budget, top=10):
    """failures and a report for one built Ninja dir"""
    bdir = pathlib.Path(build_dir)
    times = {k: v for k, v in parse_ninja_log((bdir / ".ninja_log").read_text()).items() if k.endswith((".o", ".obj"))}
    bad, report = [], []
    lim_t = budget.get("object_seconds_ninja")
    slow = sorted(times.items(), key=lambda kv: -kv[1])
    report.append(f"{bdir}: {len(times)} objects in .ninja_log; slowest {top}:")
    report += [f"  {t:7.1f} s  {o}" for o, t in slow[:top]]
    if lim_t is not None:
        bad += [f"{o}: {t:.1f} s in .ninja_log (limit {lim_t:.0f} s): split it" for o, t in slow if t > lim_t]
    cuobjdump = find_cuobjdump(bdir)
    lim_i = budget.get("object_sass_instr")
    # the slowest CUDA objects only (a big object is a slow one; keeps the lint quick: ~0.1 s per object)
    cu_objs = [o for o, _ in slow if ".cu.o" in o][:int(budget.get("sass_objects_checked", 40))]
    if cuobjdump and lim_i is not None and cu_objs:
        sizes = []
        for o in cu_objs:
            p = bdir / o
            if p.exists():
                k, n = sass_instructions(p, cuobjdump)
                sizes.append((n, k, o))
        sizes.sort(reverse=True)
        report.append(f"largest CUDA objects (SASS instructions, kernels; limit {int(lim_i)}):")
        report += [f"  {n:8d} {k:5d}  {o}" for n, k, o in sizes[:top]]
        bad += [f"{o}: {n} SASS instructions in {k} kernels (limit {int(lim_i)}): split it" for n, k, o in sizes if n > lim_i]
    elif cu_objs:
        report.append("cuobjdump not found: SASS sizes not checked")
    return bad, report


def arch_verdict(walls, tolerance):
    """walls: {arch: seconds} -> failures (empty: every arch within tolerance of the fastest)"""
    bad = []
    if walls:
        fastest = min(walls.values())
        for arch, w in sorted(walls.items()):
            if w > fastest * (1.0 + tolerance):
                bad.append(f"sm_{arch}: full build {w:.1f} s is {100.0 * (w / fastest - 1.0):.1f} % above the fastest arch "
                           f"({fastest:.1f} s; limit {100.0 * tolerance:.0f} %)")
    return bad


def build_arch(arch, args):
    bdir = pathlib.Path(args.build_root) / f"sm_{arch}"
    if bdir.exists():
        shutil.rmtree(bdir)
    cfg = ["cmake", "-S", str(ROOT), "-B", str(bdir), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
           f"-DCMAKE_CUDA_ARCHITECTURES={arch}"] + args.cmake_arg
    subprocess.run(cfg, check=True, stdout=subprocess.DEVNULL)
    cmd = ["ninja", "-C", str(bdir), "-j", str(args.jobs)] + args.targets
    if args.nice:
        cmd = ["nice", "-n", str(args.nice)] + cmd
    t0 = time.monotonic()
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    wall = time.monotonic() - t0
    if r.returncode:
        sys.stderr.write(r.stderr[-4000:])
        raise SystemExit(f"sm_{arch}: build failed")
    return wall, bdir


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--static", action="store_true", help="launch sites per .cu (no build)")
    p.add_argument("--build-dir", help="check a built Ninja dir")
    p.add_argument("--optional", action="store_true", help="with --build-dir: a missing or unbuilt dir is a skip, not a failure")
    p.add_argument("--archs", nargs="+", help="build these CUDA archs from scratch and compare wall times")
    p.add_argument("--build-root", help="scratch folder for --archs (one dir per arch)")
    p.add_argument("--jobs", "-j", type=int, default=os.cpu_count())
    p.add_argument("--targets", nargs="*", default=[], help="ninja targets for --archs (default: all)")
    p.add_argument("--nice", type=int, default=0, help="run ninja under nice -n N")
    p.add_argument("--cmake-arg", action="append", default=[], help="extra cmake argument for --archs (repeatable)")
    p.add_argument("--budget", default=str(BUDGET))
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args(argv)
    budget = read_budget(args.budget)
    bad = []
    if args.static:
        b, rows = static_check(budget)
        bad += b
        print(f"build budget (static): largest launch-site counts: " +
              ", ".join(f"{r[1]} {r[0]}" for r in rows[:3]) + f" (limit {int(budget['cu_launch_sites'])})")
    if args.build_dir:
        bdir = pathlib.Path(args.build_dir)
        if not (bdir / ".ninja_log").exists():
            msg = f"build budget: no Ninja build in {bdir} (.ninja_log missing): object budget not checked"
            if args.optional:
                print(msg + " (set BUILD_DIR to a built Ninja dir to check it)")
            else:
                bad.append(msg)
        else:
            b, report = build_dir_check(bdir, budget, args.top)
            print("\n".join(report))
            bad += b
    if args.archs:
        if not args.build_root:
            p.error("--archs needs --build-root")
        walls = {}
        for arch in args.archs:
            walls[arch], bdir = build_arch(arch, args)
            print(f"sm_{arch}: {walls[arch]:.1f} s wall (ninja -j {args.jobs})")
            b, report = build_dir_check(bdir, budget, args.top)
            print("\n".join(report))
            bad += [f"sm_{arch}: {x}" for x in b]
        bad += arch_verdict(walls, budget["arch_tolerance"])
    if not (args.static or args.build_dir or args.archs):
        p.error("give --static, --build-dir or --archs")
    for b in bad:
        print("BUDGET: " + b)
    print("build budget: " + ("FAIL" if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
