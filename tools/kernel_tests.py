#!/usr/bin/env python3
"""Which tests run which CUDA kernels, and from that the tests to run first after a kernel change.

Record, once per GPU architecture, beside a run that happens anyway (the evening's full ctest, tools/gate.sh, a server run):

  g++ -std=c++17 -O2 -fPIC -shared -I$CUDA/include tools/dev/kernel_trace.cpp -o libkernel_trace.so -ldl
  mkdir traces
  CUDA_INJECTION64_PATH=$PWD/libkernel_trace.so TQLLM_KERNEL_TRACE_DIR=$PWD/traces tools/gate.sh --build build --env-file FILE
  TQLLM_KERNEL_TRACE_LABEL="model:<name>" CUDA_INJECTION64_PATH=... build/tqserve ...      (a model run that is no ctest)
  kernel_tests.py collect --traces traces --build build -o map-86.json

Plan, for the result of `kernel_diff.py diff OLD NEW --json diff.json`:

  kernel_tests.py plan diff.json map-70.json map-86.json map-120.json map-121.json

The plan is the order of work for a change in progress, not a smaller gate: the full suite still runs every evening and
before a merge or release, and no test is removed or skipped because of it. Its rules, per architecture:

- a changed, removed or moved kernel: every test and model run that launched it, by its old name;
- no such test, a new kernel, or no map for the architecture: run everything;
- a kernel in a program of its own that a ctest starts: those tests; any other program, a benchmark or plugin: run everything;
- tests and model runs without a complete record are always in the list: a gpu test that launched nothing (skipped, no model
  file, another process did the work), a process that was killed, graph calls that do not name their kernel.

What it cannot see: a test that launches a kernel may not check its result; which path an engine takes depends on the card's
memory, the model file and the options, so a record is one card's; changed host code (kernel_diff.py lists those objects:
choose their tests by the table in docs/ARCHITECTURE.md); and speed.
"""
import argparse, collections, json, pathlib, re, subprocess, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kernel_diff import demangle, norm, short  # noqa: E402

VERSION = 2


def read_trace(text):
    """{"argv": [own command, parent's, ...], "label": str or None, "kernels": {(arch, name)}, "unknown": {arch}, "ended": bool}"""
    out = {"argv": [], "label": None, "kernels": set(), "unknown": set(), "ended": False}
    lines = text.split("\n")
    if lines and lines[-1]:  # the process died while it wrote: the half line names no kernel
        lines.pop()
    for ln in lines:
        kind, _, rest = ln.partition(" ")
        if kind == "p":
            out["argv"].append(rest.split("\t"))
        elif kind == "l":
            out["label"] = rest
        elif kind == "k":
            arch, _, name = rest.partition(" ")
            out["kernels"].add((arch, norm(name)))
        elif kind == "?":
            out["unknown"].add(rest)
        elif kind == "e":
            out["ended"] = True
        elif ln:
            raise ValueError(f"unknown line {ln[:80]!r}")
    return out


def is_command(argv, command):
    """argv of a process is this ctest command, also when the system put an interpreter in front of a script"""
    def same(a):
        return len(a) == len(command) and a[1:] == command[1:] and pathlib.PurePath(a[0]).name == pathlib.PurePath(command[0]).name
    return bool(command) and any(same(argv[i:]) for i in range(min(3, len(argv))))


def collect(traces, ctest):
    """the map of one or more recorded runs; `ctest` is the output of ctest --show-only=json-v1"""
    tests = {}
    for t in ctest["tests"]:
        labels = next((p["value"] for p in t.get("properties", []) if p["name"] == "LABELS"), [])
        command = t.get("command") or []
        tests[t["name"]] = {"gpu": "gpu" in labels, "program": pathlib.PurePath(command[0]).name if command else "", "command": command}
    kernels = collections.defaultdict(lambda: collections.defaultdict(set))
    seen, unknown, stray = collections.defaultdict(set), collections.defaultdict(set), []
    for t in traces:
        who = []
        for argv in t["argv"]:  # the process itself first, then its parents up to ctest
            who = [n for n, x in tests.items() if is_command(argv, x["command"])]
            if who:
                break
        if not who and t["label"]:
            who = ["run:" + t["label"]]
        if not who:
            stray.append(" ".join(t["argv"][0]) if t["argv"] else "?")
            continue
        for arch, name in t["kernels"]:
            kernels[arch][name].update(who)
            seen[arch].update(who)
        for arch in t["unknown"] if t["ended"] else {*t["unknown"], "0"}:  # killed: what it would have launched is not known
            unknown[arch].update(who)
    archs = {arch: {"kernels": {k: sorted(v) for k, v in sorted(kernels[arch].items())}, "seen": sorted(seen[arch]),
                    "unknown": sorted(unknown[arch] | unknown["0"])} for arch in sorted(kernels)}
    programs = collections.defaultdict(list)
    for n, x in tests.items():
        programs[x["program"]].append(n)
    return {"kernel_tests": VERSION, "tests": sorted(tests), "gpu": sorted(n for n, x in tests.items() if x["gpu"]), "programs": {k: sorted(v) for k, v in sorted(programs.items())},
            "archs": archs, "stray": sorted(set(stray))}


def merge(maps):
    """{arch: {"kernels", "always", "programs", "tests", ...}}; maps of one architecture are joined, a doubt in one of them stays"""
    out = {}
    for m in maps:
        if m.get("kernel_tests") != VERSION:
            raise ValueError("not a kernel map of this version of the tool")
        for arch, a in m["archs"].items():
            old = out.setdefault(arch, {"kernels": {}, "programs": {}, **{k: set() for k in ("tests", "gpu", "seen", "unknown")}})
            for k, v in a["kernels"].items():
                old["kernels"][k] = sorted({*old["kernels"].get(k, []), *v})
            for k, v in m["programs"].items():
                old["programs"][k] = sorted({*old["programs"].get(k, []), *v})
            for k, v in (("tests", m["tests"]), ("gpu", m["gpu"]), ("seen", a["seen"]), ("unknown", a["unknown"])):
                old[k].update(v)
    for x in out.values():
        x["always"] = (x["gpu"] - x["seen"]) | x["unknown"]
    return out


def plan(diff, maps):
    """{arch: {"everything": [reasons], "tests": [...], "runs": [...], "always": [...], "total": n}}"""
    known, out = merge(maps), {}
    for arch, r in diff["archs"].items():
        work = [(o, k, "changed") for o, k in r["changed"]] + [(o, k, "removed") for o, k in r["removed"]]
        work += [(old[0], old[1], "moved") for old, _ in r["moved"]] + [(o, k, "new") for o, k in r["added"]]
        row = {"everything": [], "tests": set(), "always": [], "runs": [], "total": 0}
        out[arch] = row
        if not work:
            continue
        m = known.get(arch)
        if m is None:
            row["everything"].append(f"no record of the tests on sm_{arch}")
            continue
        row["total"] = len(m["tests"])
        row["always"] = sorted(m["always"])
        for obj, kernel, what in work:
            target = re.match(r"(?:.*/)?([^/]+)\.dir/", obj)
            hits = set(m["kernels"].get(kernel, [])) if what != "new" else set()
            if target:  # compiled into a program that a ctest starts by its name; a library or plugin is never one
                hits |= set(m["programs"].get(target[1], []))
            if not hits:
                row["everything"].append(f"{what} kernel without a known test: {kernel} ({obj})")
            row["tests"] |= hits
    for row in out.values():
        row["runs"] = sorted(t[4:] for t in {*row["tests"], *row["always"]} if t.startswith("run:"))
        row["tests"] = sorted(t for t in row["tests"] if not t.startswith("run:"))
        row["always"] = [t for t in row["always"] if not t.startswith("run:")]
    return out


def pattern(names):
    return "^(" + "|".join(re.escape(n).replace(r"\-", "-") for n in names) + ")$"


def report(result, diff, limit=12):
    for arch, r in result.items():
        if r["everything"]:
            print(f"sm_{arch}: RUN EVERYTHING (full ctest with the model files, every model)")
            shown = r["everything"][:limit]
            names = {m[1]: m[1] for t in shown if (m := re.search(r"test: (\S+) \(", t))}
            text = demangle(names)
            for t in shown:
                m = re.search(r"test: (\S+) \(", t)
                print("  " + (t.replace(m[1], short(text[m[1]])) if m else t))
            if len(r["everything"]) > limit:
                print(f"  and {len(r['everything']) - limit} more")
            if r["tests"]:
                print(f"  start with the {len(r['tests'])} tests known to run the others: ctest -R '{pattern(r['tests'])}'")
            continue
        if not (r["tests"] or r["runs"] or r["always"]):
            print(f"sm_{arch}: no kernel changed, nothing to run for the kernels")
            continue
        both = sorted({*r["tests"], *r["always"]})
        print(f"sm_{arch}: {len(r['tests'])} tests run the changed kernels, {len(set(r['always']) - set(r['tests']))} more have no complete record"
              f" (of {r['total']})")
        if both:
            print(f"  ctest --test-dir build -R '{pattern(both)}' --output-on-failure")
        for x in r["runs"]:
            print(f"  model run: {x}")
    host = diff.get("host", {})
    n = sum(len(host.get(c, [])) for c in ("changed", "added", "removed"))
    if n:
        print(f"host code differs in {n} objects: this plan does not cover it (docs/ARCHITECTURE.md, tests per engine)")
    print("Not covered: PTX code, cuBLAS, what a test checks, and paths that only another card, model file or option takes.")
    print("The full suite still runs every evening and before a merge or release.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="make the map from recorded traces")
    c.add_argument("--traces", required=True, help="TQLLM_KERNEL_TRACE_DIR of the run")
    c.add_argument("--build", required=True, help="the build directory ctest ran in, or a file with ctest --show-only=json-v1")
    c.add_argument("-o", "--output", required=True)
    q = sub.add_parser("plan", help="the tests for a set of changed kernels")
    q.add_argument("diff", help="kernel_diff.py diff --json")
    q.add_argument("maps", nargs="*", help="maps of collect, one or more per architecture")
    q.add_argument("--json", help="also write the plan to this file")
    a = p.parse_args(argv)
    try:
        if a.cmd == "collect":
            b = pathlib.Path(a.build)
            listing = b.read_text() if b.is_file() else subprocess.run(
                ["ctest", "--show-only=json-v1"], cwd=b, capture_output=True, text=True, check=True).stdout
            files = sorted(pathlib.Path(a.traces).glob("*.trace"))
            m = collect([read_trace(f.read_text(errors="replace")) for f in files], json.loads(listing))
            if not m["archs"]:
                raise ValueError(f"{a.traces}: no kernel in {len(files)} trace files")
            pathlib.Path(a.output).write_text(json.dumps(m, indent=0) + "\n")
            for arch, x in m["archs"].items():
                print(f"sm_{arch}: {len(x['kernels'])} kernels, run by {len({t for v in x['kernels'].values() for t in v})} tests and"
                      f" model runs; {len({*m['gpu']} - {*x['seen']} | {*x['unknown']})} tests or runs without a complete record")
            for x in m["stray"]:
                print(f"note: a process that belongs to no ctest and has no label: {x[:150]}")
            return 0
        diff = json.loads(pathlib.Path(a.diff).read_text())
        result = plan(diff, [json.loads(pathlib.Path(x).read_text()) for x in a.maps])
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as err:
        print(f"kernel_tests.py: {err}", file=sys.stderr)
        return 2
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(result, indent=1) + "\n")
    report(result, diff)
    return 0


if __name__ == "__main__":
    sys.exit(main())
