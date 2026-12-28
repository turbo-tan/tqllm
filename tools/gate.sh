#!/usr/bin/env bash
# Release gate on a GPU box: the full ctest with the model files set, then one record line, so "the model tests ran" is
# written down and not assumed.
#
#   tools/gate.sh [--build DIR] [--env-file FILE] [--model GGUF] [--drafter GGUF] [--draft-vocab TXT] [--env NAME=VALUE ...]
#                 [--record FILE]
#
# --env-file reads NAME=VALUE lines (# comments, ~ expanded; tools/gate.env.example lists every model variable), so
# a box's gate is one command; flags after it override its values.
#
# --model / --drafter / --draft-vocab set TQLLM_TEST_MODEL / _DRAFTER / _DRAFT_VOCAB (values already in the environment
# are kept when a flag is not given); --env sets any other test variable (embedder fixtures, TQLLM_TEST_TOKENS, ...).
# A model test is a registered test whose source reads a model-file variable of tools/gate.env.example (the list of every
# variable the tests read); each is reported as run, skipped, no-model (passed without all its model variables set),
# skip-listed / no-model-available (named in tools/gate_skips.txt) or FAIL.
# A skip is an exit 77, a disabled or missing test, a model test without its model, and a "skipped" line in the output of a
# test that passed. Every skip is printed with its reason; one that tools/gate_skips.txt does not name fails the gate.
# Exit status: 0 when every test passed and no skip is unlisted, 1 otherwise.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLS="$ROOT/tools"
BUILD="$ROOT/build"
RECORD=""
while [ $# -gt 0 ]; do
  case "$1" in
    --build) BUILD=$(cd "$2" && pwd); shift 2 ;;
    --model) export TQLLM_TEST_MODEL="$2"; shift 2 ;;
    --drafter) export TQLLM_TEST_DRAFTER="$2"; shift 2 ;;
    --draft-vocab) export TQLLM_TEST_DRAFT_VOCAB="$2"; shift 2 ;;
    --env) export "${2?--env NAME=VALUE}"; shift 2 ;;
    --env-file)
      while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}; line=${line%"${line##*[![:space:]]}"}
        [ -z "$line" ] && continue
        case "$line" in *=*) export "${line%%=*}=${line#*=}" ;; *) echo "gate.sh: bad line in $2: $line" >&2; exit 2 ;; esac
        v=${line#*=}; [ "${v:0:2}" = "~/" ] && export "${line%%=*}=$HOME/${v:2}"
      done < "$2"; shift 2 ;;
    --record) RECORD="$2"; shift 2 ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "gate.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -f "$BUILD/CTestTestfile.cmake" ] || { echo "gate.sh: no ctest tree in $BUILD (build first)" >&2; exit 2; }
# the source tree the build was configured from (test sources, commit), so a build of another checkout reports its own
SRC=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$BUILD/CMakeCache.txt")
[ -d "$SRC" ] && ROOT="$SRC"
[ -f "$ROOT/tools/gate_skips.txt" ] && TOOLS="$ROOT/tools"  # an older tree has no skip list: use this script's

OUT="$BUILD/gate"
mkdir -p "$OUT"
rm -f "$OUT/junit.xml"
# full output of passed tests: ctest keeps 1 KB by default, which cuts off a "skipped" line
( cd "$BUILD" && ctest -j1 --timeout 3600 --test-output-size-passed 100000000 --output-junit "$OUT/junit.xml" --output-on-failure > "$OUT/ctest.log" 2>&1 )
ctest_rc=$?
( cd "$BUILD" && ctest --show-only=json-v1 > "$OUT/tests.json" )

python3 - "$ROOT" "$OUT" "$ctest_rc" "$RECORD" "$TOOLS" <<'PY'
import json, os, re, socket, subprocess, sys, xml.etree.ElementTree as ET
root, out, ctest_rc, record, tools = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]

# gate.env.example: NAME= (or # NAME=) is a model file its tests need, "# optional: NAME=" one they can do without
needed, known = set(), set()
for l in open(os.path.join(tools, "gate.env.example")):
    if m := re.match(r"(?:# )?(optional: )?([A-Z]\w+)=", l):
        known.add(m[2])
        if not m[1]: needed.add(m[2])
    elif l.startswith("# setting:"): known |= set(l.split()[2:])
READS = re.compile(r"\b(?:(?:getenv|env_(?:bool|int))\(|environ(?:\.get\(|\.pop\(|\[))([^;)\]\n]*)")
def reads(path):
    return {v for a in READS.findall(open(path, errors="replace").read()) for v in re.findall(r"[\"']([A-Za-z_]\w*)[\"']", a)}

# test name -> executable -> its sources in tests/ (add_executable lines of every CMakeLists.txt and .cmake file)
cmake, unknown = "", {}
for d, _, files in os.walk(root):
    rel = "/" + os.path.relpath(d, root)  # of the tree, not of the path it lies in
    if "/build" in rel or "/.git" in rel: continue
    for f in files:
        if f == "CMakeLists.txt" or f.endswith(".cmake"): cmake += open(os.path.join(d, f), errors="replace").read()
        elif f"{rel}/".startswith("/tests/") and re.search(r"\.(cpp|cuh?|hpp|h|mm|py)$", f):
            for v in reads(os.path.join(d, f)) - known: unknown[v] = f
exe_src = {}
for m in re.finditer(r"add_executable\(\s*([\w.-]+)\s+([^)]*)\)", cmake):
    exe_src.setdefault(m[1], []).extend(re.findall(r"tests/[\w./-]+", m[2]))
tests = {t["name"]: t for t in json.load(open(os.path.join(out, "tests.json")))["tests"]}
model_tests = {}  # test name -> the model variables its sources need
for n, t in tests.items():
    cmd = t.get("command") or []
    if not cmd: continue
    srcs = exe_src.get(os.path.splitext(os.path.basename(cmd[0]))[0], []) + ["tests/" + os.path.basename(a) for a in cmd[1:] if a.endswith(".py")]
    used = {v for s in srcs if os.path.isfile(os.path.join(root, s)) for v in reads(os.path.join(root, s)) & needed}
    if used: model_tests[n] = used

def unittest_reasons(n):  # "OK (skipped=2)" does not say why: ask the test again, verbosely
    p = {x["name"]: x["value"] for x in tests.get(n, {}).get("properties", [])}
    r = subprocess.run(tests[n]["command"] + ["-v"], cwd=p.get("WORKING_DIRECTORY"), capture_output=True, text=True, errors="replace")
    return re.findall(r"\bskipped ['\"].*['\"]$", r.stdout + r.stderr, re.M)

status, skips, total, passed, failed = {}, {}, 0, 0, []  # skips: test name -> its skip messages
junit = os.path.join(out, "junit.xml")
for case in ET.parse(junit).getroot().iter("testcase") if os.path.isfile(junit) else []:
    name, total = case.get("name"), total + 1
    text = "".join(e.text or "" for e in case.iter() if e.tag in ("system-out", "skipped"))
    lines = [l.strip() for l in text.splitlines() if re.search(r"(?<![\w/-])skip(s|ped|ping)?(?![\w/-])", l, re.I)]  # not in a path
    notrun = case.find("skipped") is not None or case.get("status") in ("notrun", "disabled")
    if case.find("failure") is not None or case.find("error") is not None or case.get("status") == "fail":
        status[name] = "FAIL"; failed.append(name)
    elif notrun or lines:
        status[name] = "skipped" if notrun else "run"; passed += not notrun
        if any("(skipped=" in l for l in lines) and name in tests: lines = unittest_reasons(name) or lines
        skips[name] = list(dict.fromkeys(lines)) or [text.strip()[-200:] or "no message"]
    else:
        status[name] = "run"; passed += 1
for n in tests.keys() - status.keys(): status[n] = "missing"; skips[n] = ["no result from ctest"]

commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip() or "?"
dirty = "+dirty" if subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip() else ""
def smi(field):
    try: r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"], capture_output=True, text=True)
    except OSError: return []
    return r.stdout.strip().splitlines() if r.returncode == 0 else []
gpu = smi("name")
# a model test that passed without one of its model variables ran without a model
for n, used in model_tests.items():
    unset = sorted(v for v in used if not os.environ.get(v))
    if status.get(n) == "run" and unset: status[n] = "no-model"; skips.setdefault(n, []).append(f"no-model: {', '.join(unset)} not set")

# gate_skips.txt: test | condition of this machine | regex of the skip message | reason
caps = [int(c.replace(".", "")) for c in smi("compute_cap") if re.fullmatch(r"\d+\.\d+", c)]
def holds(cond):
    if cond == "-": return True
    if cond == "no-git": return not os.path.exists(os.path.join(root, ".git"))
    if m := re.fullmatch(r"gpus<(\d+)", cond): return len(gpu) < int(m[1])
    if m := re.fullmatch(r"sm(<|>=)(\d+)", cond): return any((c < int(m[2])) == (m[1] == "<") for c in caps)
    sys.exit(f"gate_skips.txt: unknown condition {cond}")
listed = []
for l in open(os.path.join(tools, "gate_skips.txt")):
    if l.strip() and not l.startswith("#"):
        f = [x.strip() for x in l.split(" | ")]
        if len(f) != 4 or not all(f): sys.exit(f"gate_skips.txt: need test | condition | message | reason: {l.strip()}")
        if holds(f[1]): listed.append(f)
def reason(n, msg): return next((r for t, _, rx, r in listed if t in (n, "*") and re.search(rx, msg)), None)
report, bad = [], []
for n in sorted(skips):
    why = {m: reason(n, m) for m in skips[n]}
    for r in dict.fromkeys(r for r in why.values() if r): report.append(f"  listed   {n}: {r}")
    left = [m for m, r in why.items() if not r]
    if left:
        bad.append(n); report += [f"  UNLISTED {n}: {m[:200]}" for m in left]
        if status[n] == "run": status[n] = "skipped"  # it passed, but not all of it ran
    elif status[n] == "no-model": status[n] = "no-model-available"
    elif status[n] == "skipped": status[n] = "skip-listed"
report += [f"  UNKNOWN VARIABLE {v} in tests/.../{f}: add it to tools/gate.env.example" for v, f in sorted(unknown.items())]

models = " ".join(f"{n}={status.get(n, 'missing')}" for n in sorted(model_tests))
line = (f"GATE {commit}{dirty} {socket.gethostname()} ({gpu[0] if gpu else 'no GPU'}) passed {passed}/{total}"
        f"{' failed ' + ','.join(failed) if failed else ''} | model tests {len(model_tests)}: {models}"
        f" | skips {len(skips)}: listed {','.join(n for n in sorted(skips) if n not in bad) or '-'}; unlisted {','.join(bad) or '-'}")
print("\n".join([line] + report))
if record:
    open(record, "a").write(line + "\n")
sys.exit(0 if ctest_rc == 0 and total and not failed and not bad and not unknown else 1)
PY
