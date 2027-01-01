#!/usr/bin/env python3
"""Tree hygiene checks that need no build (CI job `lint`, ctest `tree_hygiene`, scripts/hooks/pre-commit).

- text files: no trailing whitespace, no CR line endings, a final newline, no tabs in code
- code and scripts: ASCII only (AGENTS.md: write -, ->, x, ... instead of unicode punctuation); files that need other
  characters (tokenizer tests) are listed in tests/ascii_allowlist.txt
- src/: every file name unique (AGENTS.md rule 8: includes name the file only)
- size budget: a source file stays under MAX_LINES; the larger ones today are in tests/size_allowlist.txt with their
  line count, which may only shrink (a file that grows past its entry fails, and so does an entry that no longer applies)
- byte-exact upstream copies (tests/verbatim_files.txt) are not checked

Usage: check_tree.py [--staged] [FILE ...]   (no arguments: every tracked file; --staged: the files in the index)
"""
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_LINES = 2000
SKIP = ("third_party/", "archive/", "licenses/")
CODE = (".cpp", ".hpp", ".cu", ".cuh", ".hip", ".h", ".c", ".inc", ".mm", ".m", ".comp", ".metal", ".py", ".sh", ".cmake", ".ps1")
TEXT = CODE + (".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".html", ".css", ".js", ".jinja")
SOURCE = (".cpp", ".hpp", ".cu", ".cuh", ".hip", ".h", ".c", ".inc", ".mm", ".m", ".comp", ".metal")
NAMED = ("CMakeLists.txt", "Dockerfile", "Makefile")


def tracked(staged):
    cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"] if staged else ["git", "ls-files"]
    return [f for f in subprocess.check_output(cmd, cwd=ROOT, text=True).splitlines() if f and not f.startswith(SKIP)]


def in_git_tree():
    return subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def allowlist(name):
    p = ROOT / "tests" / name
    rows = [ln.split("#")[0].strip() for ln in p.read_text().splitlines()] if p.exists() else []
    return [r for r in rows if r]


def is_text(f):
    return f.endswith(TEXT) or pathlib.PurePath(f).name in NAMED


def read(f, staged):
    if staged:
        return subprocess.run(["git", "show", f":{f}"], cwd=ROOT, capture_output=True).stdout
    return (ROOT / f).read_bytes()


def check_file(f, raw, ascii_ok):
    bad = []
    if b"\r" in raw:
        bad.append(f"{f}: CR line endings")
    if raw and not raw.endswith(b"\n"):
        bad.append(f"{f}: no newline at the end")
    text = raw.decode("utf-8", "replace")
    code = f.endswith(CODE) or pathlib.PurePath(f).name in NAMED
    for n, line in enumerate(text.split("\n"), 1):
        if line != line.rstrip(" \t"):
            bad.append(f"{f}:{n}: trailing whitespace")
        if code and "\t" in line and not f.endswith(".go"):
            bad.append(f"{f}:{n}: tab")
        if code and f not in ascii_ok:
            ch = next((c for c in line if ord(c) > 127), None)
            if ch:
                bad.append(f"{f}:{n}: non-ASCII {ch!r} (U+{ord(ch):04X}); use ASCII or list the file in tests/ascii_allowlist.txt")
    return bad


def check_tree(files):
    """whole-tree rules: unique names under src/, the size budget"""
    bad = []
    seen = {}
    for f in files:
        if f.startswith("src/") and f.endswith(SOURCE):
            name = pathlib.PurePath(f).name
            if name in seen:
                bad.append(f"{f}: same file name as {seen[name]} (AGENTS.md rule 8: names are unique under src/)")
            seen.setdefault(name, f)
    budget = {}
    for row in allowlist("size_allowlist.txt"):
        path, _, cap = row.rpartition(" ")
        budget[path.strip()] = int(cap)
    sizes = {f: (ROOT / f).read_bytes().count(b"\n") for f in files if f.endswith(SOURCE) and (ROOT / f).exists()}
    for f, n in sorted(sizes.items()):
        cap = budget.get(f, MAX_LINES)
        if n > cap:
            why = f"its entry in tests/size_allowlist.txt is {cap}" if f in budget else f"the limit is {MAX_LINES}"
            bad.append(f"{f}: {n} lines, {why}: split it (or move code out) instead of growing it")
    for f, cap in budget.items():
        if f not in sizes:
            bad.append(f"tests/size_allowlist.txt: {f} does not exist any more: remove the entry")
        elif sizes[f] <= MAX_LINES:
            bad.append(f"tests/size_allowlist.txt: {f} is {sizes[f]} lines, under {MAX_LINES}: remove the entry")
        elif sizes[f] < cap:
            bad.append(f"tests/size_allowlist.txt: {f} shrank to {sizes[f]} lines: lower its entry from {cap}")
    return bad


def main(argv):
    staged = "--staged" in argv
    named = [a for a in argv if not a.startswith("--")]
    if not named and not in_git_tree():  # a source archive (release tarball, git archive) has no file list to check
        print("tree hygiene: skipped (not a git checkout)")
        return 77
    files = named or tracked(staged)
    ascii_ok = set(allowlist("ascii_allowlist.txt"))
    verbatim = set(allowlist("verbatim_files.txt"))
    bad = []
    for f in files:
        if f.startswith(SKIP) or not is_text(f) or f in verbatim:
            continue
        if not staged and not (ROOT / f).is_file():
            continue
        bad += check_file(f, read(f, staged), ascii_ok)
    if not named:
        bad += check_tree(tracked(False))
    for b in bad[:200]:
        print("TREE:", b)
    if len(bad) > 200:
        print(f"TREE: ... {len(bad) - 200} more")
    print("tree hygiene:", f"FAIL ({len(bad)})" if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
