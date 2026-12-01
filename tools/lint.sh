#!/usr/bin/env bash
# Fast checks that need no build (about 2 s): tree hygiene, the flag and debug-key registries, source layering, and the
# public-tree / private-path rules. Run by the pre-commit hook (tools/dev/hooks/pre-commit, staged files only) and by CI
# (job `lint`). Usage: tools/lint.sh [--staged]
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
rc=0
python3 tools/check_tree.py "$@" || rc=1
python3 tools/gen_flags.py --check || { rc=1; echo "lint: run tools/gen_flags.py after editing config/flags.yaml or config/debug_keys.yaml"; }
python3 -m unittest -q tests/test_layering.py || rc=1
python3 -m unittest -q tests/test_public_tree.py tests/test_no_private_paths.py || {
  rc=1; echo "lint: experiment records, handovers and private paths belong outside this repository"; }
if [ $rc = 0 ]; then echo "lint: ok"; else echo "lint: FAIL"; fi
exit $rc
