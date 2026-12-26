#!/usr/bin/env bash
# Fast checks (about 2 s without a build): tree hygiene, the flag and debug-key registries, source layering, the
# public-tree / private-path rules and the build budget (tools/build_budget.txt). Run by the pre-commit hook
# (tools/dev/hooks/pre-commit, staged files only) and by CI (job `lint`). Usage: tools/lint.sh [--staged]
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
rc=0
python3 tools/check_tree.py "$@" || rc=1
python3 tools/gen_flags.py --check || { rc=1; echo "lint: run tools/gen_flags.py after editing config/flags.yaml or config/debug_keys.yaml"; }
python3 -m unittest -q tests/test_layering.py tests/test_model_builds.py tests/test_no_byte_literals.py tests/test_smem_opt_in.py tests/test_kernel_map.py || rc=1
python3 -m unittest -q tests/test_public_tree.py tests/test_no_private_paths.py || {
  rc=1; echo "lint: experiment records, handovers and private paths belong outside this repository"; }
# build budget (AGENTS.md rule 12): launch sites per .cu always; per-object compile time and SASS size when a built Ninja
# dir is there (BUILD_DIR, default build/)
python3 tools/check_build_budget.py --static || rc=1
python3 tools/check_build_budget.py --build-dir "${BUILD_DIR:-build}" --optional || rc=1
if [ $rc = 0 ]; then echo "lint: ok"; else echo "lint: FAIL"; fi
exit $rc
