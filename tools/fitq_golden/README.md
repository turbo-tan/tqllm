# FITQ Golden Oracle Generator

Generates the `FITQ_GOLDEN_DIR` oracle directory for
`needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw` (`model.fitq` sha256
`ef91c387f3003f36cdcaab18b8b9fbcbb5e8ffcf02da825b2d0b9f2c6a135955`):

- `manifest.json` and `golden/` — consumed by `fitq-golden`, `fitq-kernels`,
  and `fitq-expert-bank`.
- `fixtures/edge.fitq`, `fixtures/edge_EXPECTED.json`, `header_records.json`,
  and `upstream_expected.json` — provenance and synthetic edge-case artifacts
  for cross-checking against upstream `reader2/fitq_golden.py --check`.

Every tensor value is decoded by the upstream reference reader
`Morrowmake/fitq` (`reader2/`) at commit
`b2f7e38d469f0c1752982ed5d3cee2c77318778f` (`v1.0.1`) and cross-checked
against an independent transcription of `FORMAT.md` section 6.6 (`fitq_c99.py`).

## Usage

Requires Python 3.10+ and NumPy.

```sh
git clone https://github.com/Morrowmake/fitq /path/to/upstream-fitq
git -C /path/to/upstream-fitq checkout b2f7e38d469f0c1752982ed5d3cee2c77318778f

python3 tools/fitq_golden/make_golden.py \
    --model-dir /path/to/Qwen4-35B-A3B-FITQ-4.0bpw \
    --upstream-fitq /path/to/upstream-fitq \
    --out-dir /path/to/fitq-oracle

FITQ_MODEL_DIR=/path/to/Qwen4-35B-A3B-FITQ-4.0bpw \
FITQ_GOLDEN_DIR=/path/to/fitq-oracle \
    ctest --test-dir build -R "^(fitq-golden|fitq-kernels|fitq-expert-bank)$"
```
