# FITQ Conformance Vectors

Synthetic binary `.fitq` conformance files and their `fitq-golden/1` expectations (`EXPECTED.json`). All weights are
deterministically generated synthetic data; no model weights or machine-specific paths are included.

## Files

| File | Coverage |
|---|---|
| `rows.fitq` | Lookup tables in `int8row` (`u` in `[0..255]`, `q = u - 128`) and `packedrow` across all seven code types (`t2`-`t6`), including `d % 32 == 0` tail rings (`d = 160` and `d = 32`) with zero pad bits |
| `ends.fitq` | Embedding, output layer (`plain8` and `packed`), and drafting-layer matrices with explicit 4-key `meta.names` (`embedding`, `experts`, `head`, `layers`) |
| `drafter.fitq` | Synthetic speculative drafter (`meta.drafter.target` pairing by `model_type` + `config_sha256`), rotated linear matrices, and exact norms/codebooks |
| `EXPECTED.json` | Expected decoded values and SHA-256 digests in `fitq-golden/1` format |

## Verification

Run the independent Python + NumPy reader from the repository root:

```bash
python3 reader2/fitq_golden.py --check vectors/EXPECTED.json
```

## `EXPECTED.json` Schema (`fitq-golden/1`)

```json
{
  "format": "fitq-golden/1",
  "files": {
    "<entry>": {
      "file_sha256": "...",
      "bytes": 12345,
      "source_files": {"...": {"bytes": 123, "sha256": "..."}},
      "tensors": {"<tensor or signs name>": {"...": "..."}}
    }
  }
}
```

- `<entry>`: path relative to `EXPECTED.json` (a `.fitq` file or a model folder holding a single `*.fitq` file).
- Per-tensor fields (little-endian fp32, row-major; standard base64 with padding):
  - `packed`, `plain8`: `kind`, `shape`, `rotated_f32_sha256`, `first16_rotated` (bit-exact in rotated basis),
    `orig_f32_sha256`, `first16_orig`, `orig_f32_b64` (original basis checked against the per-row rule of `FORMAT.md` section 7.4).
  - `int8row`, `packedrow`: `kind`, `code` (`packedrow` code name or `null`), `shape`, `values_f32_sha256`, `first16`.
  - `exact`: `kind`, `dtype` (`FORMAT.md` section 5.4 name), `shape`, `raw_sha256` (raw `data` part bytes).
  - `signs`: `kind`, `n`, `block`, `neg_sha256` (sha256 of one byte per sign, `1` = -1, `0` = +1), `first16_neg`.
