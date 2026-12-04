#!/usr/bin/env python3
"""A plain qwen35 GGUF from a tqSense GGUF (tqsense_format.py), as references for tests:

  tqsense_merge.py TQSENSE.gguf base OUT.gguf    the base alone (every tqsense.* tensor and key dropped, bytes unchanged)
  tqsense_merge.py TQSENSE.gguf MODE OUT.gguf    a causal mode merged: each adapted matrix = dequantised base + B A, stored
                                                 BF16 (or F32 with --f32); the mode's small tensors replace the base's
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("tqsense_format", HERE / "tqsense_format.py")
fmt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fmt)


def dense(t):
    import gguf
    from gguf import quants
    x = np.array(t.data) if t.tensor_type == gguf.GGMLQuantizationType.F32 else quants.dequantize(t.data, t.tensor_type)
    return np.asarray(x, dtype=np.float32).reshape([int(v) for v in reversed(t.shape)])


def copy_fields(rd, w):
    import gguf
    for k, f in rd.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture" or k.startswith(fmt.PREFIX + "."):
            continue
        vt = f.types[0]
        w.add_key_value(k, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)


def merge(src, mode, out, f32=False):
    import gguf
    rd = gguf.GGUFReader(str(src))
    modes = fmt.read_modes(rd)
    if mode != "base":
        if mode not in modes:
            raise ValueError(f"{src}: no mode {mode} (modes: {sorted(modes)})")
        if modes[mode]["kind"] != "causal":
            raise ValueError(f"{mode} is an {modes[mode]['kind']} mode: only causal modes merge into a plain GGUF")
    m = modes.get(mode, {"lora": {}, "values": {}})
    w = gguf.GGUFWriter(str(out), "qwen35", use_temp_file=False)
    copy_fields(rd, w)
    for t in rd.tensors:
        if fmt.parse_name(t.name, modes) is not None:
            continue
        if t.name in m["values"]:
            w.add_tensor(t.name, dense(m["values"][t.name]))
        elif t.name in m["lora"]:
            a, b = (dense(x) for x in m["lora"][t.name])
            x = dense(t) + b @ a
            if f32:
                w.add_tensor(t.name, x)
            else:
                u = x.astype(np.float32).view(np.uint32)
                w.add_tensor(t.name, ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16), raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tqsense", type=Path)
    ap.add_argument("mode", help="base, or a causal mode of the file")
    ap.add_argument("output", type=Path)
    ap.add_argument("--f32", action="store_true", help="merged matrices in F32 instead of BF16")
    a = ap.parse_args()
    merge(a.tqsense, a.mode, a.output, a.f32)
