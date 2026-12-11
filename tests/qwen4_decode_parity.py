"""Compare two test-mlx-qwen4-decode-parity dumps (reference first). Per step: argmax match, top-2 margin of the
reference, max |diff|, KL(ref || test). Prints the first step whose argmax differs and a summary.
Usage: python3 tests/qwen4_decode_parity.py REF_PREFIX TEST_PREFIX VOCAB"""
import sys

import numpy as np


def load(prefix, vocab):
    lg = np.fromfile(prefix + ".f32", dtype=np.float32).reshape(-1, vocab)
    ids = np.fromfile(prefix + ".ids", dtype=np.uint32)
    return lg, ids


def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


ref, rid = load(sys.argv[1], int(sys.argv[3]))
tst, tid = load(sys.argv[2], int(sys.argv[3]))
n = min(len(ref), len(tst))
if not np.array_equal(rid[:n], tid[:n]):
    print("WARNING: fed ids differ; run the test path with TQLLM_TEST_REF=<ref>.ids")
lr, lt = logsoftmax(ref[:n].astype(np.float64)), logsoftmax(tst[:n].astype(np.float64))
kl = (np.exp(lr) * (lr - lt)).sum(axis=-1)
ar, at = ref[:n].argmax(-1), tst[:n].argmax(-1)
srt = np.sort(ref[:n], axis=-1)
margin = srt[:, -1] - srt[:, -2]
first = next((i for i in range(n) if ar[i] != at[i]), None)
for i in range(n):
    flag = "" if ar[i] == at[i] else "  <- argmax differs"
    print(f"step {i:3d} maxdiff={np.abs(ref[i] - tst[i]).max():9.4f} kl={kl[i]:.6f} margin={margin[i]:7.3f}{flag}")
print(f"steps={n} argmax_agree={(ar == at).mean():.4f} kl_mean={kl.mean():.6f} kl_max={kl.max():.6f} "
      f"first_diff={first}")
