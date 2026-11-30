"""Check that a backend in measure.py computes correct attention, and show which GPU kernels it runs.

Usage (on a GPU node): python verify.py standard|fa1|fa2
Cases: non-causal, causal, grouped-query (not FA-1), and head dimension 128.
"""
import math
import sys

import torch
from torch.profiler import ProfilerActivity, profile

import measure

SEED = 0
BASE = {"batch": 2, "seqlen": 1024, "heads": 8, "kv_heads": 8, "dim": 64, "causal": False}
CASES = {
    "non-causal": {},
    "causal": {"causal": True},
    "grouped-query": {"kv_heads": 2},
    "causal grouped-query": {"kv_heads": 2, "causal": True},
    "causal, dim 128": {"dim": 128, "causal": True},
}


def reference(batch, seqlen, heads, kv_heads, dim, causal):
    """Plain attention in float32, from the same random inputs make_kernel creates."""
    torch.manual_seed(SEED)
    q, k, v = (torch.randn(batch, seqlen, n, dim, device=measure.DEVICE, dtype=torch.float16)
               .float().transpose(1, 2) for n in (heads, kv_heads, kv_heads))  # (B, H, N, D)
    k, v = (x.repeat_interleave(heads // kv_heads, dim=1) for x in (k, v))
    scores = q @ k.transpose(-1, -2) / math.sqrt(dim)
    if causal:
        future = torch.ones(seqlen, seqlen, dtype=torch.bool, device=scores.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    return (torch.softmax(scores, dim=-1) @ v).transpose(1, 2)  # (B, N, H, D)


def check(backend, shape):
    """Return (kernel function, relative error against the reference)."""
    torch.manual_seed(SEED)
    kernel = measure.make_kernel(backend, **shape)
    ref = reference(**shape)
    out = kernel()
    if backend == "standard":
        out = out.transpose(1, 2)  # (B, H, N, D) -> (B, N, H, D)
    out = out.reshape(ref.shape).float()
    return kernel, ((out - ref).norm() / ref.norm()).item()


def main():
    backend = sys.argv[1]
    if backend != "standard":
        print("flash_attn", measure.flash_attn_version(backend))
    failed = False
    for name, changes in CASES.items():
        shape = dict(BASE, **changes)
        if backend == "fa1" and shape["kv_heads"] != shape["heads"]:
            print(f"SKIP {name}: FA-1 has no grouped-query attention")
            continue
        kernel, error = check(backend, shape)
        ok = error < 1e-2  # also False for NaN
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: relative error {error:.2e}")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            kernel()
            torch.cuda.synchronize()
        for event in prof.key_averages():
            if "fmha" in event.key or "flash_" in event.key:
                print("     kernel:", event.key)
    if failed:
        raise SystemExit("FAIL: some outputs do not match the reference")


if __name__ == "__main__":
    main()
