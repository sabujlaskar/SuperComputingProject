"""Check that a backend in bench.py computes correct attention, and show which GPU kernels it runs.

Usage (on a GPU node): python verify.py fa1    or    python verify.py fa2
"""
import math
import sys

import torch
from torch.profiler import ProfilerActivity, profile

import flash_attn
from bench import make_kernel

BATCH, SEQLEN, HEADS, DIM = 2, 1024, 4, 64
SEED = 0


def reference():
    """Plain attention in float32, from the same random inputs make_kernel creates."""
    torch.manual_seed(SEED)
    q, k, v = (torch.randn(BATCH, SEQLEN, HEADS, DIM, device="cuda", dtype=torch.float16)
               .float().transpose(1, 2) for _ in range(3))  # (B, H, N, D)
    probs = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(DIM), dim=-1)
    return (probs @ v).transpose(1, 2)  # (B, N, H, D)


def main():
    backend = sys.argv[1]
    torch.manual_seed(SEED)
    kernel = make_kernel(backend, BATCH, SEQLEN, HEADS, DIM)
    ref = reference()

    out = kernel()
    if backend == "standard":
        out = out.transpose(1, 2)  # (B, H, N, D) -> (B, N, H, D)
    out = out.reshape(ref.shape).float()
    error = ((out - ref).norm() / ref.norm()).item()

    print("flash_attn", flash_attn.__version__, "from", flash_attn.__file__)
    print(f"relative error vs float32 reference: {error:.2e}")

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        kernel()
        torch.cuda.synchronize()
    print(prof.key_averages().table(row_limit=15, max_name_column_width=100))

    if not error < 1e-2:
        raise SystemExit("FAIL: output does not match the reference")
    print("PASS: output matches the reference")


if __name__ == "__main__":
    main()
