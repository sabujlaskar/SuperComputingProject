"""Time and energy of one attention forward pass (non-causal, fp16).

Backends: standard (explicit N x N matmul), fa1, fa2.
fa1 and fa2 need different environments because both packages are named flash_attn.
"""
import argparse
import csv
import math
import os
import time

import torch

from nvml_utils import PowerSampler, energy_mj, gpu_handle


def make_kernel(backend, batch, seqlen, heads, dim):
    def rand():
        return torch.randn(batch, seqlen, heads, dim, device="cuda", dtype=torch.float16)

    q, k, v = rand(), rand(), rand()
    if backend == "standard":
        q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))  # (B, H, N, D)
        def standard():
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim)
            return torch.matmul(torch.softmax(scores, dim=-1), v)

        return standard

    import flash_attn
    major = int(flash_attn.__version__.split(".")[0])
    if major != (1 if backend == "fa1" else 2):
        raise SystemExit(f"{backend} requested but flash_attn {flash_attn.__version__} is installed")

    if backend == "fa2":
        from flash_attn import flash_attn_func
        return lambda: flash_attn_func(q, k, v, causal=False)

    from flash_attn.flash_attn_interface import flash_attn_unpadded_func
    q, k, v = (x.reshape(batch * seqlen, heads, dim) for x in (q, k, v))
    cu = torch.arange(0, (batch + 1) * seqlen, seqlen, device="cuda", dtype=torch.int32)
    return lambda: flash_attn_unpadded_func(q, k, v, cu, cu, seqlen, seqlen, 0.0)


def run_for(kernel, seconds):
    """Call the kernel for at least `seconds`; return (calls, elapsed_s)."""
    calls, start = 0, time.perf_counter()
    while True:
        for _ in range(10):
            kernel()
        torch.cuda.synchronize()
        calls += 10
        elapsed = time.perf_counter() - start
        if elapsed >= seconds:
            return calls, elapsed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["standard", "fa1", "fa2"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seqlen", type=int, default=4096)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--seconds", type=float, default=10.0, help="measured window")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="results.csv")
    a = p.parse_args()

    handle = gpu_handle()
    kernel = make_kernel(a.backend, a.batch, a.seqlen, a.heads, a.dim)

    time.sleep(5)  # let the GPU settle before reading idle power
    with PowerSampler(handle) as idle:
        time.sleep(5)
    run_for(kernel, 5.0)  # warm-up

    new_file = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["backend", "batch", "seqlen", "heads", "dim", "repeat", "calls",
                        "ms_per_call", "joules_per_call", "avg_watts_counter",
                        "avg_watts_sampled", "idle_watts", "torch", "gpu"])
        for rep in range(a.repeats):
            with PowerSampler(handle) as power:
                e0 = energy_mj(handle)
                calls, elapsed = run_for(kernel, a.seconds)
                joules = (energy_mj(handle) - e0) / 1000
            row = [a.backend, a.batch, a.seqlen, a.heads, a.dim, rep, calls,
                   1000 * elapsed / calls, joules / calls, joules / elapsed,
                   power.mean_watts(), idle.mean_watts(), torch.__version__,
                   torch.cuda.get_device_name()]
            w.writerow(row)
            f.flush()
            print(f"{a.backend} N={a.seqlen} rep={rep}: {row[7]:.3f} ms, "
                  f"{row[8]:.4f} J, {row[9]:.1f} W")


if __name__ == "__main__":
    main()
