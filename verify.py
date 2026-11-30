"""Check that a backend in measure.py computes correct attention, and show which GPU kernels it runs.

Usage (on a GPU node): python verify.py standard|fa1|fa2
Cases: non-causal, causal, grouped-query (not FA-1), head dimension 128, an uneven length and
bf16. The FlashAttention kernel that ran must also have the right data type.
For FA-2, each forced number of KV splits is checked too (1 must use the normal kernel, more
must use the split-KV kernel). In the patched build (venv_fa2_tiles), every compiled
configuration is checked as well.
"""
import math
import re
import sys

import torch
from torch.profiler import ProfilerActivity, profile

import measure

SEED = 0
BASE = {"batch": 2, "seqlen": 1024, "heads": 8, "kv_heads": 8, "dim": 64, "causal": False,
        "precision": "fp16"}
CASES = {
    "non-causal": {},
    "causal": {"causal": True},
    "grouped-query": {"kv_heads": 2},
    "causal grouped-query": {"kv_heads": 2, "causal": True},
    "causal, dim 128": {"dim": 128, "causal": True},
    "causal, uneven length": {"seqlen": 1000, "causal": True},
    "bf16, causal": {"precision": "bf16", "causal": True},
    "bf16, dim 128": {"precision": "bf16", "dim": 128},
}


def reference(batch, seqlen, heads, kv_heads, dim, causal, precision):
    """Plain attention in float32, from the same random inputs make_kernel creates."""
    torch.manual_seed(SEED)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    q, k, v = (torch.randn(batch, seqlen, n, dim, device=measure.DEVICE, dtype=dtype)
               .float().transpose(1, 2) for n in (heads, kv_heads, kv_heads))  # (B, H, N, D)
    k, v = (x.repeat_interleave(heads // kv_heads, dim=1) for x in (k, v))
    scores = q @ k.transpose(-1, -2) / math.sqrt(dim)
    if causal:
        future = torch.ones(seqlen, seqlen, dtype=torch.bool, device=scores.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    return (torch.softmax(scores, dim=-1) @ v).transpose(1, 2)  # (B, N, H, D)


def check(backend, shape, num_splits="default"):
    """Return (kernel function, relative error against the reference)."""
    torch.manual_seed(SEED)
    kernel = measure.make_kernel(backend, **shape, num_splits=num_splits)
    ref = reference(**shape)
    out = kernel()
    if backend == "standard":
        out = out.transpose(1, 2)  # (B, H, N, D) -> (B, N, H, D)
    out = out.reshape(ref.shape).float()
    return kernel, ((out - ref).norm() / ref.norm()).item()


def tile_choices(backend):
    """The default, plus the configurations compiled into a patched FA-2."""
    if backend != "fa2":
        return ["default"]
    import flash_attn
    return ["default"] + getattr(flash_attn, "TILE_CHOICES", [])


def main():
    backend = sys.argv[1]
    if backend != "standard":
        print("flash_attn", measure.flash_attn_version(backend))
    failed = False
    runs = [(choice, "default") for choice in tile_choices(backend)]
    if backend == "fa2":
        runs += [("default", num_splits) for num_splits in (1, 2, 4, 8, 16, 32)]
    for choice, num_splits in runs:
        tile, q_in_regs, share_qk = choice, False, False
        if choice != "default":  # "M,N,warps,q_in_regs,share_qk"
            tile = choice.rsplit(",", 2)[0]
            q_in_regs, share_qk = (flag == "1" for flag in choice.split(",")[3:])
        measure.set_tile(backend, tile, q_in_regs, share_qk)
        for name, changes in CASES.items():
            shape = dict(BASE, **changes)
            if backend == "fa1" and shape["kv_heads"] != shape["heads"]:
                print(f"SKIP {name}: FA-1 has no grouped-query attention")
                continue
            kernel, error = check(backend, shape, num_splits)
            ok = error < 1e-2  # also False for NaN
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                kernel()
                torch.cuda.synchronize()
            names = [e.key for e in prof.key_averages() if "fmha" in e.key or "flash_" in e.key]
            if choice != "default":  # the kernel that ran must have the requested template values
                wanted = r"Flash_fwd_kernel_traits<" + "".join(
                    rf"\D*{number}," for number in [shape["dim"], *tile.split(",")])
                for flag in (q_in_regs, share_qk):  # printed as true/false or (bool)1/(bool)0
                    wanted += rf"\s*(?:{str(flag).lower()}|\(bool\){int(flag)}),"
                ok = ok and any(re.search(wanted, n) for n in names)
            if num_splits != "default":  # 1 split is the normal kernel, more is the split-KV one
                ok = ok and bool(names) and any("splitkv" in n for n in names) == (num_splits > 1)
            if backend != "standard":  # kernel names carry the data type (..._bfloat16... for bf16)
                ok = ok and any("bfloat16" in n for n in names) == (shape["precision"] == "bf16")
            failed |= not ok
            label = name if choice == "default" else f"config {choice}, {name}"
            if num_splits != "default":
                label = f"num_splits {num_splits}, {name}"
            print(f"{'PASS' if ok else 'FAIL'} {label}: relative error {error:.2e}")
            if (choice == "default" and num_splits == "default") or not ok:
                for n in names:
                    print("     kernel:", n)
    if failed:
        raise SystemExit("FAIL: wrong output or wrong kernel, see above")


if __name__ == "__main__":
    main()
