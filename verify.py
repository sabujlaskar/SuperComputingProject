"""Check that a backend in measure.py computes correct attention, and show which GPU kernels it runs.

Usage (on a GPU node): python verify.py standard|fa1|fa2
Cases: non-causal, causal, grouped-query (not FA-1), head dimension 128, an uneven length and
bf16, plus decode steps (one query against a KV cache that gets a new token) and training
(output and gradients). The FlashAttention kernel that ran must also have the right data type.
For FA-2, each forced number of KV splits is checked too, for prefill and decode. In prefill, 1
split must use the normal kernel and more the split-KV kernel. Decode appends to the cache, which
always uses the split-KV kernel; with more than 1 split the combine kernel must run as well. In the patched build (venv_fa2_tiles), every compiled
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
        "precision": "fp16", "phase": "prefill"}
CASES = {
    "non-causal": {},
    "causal": {"causal": True},
    "grouped-query": {"kv_heads": 2},
    "causal grouped-query": {"kv_heads": 2, "causal": True},
    "causal, dim 128": {"dim": 128, "causal": True},
    "causal, uneven length": {"seqlen": 1000, "causal": True},
    "bf16, causal": {"precision": "bf16", "causal": True},
    "bf16, dim 128": {"precision": "bf16", "dim": 128},
    "decode": {"phase": "decode"},
    "decode, dim 128": {"phase": "decode", "dim": 128},
    "decode, grouped-query": {"phase": "decode", "kv_heads": 2},
    "decode, bf16": {"phase": "decode", "precision": "bf16"},
    "training": {"phase": "training"},
    "training, causal": {"phase": "training", "causal": True},
    "training, dim 128": {"phase": "training", "dim": 128, "causal": True},
    "training, grouped-query": {"phase": "training", "kv_heads": 2, "causal": True},
    "training, bf16": {"phase": "training", "precision": "bf16", "causal": True},
}


def reference(batch, seqlen, heads, kv_heads, dim, causal, precision, phase):
    """Plain attention in float32, from the same random inputs make_kernel creates.

    Returns [output], or for training [output, grad of q, grad of k, grad of v], all (B, N, H, D).
    """
    torch.manual_seed(SEED)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]

    def rand(length, n_heads):  # the same order of calls as in make_kernel
        x = torch.randn(batch, length, n_heads, dim, device=measure.DEVICE, dtype=dtype)
        return x.float().transpose(1, 2)  # (B, H, N, D)

    q_len = 1 if phase == "decode" else seqlen
    q, k, v = rand(q_len, heads), rand(seqlen, kv_heads), rand(seqlen, kv_heads)
    if phase == "training":
        grad = rand(seqlen, heads)
        q, k, v = (x.contiguous().requires_grad_() for x in (q, k, v))
    kk, vv = (x.repeat_interleave(heads // kv_heads, dim=1) for x in (k, v))
    scores = q @ kk.transpose(-1, -2) / math.sqrt(dim)
    if causal:
        future = torch.ones(seqlen, seqlen, dtype=torch.bool, device=scores.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    out = torch.softmax(scores, dim=-1) @ vv
    results = [out]
    if phase == "training":
        results += torch.autograd.grad(out, (q, k, v), grad)
    return [x.detach().transpose(1, 2) for x in results]


def check(backend, shape, num_splits="default"):
    """Return (kernel function, largest relative error against the reference)."""
    torch.manual_seed(SEED)
    kernel = measure.make_kernel(backend, **shape, num_splits=num_splits)
    refs = reference(**shape)
    results = kernel()
    if shape["phase"] != "training":
        results = [results]
    errors = []
    for result, ref in zip(results, refs):
        if backend == "standard":
            result = result.transpose(1, 2)  # (B, H, N, D) -> (B, N, H, D)
        result = result.detach().reshape(ref.shape).float()
        errors.append(((result - ref).norm() / ref.norm()).item())
    return kernel, max(errors)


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
            # training is only measured with the default kernel settings, decode also with splits
            if (shape["phase"] == "training" and (choice, num_splits) != ("default", "default")
                    or shape["phase"] == "decode" and choice != "default"):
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
            if num_splits != "default" and shape["phase"] == "decode":
                ok = (ok and any("splitkv" in n for n in names)
                      and any("splitkv_combine" in n for n in names) == (num_splits > 1))
            elif num_splits != "default":  # 1 split is the normal kernel, more is the split-KV one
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
