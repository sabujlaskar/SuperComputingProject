"""Experiment 7: split-KV (FA-2 only).

    python exp07_split_kv.py             (venv_fa2)

Split-KV off (1), a chosen number of splits, and FA-2's own choice. Batch 1 and few heads, where
the normal kernel can have too few thread blocks to keep all SMs busy. Prefill and decode; for
decode, seqlen is the number of cached keys.

Results: results/fa2_split_kv.csv
"""
from exp_common import main
from measure import run_pair

NAME = "split_kv"


def run(session):
    """Experiment 7: split-KV off, a chosen number of splits, and FA-2's own choice (FA-2 only)."""
    phases = ("prefill", "decode")
    splits = ("default", 1, 2, 4, 8, 16, 32)
    seqlens = (512, 2048, 8192, 32768)
    heads_list = (1, 8)
    dims = (64, 128)
    batch = 1
    for dim in dims:
        for seqlen in seqlens:
            for heads in heads_list:
                for phase in phases:
                    causal = phase == "prefill"  # in decode, the one query sees every key
                    for num_splits in splits:
                        run_pair(session, "split_kv", batch=batch, seqlen=seqlen,
                                 heads=heads, dim=dim, causal=causal, tile="default",
                                 num_splits=num_splits, phase=phase)


if __name__ == "__main__":
    main(NAME, run, flashes=("fa2",))
