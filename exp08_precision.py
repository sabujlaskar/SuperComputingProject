"""Experiment 8: precision. fp16 and bf16 are the two data types FlashAttention accepts.

    python exp08_precision.py --flash fa1     (venv_fa1)
    python exp08_precision.py --flash fa2     (venv_fa2)

Results: results/<flash>_precision.csv
"""
from exp_common import main
from measure import run_pair

NAME = "precision"


def run(session):
    """Experiment 8: precision. fp16 and bf16 are the two data types FlashAttention accepts."""
    precisions = ("fp16", "bf16")
    seqlens = (512, 32768)
    batches = (1, 8)
    dims = (64, 128)
    heads, causal = 8, True
    for dim in dims:
        for seqlen in seqlens:
            for batch in batches:
                for precision in precisions:
                    run_pair(session, "precision", batch=batch, seqlen=seqlen, heads=heads,
                             dim=dim, causal=causal, tile="default", precision=precision)


if __name__ == "__main__":
    main(NAME, run)
