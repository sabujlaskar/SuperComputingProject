"""Experiment 1: sequence length x batch size (causal).

    python exp01_seqlen_batch.py --flash fa1     (venv_fa1)
    python exp01_seqlen_batch.py --flash fa2     (venv_fa2)

Results: results/<flash>_seqlen_batch.csv
"""
from exp_common import main
from measure import run_pair

NAME = "seqlen_batch"


def run(session):
    """Experiment 1: sequence length x batch size (causal)."""
    seqlens = (512, 1024, 2048, 4096, 8192, 16384, 32768)
    batches = (1, 2, 4, 8, 16, 32)
    heads, dim, causal = 8, 64, True
    for seqlen in seqlens:
        for batch in batches:
            run_pair(session, "seqlen_batch", batch=batch, seqlen=seqlen, heads=heads,
                     dim=dim, causal=causal, tile="default")


if __name__ == "__main__":
    main(NAME, run)
