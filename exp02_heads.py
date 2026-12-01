"""Experiment 2: number of heads (causal).

    python exp02_heads.py --flash fa1     (venv_fa1)
    python exp02_heads.py --flash fa2     (venv_fa2)

Results: results/<flash>_heads.csv
"""
from exp_common import main
from measure import run_pair

NAME = "heads"


def run(session):
    """Experiment 2: number of heads (causal)."""
    heads_list = (1, 4, 8, 16, 32, 64)
    batch, seqlen, dim, causal = 8, 4096, 64, True
    for heads in heads_list:
        run_pair(session, "heads", batch=batch, seqlen=seqlen, heads=heads, dim=dim,
                 causal=causal, tile="default")


if __name__ == "__main__":
    main(NAME, run)
