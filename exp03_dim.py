"""Experiment 3: head dimension (causal).

    python exp03_dim.py --flash fa1     (venv_fa1)
    python exp03_dim.py --flash fa2     (venv_fa2)

Results: results/<flash>_dim.csv
"""
from exp_common import main
from measure import run_pair

NAME = "dim"


def run(session):
    """Experiment 3: head dimension (causal)."""
    dims = (32, 64, 128)
    batch, seqlen, heads, causal = 8, 4096, 8, True
    for dim in dims:
        run_pair(session, "dim", batch=batch, seqlen=seqlen, heads=heads, dim=dim,
                 causal=causal, tile="default")


if __name__ == "__main__":
    main(NAME, run)
