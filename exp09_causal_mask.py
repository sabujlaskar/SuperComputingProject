"""Experiment 9: causal mask off and on, same shapes.

    python exp09_causal_mask.py --flash fa1     (venv_fa1)
    python exp09_causal_mask.py --flash fa2     (venv_fa2)

Results: results/<flash>_causal_mask.csv
"""
from exp_common import main
from measure import run_pair

NAME = "causal_mask"


def run(session):
    """Experiment 9: causal mask off and on, same shapes."""
    causal_modes = (False, True)
    seqlens = (512, 2048, 8192, 32768)
    batches = (1, 8)
    dims = (64, 128)
    heads = 8
    for dim in dims:
        for seqlen in seqlens:
            for batch in batches:
                for causal in causal_modes:
                    run_pair(session, "causal_mask", batch=batch, seqlen=seqlen, heads=heads,
                             dim=dim, causal=causal, tile="default")


if __name__ == "__main__":
    main(NAME, run)
