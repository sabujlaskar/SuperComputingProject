"""Experiment 10: prefill, decode and training (forward and backward).

    python exp10_phases.py --flash fa1     (venv_fa1)
    python exp10_phases.py --flash fa2     (venv_fa2)

seqlen is the sequence length; for decode it is the number of cached keys.

Results: results/<flash>_phases.csv
"""
from exp_common import main
from measure import run_pair

NAME = "phases"


def run(session):
    """Experiment 10: prefill, decode and training (forward and backward)."""
    phases = ("prefill", "decode", "training")
    seqlens = (512, 2048, 8192, 32768)
    batches = (1, 8)
    dims = (64, 128)
    heads = 8
    for dim in dims:
        for seqlen in seqlens:
            for batch in batches:
                for phase in phases:
                    causal = phase != "decode"  # in decode, the one query sees every key
                    run_pair(session, "phases", batch=batch, seqlen=seqlen,
                             heads=heads, dim=dim, causal=causal, tile="default", phase=phase)


if __name__ == "__main__":
    main(NAME, run)
