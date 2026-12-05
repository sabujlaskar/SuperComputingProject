"""Experiment 6: Q in registers and shared Q/K memory (FA-2 only, patched build).

    python exp06_smem_modes.py           (venv_fa2_tiles)

Results: results/fa2_smem_modes.csv
"""
from exp_common import main
from measure import run_pair

NAME = "smem_modes"


def run(session):
    """Experiment 6: Q in registers and shared Q/K memory (FA-2 only, patched build)."""
    tiles = ("64,64,4", "128,64,4", "128,128,4")
    modes = ((False, False), (True, False), (True, True))  # (q_in_regs, share_qk)
    seqlens = (512, 2048, 8192, 32768)
    batches = (1, 8)
    dims = (64, 128)
    heads, causal = 8, True
    for dim in dims:
        for seqlen in seqlens:
            for batch in batches:
                for tile in tiles:
                    for q_in_regs, share_qk in modes:
                        run_pair(session, "smem_modes", batch=batch, seqlen=seqlen,
                                 heads=heads, dim=dim, causal=causal, tile=tile,
                                 q_in_regs=q_in_regs, share_qk=share_qk)


if __name__ == "__main__":
    main(NAME, run, flashes=("fa2",))
