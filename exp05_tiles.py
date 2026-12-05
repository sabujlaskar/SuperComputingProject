"""Experiment 5: tile size and warps (FA-2 only, patched build).

    python exp05_tiles.py                (venv_fa2_tiles)

Results: results/fa2_tiles.csv
"""
from exp_common import main
from measure import run_pair

NAME = "tiles"


def run(session):
    """Experiment 5: tile size and warps (FA-2 only, patched build)."""
    # The default is 128,128,4 for head dim 64 and 128,64,4 for head dim 128
    tiles = ("64,64,4", "64,128,4", "64,256,4", "128,64,4", "128,128,4", "256,64,4",
             "128,64,2", "128,128,2", "128,64,8", "128,128,8")  # "M,N,warps"
    seqlens = (512, 2048, 8192, 32768)
    batches = (1, 8)
    dims = (64, 128)
    heads, causal = 8, True  # causal, as in LLMs
    for dim in dims:
        for seqlen in seqlens:
            for batch in batches:
                for tile in tiles:
                    run_pair(session, "tiles", batch=batch, seqlen=seqlen, heads=heads,
                             dim=dim, causal=causal, tile=tile)


if __name__ == "__main__":
    main(NAME, run, flashes=("fa2",))
