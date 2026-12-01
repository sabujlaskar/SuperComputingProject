"""Shared start-up for the one-experiment-per-file scripts (exp01_*.py ... exp10_*.py).

Kernels, measuring, the results file and skipping of finished pairs are all reused from
measure.py, which must be in the same folder. Each script only holds its own experiment loop.
Results go to results/<flash>_<name>.csv unless --out is given, so scripts running at the same
time never write to the same file.
"""
import argparse
import os

from measure import Session, flash_attn_version


def main(name, run, flashes=("fa1", "fa2")):
    """Parse the command line, open the session and call run(session)."""
    p = argparse.ArgumentParser(description=run.__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    only_one = len(flashes) == 1
    p.add_argument("--flash", choices=flashes, required=not only_one,
                   default=flashes[0] if only_one else None,
                   help="FlashAttention version to compare with `standard`")
    p.add_argument("--out", help=f"results CSV file, default: results/<flash>_{name}.csv")
    p.add_argument("--repeats", type=int, default=5, help="runs of each configuration")
    p.add_argument("--warmup", type=float, default=5.0, help="seconds before each window")
    p.add_argument("--seconds", type=float, default=10.0, help="minimum measured window")
    args = p.parse_args()
    flash_attn_version(args.flash)  # stop now if the wrong environment is active

    session = Session(args, args.out or os.path.join("results", f"{args.flash}_{name}.csv"))
    run(session)

    if session.failed:
        raise SystemExit(f"{session.failed} pairs failed; see {session.errors} and run again")
