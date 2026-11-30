"""Average the repeats of each experiment. Prints CSV.

    python summarize.py results/*/results.csv > summary.csv
"""
import csv
import statistics
import sys

KEYS = ["experiment", "backend", "batch", "seqlen", "heads", "kv_heads", "dim", "causal",
        "repeats", "warmup_s", "min_window_s",
        "tile_m", "tile_n", "warps", "q_in_regs", "share_qk", "num_splits", "precision", "phase"]
METRICS = ["ms_per_call", "joules_per_call", "avg_power_w", "total_energy_j", "sm_clock_mhz",
           "mem_clock_mhz", "max_temp_c", "power_cap_fraction"]


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in KEYS), []).append(row)

    for key, group in sorted(groups.items()):
        ok = [r for r in group if r["status"] == "ok"]
        out = dict(zip(KEYS, key))
        out["ok_runs"] = len(ok)
        out["comment"] = "; ".join(sorted({r["status"] for r in group if r["status"] != "ok"}))
        for m in METRICS:
            values = [float(r[m]) for r in ok if r[m] != ""]
            out[m + "_mean"] = statistics.mean(values) if values else ""
            out[m + "_std"] = statistics.stdev(values) if len(values) > 1 else ""
        yield out


def write_summary(paths, out):
    """Summarize the results files into `out` (a path or an open file)."""
    if isinstance(out, str):
        with open(out, "w", newline="") as f:
            return write_summary(paths, f)
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    fields = KEYS + ["ok_runs", "comment"]
    fields += [m + s for m in METRICS for s in ("_mean", "_std")]
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summarize(rows))


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python summarize.py results.csv [more.csv ...]")
    write_summary(sys.argv[1:], sys.stdout)


if __name__ == "__main__":
    main()
