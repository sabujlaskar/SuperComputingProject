"""For each workload, find the configuration with the lowest energy among those whose time is
within a tolerance (default 5%) of the fastest one.

    python pareto.py results/fa2_tiles.csv results/fa2_smem_modes.csv results/fa2_split_kv.csv
    python pareto.py                         every results/fa*_*.csv except summary/errors/resources
    python pareto.py --tolerance 0.03 --energy dynamic --out pareto_summary.csv

A workload is one experiment, shape, precision and phase. Its configurations are the tile sizes /
warps / Q-in-registers / shared Q-K memory (experiments 5 and 6) or the number of KV splits
(experiment 7), all measured in the same job, so on the same GPU. The default configuration is
the FlashAttention default tile for the head dimension (128,128,4 for dim 64 and 128,64,4 for
dim 128, as in measure.py) or "default" for the split-KV experiment.

Time and energy of a configuration are the means of its repeats. Energy is `joules_per_call`
(whole board, idle power included) unless --energy dynamic subtracts idle_power_w * time.

How to read the verdict column
  robust        the saving 1 - E_chosen / E_fastest is larger than twice its standard error (from the repeats)
  within noise  the saving may just be noise: re-measure these candidates, interleaved
  fastest=best  the fastest configuration also has the lowest energy
  single        only one configuration was measured
Power cap columns (fastest_cap_pct, chosen_cap_pct)
                the share of the samples in the measurement window in which the GPU's software power cap was
                active (power_cap_fraction), mean of the repeats. Where it is high, the GPU is power-limited,
                its clock can drop and energy follows time more closely; it is information, not a flag.
Flags
  drift N%      `standard` is measured with every configuration on the same workload, so its
                spread over the pairs is the drift of the GPU between measurements
  flat          all configurations are within 2% in time: the tolerance cannot separate them
  clock N%      the SM clock of the chosen configuration differs from the fastest one's by
                more than 3%: part of the saving may come from throttling, not the configuration
"""
import argparse
import collections
import csv
import glob
import math
import os
import statistics
import sys

GROUP = ("flash", "experiment", "batch", "seqlen", "heads", "kv_heads", "dim", "causal", "precision",
         "phase")
DEFAULT_TILE = {"64": "128,128,4", "128": "128,64,4"}  # by head dimension, as in measure.py
SKIP_SUFFIXES = ("_summary.csv", "_errors.csv", "_resources.csv")


def config_label(row):
    if row["tile_m"] != "default":
        label = f"{row['tile_m']},{row['tile_n']},{row['warps']}"
        if row["q_in_regs"] == "True":
            label += " q_in_regs"
        if row["share_qk"] == "True":
            label += " share_qk"
        return label
    if row["num_splits"] != "default":
        return f"splits={row['num_splits']}"
    return "default"


def is_default(row):
    if row["tile_m"] == "default":
        return row["num_splits"] == "default"
    tile = f"{row['tile_m']},{row['tile_n']},{row['warps']}"
    return (tile == DEFAULT_TILE.get(row["dim"]) and row["q_in_regs"] == "False"
            and row["share_qk"] == "False")


def energy(row, mode):
    joules = float(row["joules_per_call"])
    if mode == "dynamic":
        joules -= float(row["idle_power_w"]) * float(row["ms_per_call"]) / 1000
    return joules


def mean_se(values):
    """Mean and relative standard error of the mean (nan with fewer than 2 values)."""
    mean = statistics.mean(values)
    if len(values) < 2 or mean == 0:
        return mean, math.nan
    return mean, statistics.stdev(values) / math.sqrt(len(values)) / abs(mean)


def mean_cap(rows):
    """Mean power_cap_fraction (share of the samples in a window with the software power cap active) over the
    repeats; nan when the results have no such column or it is empty (reasons unavailable)."""
    values = [float(r["power_cap_fraction"]) for r in rows if r.get("power_cap_fraction") not in (None, "")]
    return statistics.mean(values) if values else math.nan


def flash_of(path):
    """fa1 or fa2, from the results file name (results/fa2_tiles.csv): the versions must never be
    pooled, because they differ in speed and one workload exists in both."""
    name = os.path.basename(path)
    return name[:3] if name[:3] in ("fa1", "fa2") and name[3:4] == "_" else "all"


def load(paths):
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            rows += [dict(r, source=os.path.basename(path), flash=flash_of(path))
                     for r in csv.DictReader(f)]
    return [r for r in rows if r["status"] == "ok"]


def summarize(rows, args):
    groups = collections.defaultdict(lambda: {"fa": collections.defaultdict(list),
                                              "standard": collections.defaultdict(list)})
    for r in rows:
        side = "standard" if r["backend"] == "standard" else "fa"
        groups[tuple(r[k] for k in GROUP)][side][config_label(r)].append(r)

    out = []
    for key, g in groups.items():
        cfgs = {}
        for label, rs in g["fa"].items():
            t, t_se = mean_se([float(r["ms_per_call"]) for r in rs])
            e, e_se = mean_se([energy(r, args.energy) for r in rs])
            cfgs[label] = dict(t=t, t_se=t_se, e=e, e_se=e_se, n=len(rs), default=is_default(rs[0]),
                               clock=statistics.mean(float(r["sm_clock_mhz"]) for r in rs), cap=mean_cap(rs))
        if not cfgs:
            continue
        fastest = min(cfgs, key=lambda c: cfgs[c]["t"])
        limit = cfgs[fastest]["t"] * (1 + args.tolerance)
        eligible = [c for c in cfgs if cfgs[c]["t"] <= limit]
        chosen = min(eligible, key=lambda c: cfgs[c]["e"])
        f, c = cfgs[fastest], cfgs[chosen]
        default = next((v for v in cfgs.values() if v["default"]), None)

        saving = 1 - c["e"] / f["e"]
        # e_se is already a RELATIVE standard error (se of the mean / mean), so the relative error of the ratio
        # E_c / E_f is sqrt(e_se_c^2 + e_se_f^2); times the ratio it is the standard error of the saving
        # 1 - E_c / E_f (NaN with one repeat)
        se = (c["e"] / f["e"]) * math.sqrt(f["e_se"] ** 2 + c["e_se"] ** 2)
        if len(cfgs) == 1:
            verdict = "single"
        elif chosen == fastest:
            verdict = "fastest=best"
        elif math.isnan(se):
            verdict = "n<2"
        else:
            verdict = "robust" if saving > 2 * se else "within noise"

        flags = []
        std_times = [statistics.mean(float(r["ms_per_call"]) for r in rs)
                     for rs in g["standard"].values()]
        if len(std_times) >= 3:
            drift = (max(std_times) - min(std_times)) / statistics.mean(std_times)
            if drift > 0.025:
                flags.append(f"drift {100 * drift:.1f}%")
        times = [v["t"] for v in cfgs.values()]
        if len(cfgs) > 1 and max(times) / min(times) - 1 < 0.02:
            flags.append("flat")
        if abs(c["clock"] / f["clock"] - 1) > 0.03:
            flags.append(f"clock {100 * (c['clock'] / f['clock'] - 1):+.0f}%")

        d = dict(zip(GROUP, key))
        out.append({
            **d, "configs": len(cfgs), "eligible": len(eligible),
            "fastest": fastest, "fastest_ms": f["t"], "fastest_j": f["e"],
            "chosen": chosen, "chosen_ms": c["t"], "chosen_j": c["e"],
            "time_cost_pct": 100 * (c["t"] / f["t"] - 1),
            "saving_vs_fastest_pct": 100 * saving,
            "saving_vs_default_pct": "" if default is None else 100 * (1 - c["e"] / default["e"]),
            "saving_se_pct": "" if math.isnan(se) else 100 * se,
            "fastest_cap_pct": "" if math.isnan(f["cap"]) else 100 * f["cap"],
            "chosen_cap_pct": "" if math.isnan(c["cap"]) else 100 * c["cap"],
            "verdict": verdict, "flags": " ".join(flags),
        })
    out.sort(key=lambda r: (r["flash"], r["experiment"], int(r["dim"]), int(r["seqlen"]), int(r["batch"]),
                            int(r["heads"]), r["phase"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("files", nargs="*", help="results files (default: results/fa*_*.csv)")
    p.add_argument("--tolerance", type=float, default=0.05, help="allowed extra time over the fastest")
    p.add_argument("--energy", choices=["total", "dynamic"], default="total",
                   help="total: joules_per_call; dynamic: minus idle power times time")
    p.add_argument("--out", default="pareto_summary.csv", help="CSV with every column")
    args = p.parse_args()

    files = args.files or sorted(f for f in glob.glob("results/fa*_*.csv")
                                 if not f.endswith(SKIP_SUFFIXES))
    if not files:
        sys.exit("no results files found")
    out = summarize(load(files), args)
    if not out:
        sys.exit("no finished rows with status ok")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print(f"{len(out)} workloads from {len(files)} files; tolerance {100 * args.tolerance:.0f}% "
          f"in time, energy = {args.energy}\n")
    print(f"{'workload':38} {'fastest':14} {'chosen':16} {'dt%':>5} {'dE%':>6} {'vs def%':>8}  verdict")
    for r in out:
        name = (f"{r['flash']} {r['experiment']} d{r['dim']} N{r['seqlen']} B{r['batch']} H{r['heads']}"
                + ("" if r["phase"] == "prefill" else f" {r['phase']}"))
        vs_default = "" if r["saving_vs_default_pct"] == "" else f"{r['saving_vs_default_pct']:.1f}"
        print(f"{name:38} {r['fastest']:14} {r['chosen']:16} {r['time_cost_pct']:5.1f} "
              f"{r['saving_vs_fastest_pct']:6.1f} {vs_default:>8}  {r['verdict']} {r['flags']}")
    counts = collections.Counter(r["verdict"] for r in out)
    print("\n" + ", ".join(f"{n} {v}" for v, n in counts.most_common()))
    print(f"all columns in {args.out}")


if __name__ == "__main__":
    main()
