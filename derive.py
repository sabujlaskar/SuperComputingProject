"""Add derived efficiency columns to results files (the originals are not changed).

    python derive.py                         every results/fa*_*.csv (not summary/errors/resources)
    python derive.py results/fa2_tiles.csv   chosen files
    python derive.py --peak-tflops 312 --peak-clock-mhz 1410 --peak-bw-gbs 1555

Writes derived/<name>.csv with the original columns plus:
  flops_per_call            algorithmic FLOPs of one call (same count for every backend)
  tflops                    flops_per_call / time
  pct_peak                  tflops / peak Tensor Core TFLOPS at the boost clock
  pct_peak_at_clock         the same, with the peak scaled to the measured mean SM clock
  gflops_per_watt           GFLOP/s per watt (= GFLOP per joule), the Green500 unit
  gflops_per_watt_dynamic   the same with idle power times time subtracted from the energy
  eff_bw_gbs, pct_bw        decode only: K/V bytes read once / time, and its share of the peak

FLOP counting (the convention of the FlashAttention papers; the assumptions are listed in the
answer that came with this file):
  prefill   4 * B * H * N^2 * D, halved when causal      (H = query heads, also with GQA)
  decode    4 * B * H * N * D                            (one query against N cached keys)
  training  3.5 * the prefill count                      (backward = 2.5 * forward)
Only the two matrix multiplications are counted, not softmax, scaling or masking.
"""
import argparse
import csv
import glob
import os
import sys

SKIP_SUFFIXES = ("_summary.csv", "_errors.csv", "_resources.csv")
NEW_COLUMNS = ["flops_per_call", "tflops", "pct_peak", "pct_peak_at_clock", "gflops_per_watt",
               "gflops_per_watt_dynamic", "eff_bw_gbs", "pct_bw"]
BYTES_PER_ELEMENT = 2  # fp16 and bf16


def flops_per_call(row):
    batch, heads, seqlen, dim = (int(row[k]) for k in ("batch", "heads", "seqlen", "dim"))
    if row["phase"] == "decode":
        return 4 * batch * heads * seqlen * dim
    flops = 4 * batch * heads * seqlen * seqlen * dim
    if row["causal"] == "True":
        flops *= 0.5
    return 3.5 * flops if row["phase"] == "training" else flops


def derive(row, args):
    seconds = float(row["ms_per_call"]) / 1000
    joules = float(row["joules_per_call"])
    flops = flops_per_call(row)
    tflops = flops / seconds / 1e12
    clock = float(row["sm_clock_mhz"])
    new = {
        "flops_per_call": flops,
        "tflops": tflops,
        "pct_peak": 100 * tflops / args.peak_tflops,
        "pct_peak_at_clock": 100 * tflops / (args.peak_tflops * clock / args.peak_clock_mhz),
        "gflops_per_watt": flops / joules / 1e9,
        "gflops_per_watt_dynamic": flops / (joules - float(row["idle_power_w"]) * seconds) / 1e9,
        "eff_bw_gbs": "", "pct_bw": "",
    }
    if row["phase"] == "decode":  # the K and V cache is read once; the new token is negligible
        kv_bytes = (2 * int(row["batch"]) * int(row["kv_heads"]) * int(row["seqlen"])
                    * int(row["dim"]) * BYTES_PER_ELEMENT)
        new["eff_bw_gbs"] = kv_bytes / seconds / 1e9
        new["pct_bw"] = 100 * new["eff_bw_gbs"] / args.peak_bw_gbs
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("files", nargs="*", help="results files (default: results/fa*_*.csv)")
    p.add_argument("--peak-tflops", type=float, default=312.0,
                   help="A100 dense fp16/bf16 Tensor Core peak at the boost clock")
    p.add_argument("--peak-clock-mhz", type=float, default=1410.0, help="boost clock of that peak")
    p.add_argument("--peak-bw-gbs", type=float, default=1555.0, help="A100 40GB PCIe memory bandwidth")
    p.add_argument("--outdir", default="derived")
    args = p.parse_args()

    files = args.files or sorted(f for f in glob.glob("results/fa*_*.csv")
                                 if not f.endswith(SKIP_SUFFIXES))
    if not files:
        sys.exit("no results files found")
    os.makedirs(args.outdir, exist_ok=True)
    for path in files:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        out, over = [], 0
        for row in rows:
            row = dict(row)
            if row["status"] == "ok":
                row.update(derive(row, args))
                over += row["pct_peak_at_clock"] > 100
            out.append(row)
        target = os.path.join(args.outdir, os.path.basename(path))
        with open(target, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields + NEW_COLUMNS, restval="")
            w.writeheader()
            w.writerows(out)
        note = f"  WARNING: {over} rows above 100% of peak: check the FLOP count or the peak" if over else ""
        print(f"{path} -> {target}  ({len(out)} rows){note}")


if __name__ == "__main__":
    main()