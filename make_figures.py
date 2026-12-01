"""Figures for the report, made from the results files of the experiments.

    python make_figures.py                      all six figures, PNG, into figures/
    python make_figures.py --only 2 4           only figures 2 and 4
    python make_figures.py --format png pdf     more than one file format
    python make_figures.py --help               every option

Needs matplotlib (3.7 or newer) and numpy; derive.py and pareto.py must be in the same folder.
It only reads results/fa1_*.csv and results/fa2_*.csv, so run it anywhere the CSV files are
(for example on your own computer after copying results/ from Grace; the _traces folders are
not needed).

Figures
  1  time and energy per call against sequence length N, for each backend, log-log
     (experiment 1: one panel per batch size; experiment 4: the models side by side in one chart, one chart
     for time and one for energy per batch size; --batches picks them, default 1 and 8)
  2  speedup and energy saving over `standard`, as a grid of batch size B against N (exp. 1)
  3  percent of peak and GFlops/W for each experiment and FlashAttention version
  4  energy against time for every configuration of a workload, with the 5% band (exp. 5, 6, 7)
  5  causal against non-causal, and fp16 against bf16, as paired bars (exp. 9 and 8)
  6  prefill, decode and training side by side; decode as percent of peak bandwidth (exp. 10)

Every figure also writes the numbers it draws to figures/data/<name>.csv, so each figure has a
table version.

Colors: `standard` is gray, FA-1 blue and FA-2 orange in every figure.
`standard` is the same naive PyTorch implementation in both result files; to avoid mixing two
jobs, its curve is taken from one file (--standard-from, default fa2). The speedup and
energy-saving figures use each version's own standard from the same pair instead.
"""
import argparse
import collections
import csv
import glob
import math
import os
import sys
import textwrap
import traceback
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgb  # noqa: E402
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, MultipleLocator, NullFormatter  # noqa: E402

import derive  # noqa: E402
import pareto  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Look: one palette for everything (see the dataviz notes in the project: slots 1 and 2 of the
# categorical palette for the two FlashAttention versions, gray for the baseline)
# ----------------------------------------------------------------------------------------------
SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
COLORS = {"standard": "#8c8c8c", "fa1": "#257de0", "fa2": "#f47230"}
NAMES = {"standard": "standard", "fa1": "FA-1", "fa2": "FA-2"}
BACKENDS = ("standard", "fa1", "fa2")
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
BLUES = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)

GROUPS = ["seqlen_batch", "heads", "dim", "models", "tiles", "smem_modes", "split_kv",
          "precision", "causal_mask", "phases"]
GROUP_LABELS = {
    "seqlen_batch": "1  sequence length × batch", "heads": "2  heads", "dim": "3  head dimension",
    "models": "4  model shapes", "tiles": "5  tiles and warps", "smem_modes": "6  shared-memory modes",
    "split_kv": "7  split-KV", "precision": "8  precision", "causal_mask": "9  causal mask",
    "phases": "10  prefill / decode / training"}
PAIR_KEY = ["experiment", "batch", "seqlen", "heads", "kv_heads", "dim", "causal", "repeats",
            "warmup_s", "min_window_s", "tile_m", "tile_n", "warps", "q_in_regs", "share_qk",
            "num_splits", "precision", "phase"]
MODELS = ["bert-base", "modernbert-base", "gpt2-small", "gpt2-xl", "llama2-7b", "llama2-13b",
          "llama2-70b", "llama3.1-8b", "llama3.1-70b", "llama3.1-405b"]


def set_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 8,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "axes.titlesize": 8.5,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "legend.frameon": False, "legend.fontsize": 8,
        "legend.labelcolor": INK2, "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.08, "figure.constrained_layout.w_pad": 0.08,
    })


# ----------------------------------------------------------------------------------------------
# Loading: one record per configuration, with the two backends of a pair side by side
# ----------------------------------------------------------------------------------------------
def load_results(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "fa[12]_*.csv"))):
        base = os.path.basename(path)[:-4]
        flash, group = base[:3], base[4:]
        if group not in GROUPS:  # skips _summary, _errors, _resources and anything else
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                r["flash"], r["group"], r["source"] = flash, group, os.path.basename(path)
                rows.append(r)
    return rows


def mean(values):
    values = [v for v in values if v == v]
    return sum(values) / len(values) if values else float("nan")


class Data:
    """Results grouped per pair: self.pairs[(flash, group)] is a list of (info, {backend: stats})
    where info holds the pair's columns as strings and stats the means over the repeats."""

    def __init__(self, rows, args):
        self.args, self.rows = args, rows
        peaks = SimpleNamespace(peak_tflops=args.peak_tflops, peak_clock_mhz=args.peak_clock_mhz,
                                peak_bw_gbs=args.peak_bw_gbs)
        by = collections.OrderedDict()
        for r in rows:
            key = (r["flash"], r["group"], tuple(r[k] for k in PAIR_KEY))
            by.setdefault(key, collections.defaultdict(list))[r["backend"]].append(r)
        self.pairs = collections.defaultdict(list)
        for (flash, group, key), backends in by.items():
            info = dict(zip(PAIR_KEY, key))
            entry = {}
            for backend, rs in backends.items():
                bad = [r["status"] for r in rs if r["status"] != "ok"]
                if bad:
                    entry[backend] = {"status": "OOM" if bad[0] == "OOM" else "unsupported"}
                    continue
                d = [derive.derive(r, peaks) for r in rs]
                ms = [float(r["ms_per_call"]) for r in rs]
                j = [float(r["joules_per_call"]) for r in rs]
                idle = [float(r["idle_power_w"]) * m / 1000 for r, m in zip(rs, ms)]
                entry[backend] = {
                    "status": "ok", "n": len(rs), "ms": mean(ms), "j": mean(j),
                    "jd": mean([a - b for a, b in zip(j, idle)]),
                    "pct": mean([x["pct_peak"] for x in d]),
                    "pct_clock": mean([x["pct_peak_at_clock"] for x in d]),
                    "gfw": mean([x["gflops_per_watt"] for x in d]),
                    "gfw_dyn": mean([x["gflops_per_watt_dynamic"] for x in d]),
                    "bw": mean([x["eff_bw_gbs"] for x in d if x["eff_bw_gbs"] != ""]),
                    "pct_bw": mean([x["pct_bw"] for x in d if x["pct_bw"] != ""]),
                    "tflops": mean([x["tflops"] for x in d]),
                }
            self.pairs[(flash, group)].append((info, entry))

    def has(self, flash, group):
        return bool(self.pairs.get((flash, group)))

    def get(self, backend, group, **cond):
        """[(info, stats)] of one backend in one experiment; `standard` comes from the file
        chosen with --standard-from."""
        flash = self.args.standard_from if backend == "standard" else backend
        out = []
        for info, entry in self.pairs.get((flash, group), []):
            if backend in entry and all(str(info[k]) == str(v) for k, v in cond.items()):
                out.append((info, entry[backend]))
        return out

    def series(self, backend, group, xkey="seqlen", **cond):
        return {int(info[xkey]): st for info, st in self.get(backend, group, **cond)}

    def values(self, group, key):
        return sorted({int(i[key]) for fl in ("fa1", "fa2") for i, _ in self.pairs.get((fl, group), [])})

    @property
    def pct_key(self):
        return "pct_clock" if self.args.pct == "clock" else "pct"

    @property
    def gfw_key(self):
        return "gfw_dyn" if self.args.energy == "dynamic" else "gfw"


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def fmt_n(v, _=None):
    v = int(round(v))
    return f"{v // 1024}K" if v >= 1024 else str(v)


def fmt_g(v, _=None):
    return f"{v:g}"


def tint(color, keep):
    """The color mixed with the surface; keep=1 is the color itself."""
    return tuple(1 - (1 - c) * keep for c in to_rgb(color))


def _lum(rgb):
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (f(c) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_on(rgba):
    """Dark or white text, whichever has more contrast against the fill."""
    lum = _lum(rgba)
    dark = (lum + 0.05) / (_lum(to_rgb("#0b0b0b")) + 0.05)
    white = 1.05 / (lum + 0.05)
    return "#0b0b0b" if dark >= white else "#ffffff"


def title(fig, text, note=None):
    fig.suptitle(text, x=0.0, ha="left", fontsize=11, fontweight="bold", color=INK)
    if note:
        wrapped = "\n".join(textwrap.fill(p, int(fig.get_figwidth() * 17)) for p in note.split("\n"))
        fig.supxlabel(wrapped, x=0.0, ha="left", fontsize=7, color=INK2, linespacing=1.35)


def save(fig, name, args, table=None, fieldnames=None):
    os.makedirs(args.outdir, exist_ok=True)
    for ext in args.format:
        fig.savefig(os.path.join(args.outdir, f"{name}.{ext}"), dpi=args.dpi)
    plt.close(fig)
    paths = [f"{name}.{ext}" for ext in args.format]
    if table:
        paths.append(write_csv(name, args, table, fieldnames))
    print("  wrote " + ", ".join(paths))


def write_csv(name, args, table, fieldnames=None):
    data_dir = os.path.join(args.outdir, "data")
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, f"{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames or list(table[0]), delimiter=";")  # ";" so "64,64,4" needs no quotes
        w.writeheader()
        w.writerows(table)
    return f"data/{name}.csv"


def backend_legend(fig, extra=(), ncol=6, backends=BACKENDS):
    handles = [Line2D([], [], color=COLORS[b], lw=2, marker="o", ms=5, mec=SURFACE, mew=0.8,
                      label=NAMES[b]) for b in backends] + list(extra)
    fig.legend(handles=handles, loc="outside upper right", ncol=ncol, fontsize=8)


def oom_proxy():
    return Line2D([], [], color=COLORS["standard"], marker="x", ls="", ms=5, mew=1.2,
                  label="out of memory")


# ----------------------------------------------------------------------------------------------
# Figure 1: time and energy per call against N
# ----------------------------------------------------------------------------------------------
def draw_lines(ax, ser, backend, metric, end_label=False, color=None):
    color = color or COLORS[backend]
    xs = sorted(x for x in ser if ser[x]["status"] == "ok")
    if xs:
        ys = [ser[x][metric] for x in xs]
        ax.plot(xs, ys, color=color, lw=1.6, marker="o", ms=4.5, mec=SURFACE, mew=0.8,
                solid_capstyle="round", clip_on=False)
        if end_label and backend != "standard":
            ax.annotate(NAMES[backend], (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                        fontsize=7, color=INK2, va="center", annotation_clip=False)
    oom = sorted(x for x in ser if ser[x]["status"] == "OOM")
    if oom:
        ax.plot(oom, [0.035] * len(oom), ls="", marker="x", ms=5, mew=1.2, color=color,
                transform=ax.get_xaxis_transform(), clip_on=False)
    return xs


def style_loglog(ax, xticks):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_n))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_g))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major")
    ax.grid(False, which="minor")


METRICS = (("ms", "time per call (ms)"), ("j", "energy per call (J)"))


def fig1_seqlen_batch(D, args):
    if not (D.has("fa1", "seqlen_batch") or D.has("fa2", "seqlen_batch")):
        return print("  skipped: no results for experiment 1")
    batches = [b for b in (1, 8, 32) if b in D.values("seqlen_batch", "batch")] or D.values("seqlen_batch", "batch")[:3]
    ns = D.values("seqlen_batch", "seqlen")
    fig, axes = plt.subplots(2, len(batches), figsize=(3.5 * len(batches) + 0.8, 6.2), sharex=True,
                             sharey="row", squeeze=False)
    table = []
    for j, b in enumerate(batches):
        for backend in BACKENDS:
            ser = D.series(backend, "seqlen_batch", batch=b)
            for i, (key, _) in enumerate(METRICS):
                draw_lines(axes[i, j], ser, backend, key, end_label=(j == len(batches) - 1))
            for n, st in sorted(ser.items()):
                table.append({"batch": b, "seqlen": n, "backend": backend, "status": st["status"],
                              "ms_per_call": st.get("ms", ""), "joules_per_call": st.get("j", "")})
        axes[0, j].set_title(f"B = {b}")
    for i, (_, label) in enumerate(METRICS):
        axes[i, 0].set_ylabel(label)
        for j in range(len(batches)):
            style_loglog(axes[i, j], ns)
    for j in range(len(batches)):
        axes[1, j].set_xlabel("sequence length N")
    backend_legend(fig, extra=[oom_proxy()], ncol=4)
    title(fig, "Experiment 1: time and energy per call against sequence length",
          "8 heads, head dimension 64, causal, fp16, prefill, default tile. E = energy per call, measured on the whole board "
          + ("(idle power included)" if args.energy == "total" else "minus idle power: E = E_board \u2212 P_idle \u00d7 t")
          + f". 'standard' from the {args.standard_from.upper().replace('FA', 'FA-')} job.")
    save(fig, "fig01_seqlen_batch", args, table)


def sparse_ticks(ns, most=4):
    """At most `most` of the sequence lengths, evenly spread, always including the first and last."""
    if len(ns) <= most:
        return ns
    idx = sorted({round(i * (len(ns) - 1) / (most - 1)) for i in range(most)})
    return [ns[i] for i in idx]


def fig1_models(D, args):
    """Experiment 4: the ten model panels run together as one chart. Models go left to right with one shared
    vertical axis, and the backends use the same colours as every other figure. One chart for time per call
    and one for energy per call, per batch size."""
    if not (D.has("fa1", "models") or D.has("fa2", "models")):
        return print("  skipped: no results for experiment 4")
    present = [m for m in MODELS if any(D.get(bk, "models", experiment=m) for bk in ("fa1", "fa2"))]
    blend = None
    for b in args.batches:
        for key, label in METRICS:
            name = "time" if key == "ms" else "energy"
            fig, ax = plt.subplots(figsize=(1.45 * len(present) + 1.6, 5.8))
            blend = ax.get_xaxis_transform()
            table, major, major_labels, minor = [], [], [], []
            for i, m in enumerate(present):
                ns_all = sorted({int(inf["seqlen"]) for bk in ("fa1", "fa2") for inf, _ in D.get(bk, "models", experiment=m)})
                lo, hi = np.log2(ns_all[0]), np.log2(ns_all[-1])
                pos = {n: i + (0.5 if hi == lo else 0.1 + 0.8 * (np.log2(n) - lo) / (hi - lo)) for n in ns_all}
                for backend in BACKENDS:
                    ser = D.series(backend, "models", experiment=m, batch=b)
                    pts = sorted((pos[n], st[key]) for n, st in ser.items() if st["status"] == "ok")
                    if pts:
                        ax.plot(*zip(*pts), color=COLORS[backend], lw=1.7, marker="o", ms=4.5, mec=SURFACE, mew=0.8,
                                solid_capstyle="round", zorder=3, clip_on=False)
                    oom = [pos[n] for n, st in ser.items() if st["status"] == "OOM"]
                    if oom:
                        ax.plot(oom, [0.035] * len(oom), ls="", marker="x", ms=5, mew=1.2, color=COLORS[backend],
                                transform=blend, clip_on=False)
                    for n, st in ser.items():
                        table.append({"model": m, "batch": b, "seqlen": n, "backend": backend, "status": st["status"],
                                      "ms_per_call": st.get("ms", ""), "joules_per_call": st.get("j", "")})
                shown = sparse_ticks(ns_all, 4)
                major += [pos[n] for n in shown]
                major_labels += [fmt_n(n) for n in shown]
                minor += [pos[n] for n in ns_all if n not in shown]
                if i:
                    ax.axvline(i, color=AXIS, lw=0.8, zorder=1)
                info = next((inf for bk in ("fa2", "fa1") for inf, _ in D.get(bk, "models", experiment=m)), None)
                ax.text(i + 0.5, -0.075, m, transform=blend, ha="center", va="top", fontsize=8, fontweight="bold", color=INK)
                if info:
                    ax.text(i + 0.5, -0.115, f"H={info['heads']}, H_kv={info['kv_heads']}, d={info['dim']}"
                            + ("" if info["causal"] == "True" else "\nnon-causal"),
                            transform=blend, ha="center", va="top", fontsize=6, color=INK2, linespacing=1.25)
            ax.set_xlim(0, len(present))
            ax.set_xticks(major, major_labels)
            ax.set_xticks(minor, minor=True)
            ax.tick_params(axis="x", labelsize=6.5, length=2.5)
            ax.tick_params(axis="x", which="minor", length=1.5)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_g))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(label)
            ax.text(0, -0.028, "N =", transform=blend, ha="right", va="top", fontsize=6.5, color=INK2)
            ax.set_xlabel("\n\n\n\nHorizontal axis: sequence length N (tokens), log scale. Each model block has its own range of N, "
                          "so the same N is not aligned across models.", fontsize=8, color=INK)
            backend_legend(fig, extra=[oom_proxy()], ncol=4)
            title(fig, f"Experiment 4: {name} per call for each model's attention layer, batch size {b}",
                  "One attention layer, fp16, prefill, default tile. Models run left to right and share the vertical axis. A line stops where that "
                  "backend ran out of memory (x) or the model's maximum length ends; FA-1 has no grouped-query attention, so it is missing for "
                  "llama2-70b and the llama3.1 models.")
            save(fig, f"fig01_models_B{b}_{name}", args, table)


# ----------------------------------------------------------------------------------------------
# Figure 2: speedup and energy saving over standard, B against N
# ----------------------------------------------------------------------------------------------
def fig2_speedup_grid(D, args):
    flashes = [f for f in ("fa1", "fa2") if D.has(f, "seqlen_batch")]
    if not flashes:
        return print("  skipped: no results for experiment 1")
    bs, ns = D.values("seqlen_batch", "batch"), D.values("seqlen_batch", "seqlen")
    cells = {f: {} for f in flashes}
    table = []
    for f in flashes:
        for info, entry in D.pairs[(f, "seqlen_batch")]:
            std, fa = entry.get("standard"), entry.get(f)
            b, n = int(info["batch"]), int(info["seqlen"])
            rec = {"flash": f, "batch": b, "seqlen": n, "standard": std["status"] if std else "missing",
                   "flash_status": fa["status"] if fa else "missing"}
            if std and fa and std["status"] == fa["status"] == "ok":
                rec["speedup"] = std["ms"] / fa["ms"]
                rec["energy_saving_pct"] = 100 * (1 - fa["j"] / std["j"])
            cells[f][(b, n)] = rec
            table.append(rec)

    fig, axes = plt.subplots(2, len(flashes), figsize=(4.9 * len(flashes) + 1.2, 7.4), squeeze=False)
    rows = (("speedup", "Speedup over standard (×)", "{:.1f}×"),
            ("energy_saving_pct", "Energy saving over standard (%)", "{:.0f}%"))
    for r, (key, label, fmt) in enumerate(rows):
        vals = [c[key] for f in flashes for c in cells[f].values() if key in c]
        if not vals:
            continue
        if key == "speedup":
            norm = LogNorm(vmin=max(min(vals), 0.5), vmax=max(max(vals), 1.5), clip=True)
        else:
            norm = Normalize(vmin=0, vmax=100, clip=True)
        for c, f in enumerate(flashes):
            ax = axes[r, c]
            ax.grid(False)
            ax.spines[:].set_visible(False)
            Z = np.full((len(bs), len(ns)), np.nan)
            for i, b in enumerate(bs):
                for j, n in enumerate(ns):
                    rec = cells[f].get((b, n))
                    if rec and key in rec:
                        Z[i, j] = rec[key]
            pm = ax.pcolormesh(np.arange(len(ns) + 1), np.arange(len(bs) + 1), np.ma.masked_invalid(Z),
                               cmap=BLUES, norm=norm, edgecolors=SURFACE, linewidth=1.6)
            for i, b in enumerate(bs):
                for j, n in enumerate(ns):
                    rec = cells[f].get((b, n))
                    if rec is None:
                        continue
                    if key in rec:
                        t = text_on(BLUES(norm(rec[key])))
                        ax.text(j + 0.5, i + 0.5, fmt.format(rec[key]), ha="center", va="center", fontsize=6.8, color=t)
                    else:
                        why = "OOM" if rec["standard"] == "OOM" else ("n/a" if "unsupported" in (rec["standard"], rec["flash_status"]) else "–")
                        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=GRID, edgecolor=SURFACE, lw=1.6))
                        ax.text(j + 0.5, i + 0.5, why, ha="center", va="center", fontsize=6.5, color=INK2)
            ax.set_xticks(np.arange(len(ns)) + 0.5, [fmt_n(n) for n in ns])
            ax.set_yticks(np.arange(len(bs)) + 0.5, [str(b) for b in bs])
            ax.tick_params(length=0)
            ax.set_xlim(0, len(ns))
            ax.set_ylim(0, len(bs))
            if r == 0:
                ax.set_title(NAMES[f])
            if c == 0:
                ax.set_ylabel("batch size B")
            if r == 1:
                ax.set_xlabel("sequence length N")
        cb = fig.colorbar(pm, ax=axes[r, :], shrink=0.85, pad=0.02, aspect=22)
        cb.set_label(label, color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=7)
        if key == "speedup":
            lo, hi = norm.vmin, norm.vmax
            ticks = [t for t in (0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30) if lo <= t <= hi]
            cb.set_ticks(ticks, labels=[f"{t:g}×" for t in ticks])
            cb.ax.minorticks_off()
    title(fig, "Experiment 1: how much FlashAttention gains over standard attention",
          "Each cell compares the two backends measured in the same job. Speedup = t_standard / t_FA. "
          "Energy saving = 100 \u00d7 (1 \u2212 E_FA / E_standard). Gray: standard ran out of memory.\n"
          "8 heads, head dimension 64, causal, fp16, prefill. 'standard' is naive PyTorch attention: "
          "S = Q K\u1d40 / \u221ad, P = softmax(S), O = P V.")
    save(fig, "fig02_speedup_grid", args, table,
         ["flash", "batch", "seqlen", "standard", "flash_status", "speedup", "energy_saving_pct"])


# ----------------------------------------------------------------------------------------------
# Figure 3: percent of peak and GFlops/W by experiment and version
# ----------------------------------------------------------------------------------------------
def fig3_efficiency(D, args):
    peak = (f"{args.peak_tflops:g} TFLOPS" if args.pct == "peak"
            else f"{args.peak_tflops:g} TFLOPS \u00d7 clock / {args.peak_clock_mhz:g} MHz")
    panels = (("pct", D.pct_key, f"100 \u00d7 (F / t) / ({peak})"),
              ("gfw", D.gfw_key, "GFlops/W = F / E / 10\u2079" + ("" if args.energy == "total" else ", E minus P_idle \u00d7 t")))
    groups = [g for g in GROUPS if any(D.has(f, g) for f in ("fa1", "fa2"))]
    if not groups:
        return print("  skipped: no results")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.78 * len(groups) + 1.7), sharey=True)
    rng = np.random.default_rng(0)
    offsets = {"standard": 0.27, "fa1": 0.0, "fa2": -0.27}
    table = []
    for ax, (_, key, xlabel) in zip(axes, panels):
        for gi, g in enumerate(groups):
            y0 = len(groups) - 1 - gi
            for backend in BACKENDS:
                vals = [st[key] for info, st in D.get(backend, g)
                        if st["status"] == "ok" and (args.include_decode or info["phase"] != "decode")]
                vals = [v for v in vals if v == v]
                if not vals:
                    continue
                y = y0 + offsets[backend]
                ax.scatter(vals, y + rng.uniform(-0.06, 0.06, len(vals)), s=5, color=COLORS[backend],
                           alpha=0.35, linewidths=0, zorder=2)
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                ax.plot([q1, q3], [y, y], color=COLORS[backend], lw=3, solid_capstyle="round", zorder=3)
                ax.plot([med], [y], marker="o", ms=6, color=COLORS[backend], mec=SURFACE, mew=1.2, zorder=4)
                if ax is axes[0]:
                    pass
                table.append({"metric": key, "experiment": g, "backend": backend, "n": len(vals),
                              "min": min(vals), "q1": q1, "median": med, "q3": q3, "max": max(vals)})
        for gi in range(len(groups) - 1):
            ax.axhline(gi + 0.5, color=GRID, lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
        ax.set_xlim(left=0)
        ax.set_ylim(-0.6, len(groups) - 0.4)
    axes[0].set_yticks(range(len(groups)), [GROUP_LABELS[g] for g in reversed(groups)])
    axes[0].tick_params(axis="y", length=0, labelsize=8)
    axes[1].tick_params(axis="y", length=0)
    backend_legend(fig, ncol=3)
    note = ("F = FLOPs per call = 4 \u00b7 B \u00b7 H \u00b7 N\u00b2 \u00b7 d \u00b7 c, with c = 1/2 if causal (training: 3.5 \u00d7 F); t = time per call; "
            "E = energy per call. Each faint dot is one configuration (mean of its repeats); the bar runs from the 25th to the 75th percentile "
            "and the dot is the median. "
            + ("Decode rows are left out: F/t is far below the compute peak because decode is limited by memory bandwidth (see figure 6). " if not args.include_decode else "")
            + "Experiments 5 to 7 exist only for FA-2.")
    title(fig, "Achieved throughput and energy efficiency by experiment", note)
    save(fig, "fig03_efficiency", args, table, ["metric", "experiment", "backend", "n", "min", "q1", "median", "q3", "max"])


# ----------------------------------------------------------------------------------------------
# Figure 4: energy against time for every configuration, with the 5% band
# ----------------------------------------------------------------------------------------------
LAYOUT = {
    "tiles": (lambda i: (int(i["dim"]), "D"), lambda i: (int(i["seqlen"]), int(i["batch"]), "NB")),
    "smem_modes": (lambda i: (int(i["dim"]), "D"), lambda i: (int(i["seqlen"]), int(i["batch"]), "NB")),
    "split_kv": (lambda i: (int(i["dim"]), i["phase"], "DP"), lambda i: (int(i["seqlen"]), int(i["heads"]), "NH")),
}


def label_row(k):
    return {"D": f"d = {k[0]}", "DP": f"d = {k[0]}, {k[1]}"}[k[-1]]


def label_col(k):
    return {"NB": f"N = {fmt_n(k[0])}, B = {k[1]}", "NH": f"N = {fmt_n(k[0])}, H = {k[1]}"}[k[-1]]


def fig4_pareto(D, args):
    """One small panel per workload: every configuration as a dot (time and energy relative to the
    workload's fastest), the library default as a diamond, the chosen one ringed, the band shaded.
    Labels, error bars and verdicts are left out of the plot; they are in data/fig04_*.csv."""
    pargs = SimpleNamespace(tolerance=args.tolerance, energy=args.energy)
    tol = 100 * args.tolerance
    for group in ("tiles", "smem_modes", "split_kv"):
        rows = [r for r in D.rows if r["group"] == group and r["status"] == "ok"]
        if not rows:
            print(f"  skipped {group}: no results")
            continue
        summary = {tuple(s[k] for k in pareto.GROUP): s for s in pareto.summarize(rows, pargs)}
        work = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            if r["backend"] != "standard":
                work[tuple(r[k] for k in pareto.GROUP)][pareto.config_label(r)].append(r)
        rowf, colf = LAYOUT[group]
        infos = {k: dict(zip(pareto.GROUP, k)) for k in work}
        row_keys = sorted({rowf(i) for i in infos.values()})
        col_keys = sorted({colf(i) for i in infos.values()})

        # relative time and energy of every configuration
        panels = {}
        for wkey, cfgs in work.items():
            stats = {}
            for label, rs in cfgs.items():
                stats[label] = (pareto.mean_se([float(r["ms_per_call"]) for r in rs])[0],
                                pareto.mean_se([pareto.energy(r, args.energy) for r in rs])[0],
                                pareto.is_default(rs[0]))
            s = summary[wkey]
            t0, e0, _ = stats[s["fastest"]]
            panels[wkey] = (s, {lab: (100 * (t / t0 - 1), 100 * (e / e0 - 1), d) for lab, (t, e, d) in stats.items()})

        # one x range per column (same N and batch or heads), so the band stays visible
        def column_xmax(col):
            xs = [x for wk, (_, pts) in panels.items() if colf(infos[wk]) == col
                  for x, _, _ in pts.values() if x <= args.xmax]
            widest = max(xs + [tol])
            return min(next((v for v in (8, 10, 12, 15, 20, 25, 30, 40) if v >= widest * 1.1), args.xmax), args.xmax)
        col_xmax = {c: column_xmax(c) for c in col_keys}

        fig, axes = plt.subplots(len(row_keys), len(col_keys), figsize=(2.5 * len(col_keys) + 1.0, 2.0 * len(row_keys) + 1.3),
                                 squeeze=False, sharex="col")
        table = []
        for wkey, (s, pts) in panels.items():
            info = infos[wkey]
            xmax = col_xmax[colf(info)]
            ax = axes[row_keys.index(rowf(info)), col_keys.index(colf(info))]
            ax.axvspan(0, tol, color=BLUE_RAMP[0], alpha=0.5, lw=0, zorder=0)
            ax.axvline(tol, color=BLUE_RAMP[5], lw=0.8, zorder=1)
            ch = s["chosen"]
            shown = {l: p for l, p in pts.items() if p[0] <= xmax}
            for lab, (x, y, d) in shown.items():
                if d:
                    ax.plot(x, y, marker="D", ms=6, color=INK, mec=SURFACE, mew=0.9, ls="", zorder=4)
                else:
                    ax.plot(x, y, marker="o", ms=5, color=COLORS["fa2"], mec=SURFACE, mew=0.8, ls="", zorder=3)
            if ch in shown:
                ax.plot(shown[ch][0], shown[ch][1], marker="o", ms=11, mfc="none", mec=INK, mew=1.2, ls="", zorder=5)
            ys = [p[1] for p in shown.values()]
            lo, hi = min(ys + [0]), max(ys + [0])
            pad = max(hi - lo, 3) * 0.12
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlim(-0.03 * xmax, xmax)
            ax.xaxis.set_major_locator(MultipleLocator(2 if xmax <= 10 else 5 if xmax <= 25 else 10))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
            ax.tick_params(labelsize=6.5)
            for lab, (x, y, d) in pts.items():
                r0 = work[wkey][lab][0]  # one results row of this configuration, for its tile settings
                table.append({"experiment": group, "flash": info["flash"], "precision": info["precision"], "phase": info["phase"],
                              "d": int(info["dim"]), "N": int(info["seqlen"]), "B": int(info["batch"]),
                              "H": int(info["heads"]), "causal": info["causal"],
                              "configuration": lab,
                              "tile_m": r0["tile_m"], "tile_n": r0["tile_n"], "warps": r0["warps"],
                              "q_in_regs": r0["q_in_regs"], "share_qk": r0["share_qk"], "num_splits": r0["num_splits"],
                              "time_vs_fastest_pct": x, "energy_vs_fastest_pct": y,
                              "power_cap_pct": "" if math.isnan(pareto.mean_cap(work[wkey][lab])) else 100 * pareto.mean_cap(work[wkey][lab]),
                              "default": d,
                              "fastest": lab == s["fastest"], "chosen": lab == ch, "verdict": s["verdict"],
                              "flags": s["flags"]})
        for i, rk in enumerate(row_keys):
            axes[i, 0].set_ylabel(f"{label_row(rk)}", fontsize=7.5)
            for j in range(len(col_keys)):
                axes[i, j].set_visible(any(rowf(infos[k]) == rk and colf(infos[k]) == col_keys[j] for k in work))
        for j, ck in enumerate(col_keys):
            axes[0, j].set_title(label_col(ck), fontsize=8)
        for ax in axes[-1, :]:
            ax.set_xlabel("time vs fastest", fontsize=7.5)
        fig.supylabel("energy vs fastest", fontsize=8, color=INK2)
        fig.legend(handles=[Line2D([], [], color=COLORS["fa2"], marker="o", ls="", ms=5, mec=SURFACE, label="configuration"),
                            Line2D([], [], color=INK, marker="D", ls="", ms=6, mec=SURFACE, label="library default"),
                            Line2D([], [], mfc="none", mec=INK, marker="o", ls="", ms=10, label="chosen"),
                            Patch(facecolor=BLUE_RAMP[0], alpha=0.7, label=f"within {tol:g}% of fastest")],
                   loc="outside upper right", ncol=4, fontsize=8)
        nice = {"tiles": "Experiment 5: tile size and warps", "smem_modes": "Experiment 6: shared-memory modes",
                "split_kv": "Experiment 7: split-KV"}[group]
        title(fig, f"{nice}: energy against time",
              f"One panel per workload, FA-2. x = 100 \u00d7 (t / t_fastest \u2212 1), y = 100 \u00d7 (E / E_fastest \u2212 1), so (0, 0) is the fastest. "
              f"Shaded band: x \u2264 {tol:g}. Chosen = the configuration with the lowest E among those with t \u2264 {1 + args.tolerance:g} \u00d7 t_fastest. "
              f"Configurations slower than a panel's right edge are off the chart. Labels, standard errors and verdicts are in data/fig04_{group}.csv.")
        save(fig, f"fig04_{group}", args, table)


def cap_text(r):
    """'fastest / chosen' share of samples with the software power cap active, or a dash when unavailable."""
    one = lambda v: "\u2013" if v == "" else f"{v:.0f}%"
    return f"{one(r['fastest_cap_pct'])} / {one(r['chosen_cap_pct'])}"


def signed_pct(v):
    return "0.0%" if abs(v) < 0.05 else f"{v:+.1f}%".replace("-", "\u2212")


def fig4_table(D, args):
    """One table per experiment (5, 6, 7), one row per workload: the fastest configuration, the chosen one
    (lowest energy within the time band) and the library default, with their time and energy relative to
    the fastest. Every configuration goes to data/fig04_<group>_configs.csv."""
    pargs = SimpleNamespace(tolerance=args.tolerance, energy=args.energy)
    tol = 100 * args.tolerance
    for group in ("tiles", "smem_modes", "split_kv"):
        rows = [r for r in D.rows if r["group"] == group and r["status"] == "ok"]
        if not rows:
            print(f"  skipped {group}: no results")
            continue
        work = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            if r["backend"] != "standard":
                work[tuple(r[k] for k in pareto.GROUP)][pareto.config_label(r)].append(r)
        lines, configs = [], []
        for s in pareto.summarize(rows, pargs):
            stats = {}
            for label, rs in work[tuple(s[k] for k in pareto.GROUP)].items():
                stats[label] = (pareto.mean_se([float(r["ms_per_call"]) for r in rs])[0],
                                pareto.mean_se([pareto.energy(r, args.energy) for r in rs])[0],
                                pareto.is_default(rs[0]), rs[0], pareto.mean_cap(rs))
            t0, e0 = stats[s["fastest"]][:2]
            rel = {lab: (100 * (v[0] / t0 - 1), 100 * (v[1] / e0 - 1)) for lab, v in stats.items()}
            dflt = next((lab for lab, v in stats.items() if v[2]), None)
            ident = {"experiment": group, "flash": s["flash"], "precision": s["precision"], "phase": s["phase"],
                     "d": int(s["dim"]), "N": int(s["seqlen"]), "B": int(s["batch"]), "H": int(s["heads"]),
                     "causal": s["causal"]}
            lines.append({**ident, "fastest": s["fastest"], "chosen": s["chosen"], "default": dflt or "",
                          "chosen_time_pct": rel[s["chosen"]][0], "chosen_energy_pct": rel[s["chosen"]][1],
                          "default_time_pct": rel[dflt][0] if dflt else "", "default_energy_pct": rel[dflt][1] if dflt else "",
                          "fastest_cap_pct": s["fastest_cap_pct"], "chosen_cap_pct": s["chosen_cap_pct"],
                          "verdict": s["verdict"], "flags": s["flags"]})
            for lab, (x, y) in rel.items():
                r0 = stats[lab][3]
                configs.append({**ident, "configuration": lab, "tile_m": r0["tile_m"], "tile_n": r0["tile_n"],
                                "warps": r0["warps"], "q_in_regs": r0["q_in_regs"], "share_qk": r0["share_qk"],
                                "num_splits": r0["num_splits"], "time_vs_fastest_pct": x, "energy_vs_fastest_pct": y,
                                "power_cap_pct": "" if math.isnan(stats[lab][4]) else 100 * stats[lab][4],
                                "default": lab == dflt, "fastest": lab == s["fastest"], "chosen": lab == s["chosen"],
                                "verdict": s["verdict"], "flags": s["flags"]})
        lines.sort(key=lambda r: (r["d"], r["phase"], r["N"], r["B"], r["H"]))

        # columns: header, width in inches, alignment, text of a row
        cols = [("d", 0.45, "l", lambda r: str(r["d"]))]
        if group == "split_kv":
            cols += [("phase", 0.65, "l", lambda r: r["phase"]), ("N", 0.6, "r", lambda r: fmt_n(r["N"])),
                     ("H", 0.4, "r", lambda r: str(r["H"]))]
        else:
            cols += [("N", 0.6, "r", lambda r: fmt_n(r["N"])), ("B", 0.4, "r", lambda r: str(r["B"]))]
        cols += [("Fastest", 2.0, "l", lambda r: r["fastest"]), ("Chosen", 2.0, "l", lambda r: r["chosen"]),
                 ("Chosen\ntime", 0.8, "r", lambda r: signed_pct(r["chosen_time_pct"])),
                 ("Chosen\nenergy", 0.8, "r", lambda r: signed_pct(r["chosen_energy_pct"])),
                 ("Default\ntime", 0.8, "r", lambda r: signed_pct(r["default_time_pct"]) if r["default"] else "\u2013"),
                 ("Default\nenergy", 0.8, "r", lambda r: signed_pct(r["default_energy_pct"]) if r["default"] else "\u2013"),
                 ("Power cap\nfastest / chosen", 1.35, "r", lambda r: cap_text(r)),
                 ("Verdict", 1.0, "l", lambda r: r["verdict"]), ("Notes", 1.3, "l", lambda r: r["flags"])]
        gap = 0.18  # space between columns
        pad = 0.15
        width = pad * 2 + sum(c[1] for c in cols) + gap * (len(cols) - 1)
        nice = {"tiles": "Experiment 5: tile size and warps", "smem_modes": "Experiment 6: shared-memory modes",
                "split_kv": "Experiment 7: split-KV"}[group]
        note = (f"One row per workload, FA-2. Time change = 100 \u00d7 (t / t_fastest \u2212 1) and energy change = 100 \u00d7 (E / E_fastest \u2212 1), "
                f"means of the repeats; negative energy = less energy than the fastest. Chosen = the configuration with the lowest E among "
                f"those with t \u2264 {1 + args.tolerance:g} \u00d7 t_fastest. Default = the library default setting.\n"
                f"Verdict: with saving = 1 \u2212 E_chosen / E_fastest, robust = saving > 2 \u00d7 SE(saving), within noise = saving \u2264 2 \u00d7 SE(saving), "
                f"fastest=best = the chosen configuration is the fastest. SE(saving) = (E_chosen / E_fastest) \u00d7 "
                f"\u221a(r_chosen\u00b2 + r_fastest\u00b2), where r = (standard error of the mean E) / (mean E) over the repeats.\n"
                f"Notes: drift = (max t_std \u2212 min t_std) / mean t_std over the workload's standard runs, shown above 2.5% (the GPU was not steady); "
                f"flat = max t / min t \u2212 1 < 2% over all configurations; clock = clock_chosen / clock_fastest \u2212 1, shown beyond \u00b13%.\n"
                f"Power cap = share of the samples in the measurement window in which the software power cap was active "
                f"(power_cap_fraction, mean of the repeats), for the fastest and the chosen configuration; at 100% the GPU was power-limited "
                f"for the whole window. Every configuration is in data/fig04_{group}_configs.csv.")
        wrapped = "\n".join(textwrap.fill(p, int(width * 17)) for p in note.split("\n"))
        row_h, head_h, top_h = 0.27, 0.48, 0.5
        foot_h = 0.2 + 0.15 * (wrapped.count("\n") + 1)
        height = top_h + head_h + row_h * len(lines) + foot_h
        fig = plt.figure(figsize=(width, height), layout="none")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")
        x = pad
        xs = []
        for _, w, al, _ in cols:
            xs.append((x, x + w))
            x += w + gap
        ax.text(0.0, height - 0.12, f"{nice}: configuration choice per workload", fontsize=11, fontweight="bold",
                color=INK, va="top", ha="left")
        y = height - top_h
        for (h, w, al, _), (x0, x1) in zip(cols, xs):
            ax.text(x1 if al == "r" else x0, y - head_h + 0.06, h, fontsize=7.5, fontweight="bold", color=INK, va="bottom",
                    ha="right" if al == "r" else "left", linespacing=1.2)
        y -= head_h
        ax.plot([pad, width - pad], [y, y], color=INK2, lw=0.9)
        prev = None
        for r in lines:
            block = (r["d"], r["phase"]) if group == "split_kv" else r["d"]
            if prev is not None and block != prev:
                ax.plot([pad, width - pad], [y, y], color=AXIS, lw=0.9)
            prev = block
            for (h, w, al, get), (x0, x1) in zip(cols, xs):
                text = get(r)
                bold = h == "Verdict" and r["verdict"] == "robust"
                dim = h in ("Verdict", "Notes") and not bold
                ax.text(x1 if al == "r" else x0, y - row_h / 2, text, fontsize=7.5, va="center",
                        ha="right" if al == "r" else "left", color=INK2 if dim else INK, fontweight="bold" if bold else "normal")
            y -= row_h
            ax.plot([pad, width - pad], [y, y], color=GRID, lw=0.5)
        ax.text(0.0, foot_h - 0.1, wrapped, fontsize=7, color=INK2, va="top", ha="left", linespacing=1.35)
        os.makedirs(args.outdir, exist_ok=True)
        paths = []
        for ext in args.format:
            fig.savefig(os.path.join(args.outdir, f"fig04_{group}.{ext}"), dpi=args.dpi)
            paths.append(f"fig04_{group}.{ext}")
        plt.close(fig)
        paths += [write_csv(f"fig04_{group}", args, lines), write_csv(f"fig04_{group}_configs", args, configs)]
        print("  wrote " + ", ".join(paths))


def fig4(D, args):
    (fig4_pareto if args.fig4 == "plot" else fig4_table)(D, args)


# ----------------------------------------------------------------------------------------------
# Figure 5: paired bars, causal off/on and fp16/bf16
# ----------------------------------------------------------------------------------------------
def paired_bars(D, args, group, field, a, b, a_label, b_label, name, heading, note):
    if not (D.has("fa1", group) or D.has("fa2", group)):
        return print(f"  skipped: no results for {group}")
    ns = D.values(group, "seqlen")
    shapes = sorted({(int(i["batch"]), int(i["dim"])) for fl in ("fa1", "fa2") for i, _ in D.pairs.get((fl, group), [])},
                    key=lambda s: (s[0], s[1]))
    fig, axes = plt.subplots(2, len(ns), figsize=(5.6 * len(ns) + 0.6, 6.4), squeeze=False)
    width, gap = 0.11, 0.045
    table = []
    for c, n in enumerate(ns):
        for r, (key, ylabel) in enumerate(METRICS):
            ax = axes[r, c]
            ax.grid(axis="x", visible=False)
            top = 0
            for si, (batch, dim) in enumerate(shapes):
                for bi, backend in enumerate(BACKENDS):
                    base = si + (bi - 1) * (2 * width + gap)
                    vals = []
                    for vi, v in enumerate((a, b)):
                        cond = {"batch": batch, "dim": dim, "seqlen": n, field: v}
                        got = D.get(backend, group, **cond)
                        st = got[0][1] if got else None
                        vals.append(st)
                        x = base + (vi - 0.5) * width
                        if st and st["status"] == "ok":
                            ax.bar(x, st[key], width=width, color=tint(COLORS[backend], 0.42 if vi == 0 else 1.0),
                                   edgecolor=SURFACE, linewidth=0.7, zorder=3)
                            top = max(top, st[key])
                            table.append({"seqlen": n, "batch": batch, "dim": dim, "backend": backend, field: v,
                                          "ms_per_call": st["ms"], "joules_per_call": st["j"]})
                    ok = [s for s in vals if s and s["status"] == "ok"]
                    if len(ok) == 2:
                        ax.text(base, max(ok[0][key], ok[1][key]), f"{ok[1][key] / ok[0][key]:.2f}×",
                                ha="center", va="bottom", fontsize=6.2, color=INK2, zorder=5)
                    elif any(s and s["status"] == "OOM" for s in vals):
                        ax.text(base, 0, "OOM", rotation=90, ha="center", va="bottom", fontsize=6, color=INK2, zorder=5)
            ax.set_xticks(range(len(shapes)), [f"B = {b_}\nd = {d_}" for b_, d_ in shapes])
            ax.tick_params(axis="x", length=0)
            ax.set_ylim(0, top * 1.12 if top else 1)
            ax.set_ylabel(ylabel) if c == 0 else None
            if r == 0:
                ax.set_title(f"N = {fmt_n(n)}")
    # one key per backend: its light bar, then its dark bar, in its own colour
    handles = [(Patch(facecolor=tint(COLORS[b_], 0.42)), Patch(facecolor=COLORS[b_])) for b_ in BACKENDS]
    fig.legend(handles=handles, labels=[NAMES[b_] for b_ in BACKENDS], ncol=3, fontsize=8, loc="outside upper right",
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=2.6,
               title=f"light = {a_label},  dark = {b_label}", title_fontsize=8, alignment="right")
    title(fig, heading, f"Within each pair, the left bar (light) is {a_label} and the right bar (dark) is {b_label}. " + note)
    save(fig, name, args, table, ["seqlen", "batch", "dim", "backend", field, "ms_per_call", "joules_per_call"])


def fig5_paired(D, args):
    paired_bars(D, args, "causal_mask", "causal", "False", "True", "non-causal", "causal", "fig05_causal_mask",
                "Experiment 9: causal against non-causal attention",
                "Number above a pair = causal \u00f7 non-causal, for the quantity on that row's vertical axis. 8 heads, fp16, prefill. Causal has c = 1/2 "
                "in F = 4 \u00b7 B \u00b7 H \u00b7 N\u00b2 \u00b7 d \u00b7 c, so skipping every fully masked block would give 0.50\u00d7; "
                "'standard' computes the full N \u00d7 N scores either way.")
    paired_bars(D, args, "precision", "precision", "fp16", "bf16", "fp16", "bf16", "fig05_precision",
                "Experiment 8: fp16 against bf16",
                "Number above a pair = bf16 \u00f7 fp16, for the quantity on that row's vertical axis. 8 heads, causal, prefill. "
                "Both formats have the same Tensor Core peak on the A100 (312 TFLOPS), so a ratio of 1.00\u00d7 means no difference.")


# ----------------------------------------------------------------------------------------------
# Figure 6: prefill, decode and training
# ----------------------------------------------------------------------------------------------
def fig6_phases(D, args):
    if not (D.has("fa1", "phases") or D.has("fa2", "phases")):
        return print("  skipped: no results for experiment 10")
    shapes = sorted({(int(i["dim"]), int(i["seqlen"]), int(i["batch"])) for fl in ("fa1", "fa2") for i, _ in D.pairs.get((fl, "phases"), [])})
    phases = [("prefill", "Prefill", D.pct_key, "% of peak TFLOPS"), ("decode", "Decode", "pct_bw", "% of peak memory bandwidth"),
              ("training", "Training (forward + backward)", D.pct_key, "% of peak TFLOPS")]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6), squeeze=False)
    width = 0.26
    table = []
    for c, (phase, ptitle, key, ylabel) in enumerate(phases):
        for r, (k, yl) in enumerate(((key, ylabel), (D.gfw_key, "GFlops/W"))):
            ax = axes[r, c]
            ax.grid(axis="x", visible=False)
            top = 0
            for si, (dim, n, b) in enumerate(shapes):
                for bi, backend in enumerate(BACKENDS):
                    got = D.get(backend, "phases", dim=dim, seqlen=n, batch=b, phase=phase)
                    st = got[0][1] if got else None
                    x = si + (bi - 1) * (width + 0.02)
                    if st and st["status"] == "ok" and st.get(k) == st.get(k):
                        ax.bar(x, st[k], width=width, color=COLORS[backend], edgecolor=SURFACE, linewidth=0.8, zorder=3)
                        top = max(top, st[k])
                        table.append({"phase": phase, "dim": dim, "seqlen": n, "batch": b, "backend": backend,
                                      "metric": k, "value": st[k]})
                    elif st and st["status"] == "OOM":
                        ax.text(x, 0, "OOM", rotation=90, ha="center", va="bottom", fontsize=6, color=INK2, zorder=5)
            ax.set_xticks(range(len(shapes)), [f"{fmt_n(n)}\n{b}\n{d}" for d, n, b in shapes])
            ax.tick_params(axis="x", length=0)
            ax.set_ylim(0, top * 1.1 if top else 1)
            ax.set_ylabel(yl)
            if r == 0:
                ax.set_title(ptitle)
                if phase == "decode" and top > 100:
                    ax.axhline(100, color=AXIS, lw=0.8, zorder=2)
            if r == 1:
                ax.set_xlabel("sequence length N  /  batch B  /  head dimension d")
    backend_legend(fig, ncol=3)
    over = any(row["metric"] == "pct_bw" and row["value"] > 100 for row in table)
    title(fig, "Experiment 10: prefill, decode and training",
          "8 heads, fp16, default tile. Prefill and training: 100 \u00d7 (F / t) / 312 TFLOPS, with F = 4 \u00b7 B \u00b7 H \u00b7 N\u00b2 \u00b7 d \u00b7 c "
          "(training 3.5 \u00d7 F). Decode: 100 \u00d7 BW / 1555 GB/s, with BW = 2 \u00b7 B \u00b7 N \u00b7 H_kv \u00b7 d \u00b7 2 bytes / t, "
          "the K/V cache read once."
          + (" Values above 100% mean the cache stayed in the 40 MB L2 cache." if over else "")
          + " Decode does F / bytes = H / H_kv FLOPs per byte of K/V read (1 for 8 heads without grouped-query attention), against "
            "312 TFLOPS / 1555 GB/s \u2248 200 needed to reach the compute peak, so its GFlops/W is small by nature: compare backends within a phase, not phases.")
    save(fig, "fig06_phases", args, table, ["phase", "dim", "seqlen", "batch", "backend", "metric", "value"])


# ----------------------------------------------------------------------------------------------
FIGURES = {1: ("time and energy against N", (fig1_seqlen_batch, fig1_models)),
           2: ("speedup and energy-saving grid", (fig2_speedup_grid,)),
           3: ("percent of peak and GFlops/W", (fig3_efficiency,)),
           4: ("tile, shared-memory and split-KV choices (a table; --fig4 plot for energy against time)", (fig4,)),
           5: ("causal and precision, paired bars", (fig5_paired,)),
           6: ("prefill, decode and training", (fig6_phases,))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results", default="results", help="folder with the results CSV files")
    p.add_argument("--outdir", default="figures")
    p.add_argument("--only", type=int, nargs="+", choices=sorted(FIGURES), help="figure numbers; default all")
    p.add_argument("--format", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--tolerance", type=float, default=0.05, help="time band of figure 4")
    p.add_argument("--energy", choices=["total", "dynamic"], default="total",
                   help="GFlops/W and figure 4: total joules, or minus idle power")
    p.add_argument("--standard-from", choices=["fa1", "fa2"], default="fa2", help="results file for the `standard` curves")
    p.add_argument("--pct", choices=["peak", "clock"], default="peak",
                   help="percent of the 312 TFLOPS peak, or of the peak at the measured SM clock")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8], help="batch sizes for the experiment-4 charts, one pair of files each")
    p.add_argument("--xmax", type=float, default=25, help="figure 4: widest time difference shown, in percent")
    p.add_argument("--fig4", choices=["table", "plot"], default="table", help="figure 4 as a table or as energy-against-time panels")
    p.add_argument("--include-decode", action="store_true", help="figure 3: also count decode rows")
    p.add_argument("--peak-tflops", type=float, default=312.0)
    p.add_argument("--peak-clock-mhz", type=float, default=1410.0)
    p.add_argument("--peak-bw-gbs", type=float, default=1555.0)
    args = p.parse_args()

    rows = load_results(args.results)
    if not rows:
        sys.exit(f"no results files (fa1_*.csv, fa2_*.csv) in {args.results}/")
    set_style()
    D = Data(rows, args)
    failed = 0
    for num in args.only or sorted(FIGURES):
        print(f"figure {num}: {FIGURES[num][0]}")
        for fn in FIGURES[num][1]:
            try:
                fn(D, args)
            except Exception:  # keep going: one broken figure should not stop the others
                failed += 1
                traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
