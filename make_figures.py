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
  1  time, energy and power per call, three blocks, against sequence length N, batch size B, number of heads
     and head dimension (fig01_seqlen, fig01_batch, fig01_heads, fig01_dim; experiments 1 to 3, standard, FA-1
     and FA-2). N and B have one column for every value of the other one. Experiment 4 only varies N and B, so
     its models (--models, up to four, FA-2) get their own two files, fig01_models_seqlen and fig01_models_batch.
  2  speedup and energy saving over `standard` as bars, one panel per batch size, one group per N (exp. 1)
  3  percent of peak and GFlops/W for each experiment and FlashAttention version
  4  a table per experiment (5, 6, 7): one row per workload and one column for every configuration measured (tile and
     warps, shared-memory mode, number of splits), with its time and energy relative to the fastest (exp. 7 also
     shows how many splits FA-2 chose in its default cell); --fig4 plot
     draws energy against time with the 5% band instead
  5  causal against non-causal, and fp16 against bf16, as paired bars (exp. 9 and 8)
  6  prefill, decode and training as a 4 x 3 grid, one row for each of time, energy, percent of peak and
     GFlops/W and one column per phase, grouped by batch size; one head dimension (--phases-dim, default 128); decode as percent of peak bandwidth (exp. 10)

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
from matplotlib.patches import Patch, Rectangle  # noqa: E402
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
# The models drawn in figure 1, chosen for what experiment 4 varies: non-causal with d = 64 (modernbert-base),
# an odd head count, 25, with d = 64 (gpt2-xl), grouped-query attention with a 128K context (llama3.1-8b) and
# the most heads, 128 (llama3.1-405b). llama2-7b is left out: its lines lie under llama3.1-8b. Up to four can
# be drawn (--models). Line colours are slots 3 to 6 of the categorical palette (slots 1 and 2 are FA-1 and
# FA-2); the marker shapes tell the models apart without colour.
DEFAULT_MODELS = ["modernbert-base", "gpt2-xl", "llama3.1-8b", "llama3.1-405b"]
MODEL_COLORS = ["#00b894", "#f2a600", "#ee7fac", "#008a17"]
MODEL_MARKERS = ["o", "s", "^", "D"]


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
                watts = [a / (m / 1000) for a, m in zip(j, ms)]  # average board power during one call
                watts_dyn = [(a - b) / (m / 1000) for a, b, m in zip(j, idle, ms)]
                entry[backend] = {
                    "status": "ok", "n": len(rs), "ms": mean(ms), "j": mean(j),
                    "jd": mean([a - b for a, b in zip(j, idle)]),
                    "w": mean(watts), "wd": mean(watts_dyn),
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
# Figure 1: time, energy and power per call against N, B, heads and head dimension
# ----------------------------------------------------------------------------------------------
METRICS = (("ms", "time per call (ms)"), ("j", "energy per call (J)"))  # also used by figure 5


def sparse_ticks(ns, most=4):
    """At most `most` of the values, evenly spread, always including the first and last."""
    if len(ns) <= most:
        return ns
    idx = sorted({round(i * (len(ns) - 1) / (most - 1)) for i in range(most)})
    return [ns[i] for i in idx]


def plot_series(ax, ser, key, color, marker="o"):
    """One line over the values of the swept parameter; an x at the bottom where it ran out of memory."""
    xs = sorted(x for x in ser if ser[x]["status"] == "ok" and ser[x][key] == ser[x][key])
    if xs:
        ax.plot(xs, [ser[x][key] for x in xs], color=color, lw=1.6, marker=marker, ms=4.5, mec=SURFACE, mew=0.8,
                solid_capstyle="round", clip_on=False, zorder=3)
    oom = sorted(x for x in ser if ser[x]["status"] == "OOM")
    if oom:
        ax.plot(oom, [0.035] * len(oom), ls="", marker="x", ms=5, mew=1.2, color=color,
                transform=ax.get_xaxis_transform(), clip_on=False)
    return [ser[x][key] for x in xs]


def style_sweep(ax, xs, shown, log_y, subs=(1, 2, 5)):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(shown))
    ax.xaxis.set_minor_locator(FixedLocator([x for x in xs if x not in shown]))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_n))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.set_xlim(xs[0] / 1.15, xs[-1] * 1.15)
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_g))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major")
    ax.grid(False, which="minor")


def draw_blocks(args, name, heading, xkey, xlabel, colkey, cols, handles, note):
    """Three blocks: time, energy and power per call. cols = [(value of the other parameter, [line, ...])];
    with colkey None there is one column and the blocks sit side by side, otherwise the blocks are three rows
    and every value of the other parameter is a column. A line is a dict with label, color, marker, ser, source."""
    dyn = args.energy == "dynamic"
    ekey, pkey = ("jd", "wd") if dyn else ("j", "w")
    blocks = (("ms", "time per call (ms)", True), (ekey, "energy per call (J)", True), (pkey, "average power (W)", False))
    xs = sorted({x for _, lines in cols for ln in lines for x in ln["ser"]})
    single = colkey is None
    if single:
        fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.7), squeeze=False)
        at = lambda r, c: axes[0, r]
    else:
        fig, axes = plt.subplots(3, len(cols), figsize=(max(2.2 * len(cols) + 1.3, 12.8), 7.6), sharex=True, sharey="row", squeeze=False)
        at = lambda r, c: axes[r, c]
    short = max(len(fmt_n(x)) for x in xs) <= 2  # 1, 2, 4, ... 64: every value fits under a narrow panel
    shown = sparse_ticks(xs, 8 if single else 6 if short else 4)
    for r, (key, ylabel, log_y) in enumerate(blocks):
        tops = [0]
        for c, (cv, lines) in enumerate(cols):
            for ln in lines:
                tops += plot_series(at(r, c), ln["ser"], key, ln["color"], ln["marker"])
        vals = [v for v in tops if v > 0]
        subs = (1,) if log_y and vals and max(vals) / min(vals) > 1e3 else (1, 2, 5)  # fewer labels over many decades
        for c, (cv, lines) in enumerate(cols):
            ax = at(r, c)
            style_sweep(ax, xs, shown, log_y, subs)
            if not log_y and not dyn and args.tdp_w:
                ax.axhline(args.tdp_w, color=AXIS, lw=0.9, ls=":", zorder=1)
                tops.append(args.tdp_w)
            if single:
                ax.set_title(["Time per call", "Energy per call", "Average power"][r])
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
            else:
                if r == 0:
                    ax.set_title(f"{colkey} = {fmt_n(cv)}")
                if r == 2:
                    ax.set_xlabel(xlabel)
                if c == 0:
                    ax.set_ylabel(ylabel)
        if not log_y:
            for c in range(len(cols)):
                at(r, c).set_ylim(0, max(tops) * 1.1)
            if not dyn and args.tdp_w:
                at(r, 0).text(xs[0] / 1.1, args.tdp_w, f"{args.tdp_w:g} W (A100 PCIe spec)", fontsize=6.5, color=INK2, va="bottom")
    fig.legend(handles=handles, loc="outside upper right", ncol=4, fontsize=8)
    table = [{xkey: x, **({colkey: cv} if colkey else {}), "series": ln["label"], "source": ln["source"],
              "status": st["status"], "ms_per_call": st.get("ms", ""), "energy_per_call_j": st.get(ekey, ""),
              "power_w": st.get(pkey, "")}
             for cv, lines in cols for ln in lines for x, st in sorted(ln["ser"].items())]
    note = (note + (" One column per value of " + colkey + "." if colkey else "")
            + " Time and energy are means of the repeats; power = energy per call / time per call, the average "
            + ("power of the whole board minus idle power (E = E_board − P_idle × t)." if dyn else "power of the whole board, idle power included.")
            + " x = out of memory. Numbers are in data/" + name + ".csv.")
    title(fig, heading, note)
    save(fig, name, args, table)


def fig1_sweeps(D, args):
    """Experiments 1 to 3 (standard, FA-1, FA-2 on one layer shape) and, in their own files, the models of
    experiment 4, which only varies N and B. A model that has no results is left out; a column of the other
    parameter in which no line has results is left out."""
    backend_handles = lambda: [Line2D([], [], color=COLORS[b], lw=2, marker="o", ms=5, mec=SURFACE, mew=0.8, label=NAMES[b])
                               for b in BACKENDS] + [oom_proxy()]
    std_from = f" 'standard' from the {args.standard_from.upper().replace('FA', 'FA-')} job."

    def generic(group, xkey, **cond):
        lines = [dict(label=b, color=COLORS[b], marker="o", ser=D.series(b, group, xkey=xkey, **cond), source=group) for b in BACKENDS]
        return [ln for ln in lines if ln["ser"]]

    def keep(cols):
        return [(cv, lines) for cv, lines in cols if lines]

    # experiment 1: both parameters, so one column per value of the other one
    g = "seqlen_batch"
    if D.has("fa1", g) or D.has("fa2", g):
        bs, ns = D.values(g, "batch"), D.values(g, "seqlen")
        layer = "8 heads, head dimension 64, causal, fp16, prefill, default tile."
        draw_blocks(args, "fig01_seqlen", "Experiment 1: time, energy and power against sequence length N",
                    "seqlen", "sequence length N (tokens)", "B", keep([(b, generic(g, "seqlen", batch=b)) for b in bs]),
                    backend_handles(), layer + std_from)
        draw_blocks(args, "fig01_batch", "Experiment 1: time, energy and power against batch size B",
                    "batch", "batch size B", "N", keep([(n, generic(g, "batch", seqlen=n)) for n in ns]),
                    backend_handles(), layer + std_from)
    else:
        print("  skipped N and B files: no results for experiment 1")
    # experiments 2 and 3: one sweep each, no model applies
    for group, xkey, xlabel, what in (("heads", "heads", "number of heads H", "the number of heads H"),
                                      ("dim", "dim", "head dimension d", "the head dimension d")):
        if not (D.has("fa1", group) or D.has("fa2", group)):
            print(f"  skipped {xkey} file: no results for {group}")
            continue
        info = next(i for fl in ("fa2", "fa1") for i, _ in D.pairs.get((fl, group), []))
        held = (f"B = {info['batch']}, N = {info['seqlen']}, d = {info['dim']}" if group == "heads"
                else f"B = {info['batch']}, N = {info['seqlen']}, H = {info['heads']}")
        draw_blocks(args, f"fig01_{xkey}", f"Experiment {2 if group == 'heads' else 3}: time, energy and power against {what}",
                    xkey, xlabel, None, [(None, generic(group, xkey))], backend_handles(),
                    f"Held at {held}, causal, fp16, prefill, default tile." + std_from)

    # experiment 4: the models, FA-2 only, at the batch sizes and lengths they were run at
    models = [m for m in args.models if D.get("fa2", "models", experiment=m)]
    for m in args.models:
        if m not in models:
            print(f"  note: no FA-2 results for model {m}, left out")
    if not models:
        return print("  skipped model files: no FA-2 results for any of the chosen models")

    def model_lines(xkey, **cond):
        lines = [dict(label=m, color=MODEL_COLORS[i], marker=MODEL_MARKERS[i], source="models",
                      ser=D.series("fa2", "models", xkey=xkey, experiment=m, **cond)) for i, m in enumerate(models)]
        return [ln for ln in lines if ln["ser"]]

    infos = {m: D.get("fa2", "models", experiment=m)[0][0] for m in models}
    shapes = "; ".join(f"{m}: H = {i['heads']}, H_kv = {i['kv_heads']}, d = {i['dim']}" + ("" if i["causal"] == "True" else ", non-causal")
                       for m, i in infos.items())
    note = (f"One attention layer of each model, FA-2 only, fp16, prefill, default tile ({shapes}). A line stops where the model's "
            "maximum length ends or the layer ran out of memory.")
    handles = [Line2D([], [], color=MODEL_COLORS[i], lw=2, marker=MODEL_MARKERS[i], ms=5, mec=SURFACE, mew=0.8, label=m)
               for i, m in enumerate(models)] + [oom_proxy()]
    batches = sorted({int(i["batch"]) for m in models for i, _ in D.get("fa2", "models", experiment=m)})
    lengths = sorted({int(i["seqlen"]) for m in models for i, _ in D.get("fa2", "models", experiment=m)})
    draw_blocks(args, "fig01_models_seqlen", "Experiment 4: model layers against sequence length N",
                "seqlen", "sequence length N (tokens)", "B", keep([(b, model_lines("seqlen", batch=b)) for b in batches]), handles, note)
    draw_blocks(args, "fig01_models_batch", "Experiment 4: model layers against batch size B",
                "batch", "batch size B", "N", keep([(n, model_lines("batch", seqlen=n)) for n in lengths]), handles, note)


# ----------------------------------------------------------------------------------------------
# Figure 2: speedup and energy saving over standard, B against N
# ----------------------------------------------------------------------------------------------
def fig2_speedup_grid(D, args):
    """Speedup and energy saving over `standard` as grouped bars: one panel per batch size, one group per
    sequence length, FA-1 and FA-2 side by side. The dashed line is the baseline, `standard` itself."""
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

    fig, axes = plt.subplots(2, len(bs), figsize=(max(2.2 * len(bs) + 1.3, 12.8), 6.4), sharex=True, sharey="row", squeeze=False)
    rows = (("speedup", "speedup over standard (×)", 1.0), ("energy_saving_pct", "energy saving over standard (%)", 0.0))
    width, gap = 0.36, 0.04
    for r, (key, label, base) in enumerate(rows):
        vals = [c[key] for f in flashes for c in cells[f].values() if key in c]
        for c, b in enumerate(bs):
            ax = axes[r, c]
            ax.grid(axis="x", visible=False)
            ax.axhline(base, color=INK2, lw=0.9, ls="--", zorder=4)
            for j, n in enumerate(ns):
                for k, f in enumerate(flashes):
                    rec = cells[f].get((b, n))
                    if rec and key in rec:
                        ax.bar(j + (k - (len(flashes) - 1) / 2) * (width + gap), rec[key], width=width, color=COLORS[f],
                               edgecolor=SURFACE, linewidth=0.6, zorder=3)
                if any((cells[f].get((b, n)) or {}).get("standard") == "OOM" for f in flashes):  # no baseline to compare with
                    ax.plot([j], [0.035], ls="", marker="x", ms=5, mew=1.2, color=COLORS["standard"],
                            transform=ax.get_xaxis_transform(), clip_on=False)
            ax.set_xticks(range(len(ns)), [fmt_n(n) for n in ns])
            ax.tick_params(axis="x", length=0, labelsize=6.5)
            ax.set_xlim(-0.6, len(ns) - 0.4)
            if r == 0:
                ax.set_title(f"B = {b}")
            if r == 1:
                ax.set_xlabel("sequence length N")
            if c == 0:
                ax.set_ylabel(label)
        if vals:
            axes[r, 0].set_ylim((0, max(vals + [1.5]) * 1.1) if key == "speedup" else (min(vals + [0]) - 5, 100))
    fig.legend(handles=[Patch(facecolor=COLORS[f], label=NAMES[f]) for f in flashes]
               + [Line2D([], [], color=INK2, ls="--", lw=0.9, label="standard (baseline: 1×, 0%)"),
                  Line2D([], [], color=COLORS["standard"], marker="x", ls="", ms=5, mew=1.2, label="standard out of memory")],
               loc="outside upper right", ncol=4, fontsize=8)
    title(fig, "Experiment 1: FlashAttention against the `standard` baseline",
          "Each bar compares a version with the `standard` run in the same job. Speedup = t_standard / t_FA. "
          "Energy saving = 100 × (1 − E_FA / E_standard). x: standard ran out of memory, so there is no baseline.\n"
          "8 heads, head dimension 64, causal, fp16, prefill. 'standard' is naive PyTorch attention: "
          "S = Q Kᵀ / √d, P = softmax(S), O = P V. Numbers are in data/fig02_speedup_grid.csv.")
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


SM_COUNT = 108  # SMs of an A100. FA-2 2.5.6 gives its split rule this count unchanged (checked against the resources run)


def fa2_default_splits(dim, seqlen_q, seqlen_k, batch, heads, sms=SM_COUNT):
    """Number of splits FA-2 2.5.6 picks when it is left to choose (num_splits 0, no dropout): its own rule from
    flash_api.cpp (set_params_splitkv and num_splits_heuristic), written out again. It splits only when the grid is
    below 80% of the SMs, then takes the smallest eligible count whose wave efficiency is within 85% of the best.
    It reproduces every case in the resources run (see measured_default_splits); the CSV says where each value is from."""
    ceil = lambda a, b: -(-a // b)
    block_n = 256 if dim <= 64 else (128 if dim <= 128 else 64)  # the split-KV kernel's key block
    n_blocks = ceil(seqlen_k, block_n)
    grid = batch * heads * ceil(seqlen_q, 64)  # the split-KV kernel's query block is 64
    if grid >= 0.8 * sms:
        return 1
    top = min(128, sms, n_blocks)
    eligible = lambda n: n == 1 or ceil(n_blocks, n) != ceil(n_blocks, n - 1)  # same keys per split as n - 1: skip
    eff = []
    for n in range(1, top + 1):
        waves = grid * n / sms
        eff.append(waves / math.ceil(waves) if eligible(n) else 0.0)
    for n in range(1, top + 1):
        if eligible(n) and eff[n - 1] >= 0.85 * max(eff):
            return n
    return 1


def measured_default_splits(results_dir):
    """{(phase, d, causal, N, B, H): splits FA-2 chose} from results/fa2_resources.csv, which records the size of the
    grid of every kernel launch: splits = grid_blocks / (query blocks x B x H), with 1 query block in decode and
    N / 64 in prefill. A launch of the normal (non-split) kernel counts as 1. {} if the file is not there."""
    path = os.path.join(results_dir, "fa2_resources.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            kernel = r["kernel_name"]
            if r["backend"] != "fa2" or r["num_splits"] != "default" or r["phase"] not in ("prefill", "decode") \
                    or r["status"] == "OOM" or "combine" in kernel:
                continue
            n, b, h = int(r["seqlen"]), int(r["batch"]), int(r["heads"])
            if "flash_fwd_splitkv_kernel" in kernel:
                per_split = (1 if r["phase"] == "decode" else -(-n // 64)) * b * h
                if int(r["grid_blocks"]) % per_split:
                    continue
                splits = int(r["grid_blocks"]) // per_split
            elif kernel.startswith("void flash_fwd_kernel"):
                splits = 1
            else:
                continue
            out.setdefault((r["phase"], int(r["dim"]), r["causal"], n, b, h), splits)
    return out


def config_order(r):
    """Sort key for the configurations of experiments 5 to 7: the library default first, then by warps, tile and mode
    (experiment 5, 6) or by number of splits (experiment 7)."""
    if r["tile_m"] == "default":
        return (0, 0, 0, 0, 0, -1 if r["num_splits"] == "default" else int(r["num_splits"]))
    return (1, int(r["warps"]), int(r["tile_m"]), int(r["tile_n"]),
            int(r["q_in_regs"] == "True") + int(r["share_qk"] == "True"), 0)


def config_header(r):
    """Column header of one configuration, in up to three short lines."""
    if r["tile_m"] == "default":
        return f"splits\n{r['num_splits']}"
    head = f"{r['tile_m']}\u00d7{r['tile_n']}\n{r['warps']} warps"
    if r["q_in_regs"] == "True":
        head += "\nq_in_regs" + ("\n+ share_qk" if r["share_qk"] == "True" else "")
    return head


def fig4_table(D, args):
    """One table per experiment (5, 6, 7), one row per workload. Every configuration the experiment measures has its
    own column (time on top, energy below, both relative to the workload's fastest); the chosen one (lowest energy
    within the time band) is shaded and bold and the library default is outlined. A configuration that failed shows
    OOM or unsupported. Every configuration is also in data/fig04_<group>_configs.csv (one row each) and as
    time[...] and energy[...] columns of data/fig04_<group>.csv."""
    pargs = SimpleNamespace(tolerance=args.tolerance, energy=args.energy)
    tol = 100 * args.tolerance
    for group in ("tiles", "smem_modes", "split_kv"):
        every = [r for r in D.rows if r["group"] == group and r["backend"] != "standard"]
        rows = [r for r in every if r["status"] == "ok"]
        if not rows:
            print(f"  skipped {group}: no results")
            continue
        work = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            work[tuple(r[k] for k in pareto.GROUP)][pareto.config_label(r)].append(r)
        # every configuration that was run, in a fixed order, and the ones that failed per workload
        meta, failed = {}, collections.defaultdict(dict)
        for r in every:
            lab = pareto.config_label(r)
            meta.setdefault(lab, r)
            if r["status"] != "ok":
                failed[tuple(r[k] for k in pareto.GROUP)].setdefault(lab, "OOM" if r["status"] == "OOM" else "unsupported")
        labels = sorted(meta, key=lambda lab: config_order(meta[lab]))
        known, used = {}, collections.Counter()
        if group == "split_kv":  # the number of splits FA-2 chose in its `default` column
            known = measured_default_splits(args.results)
            same = sum(fa2_default_splits(d, 1 if ph == "decode" else n, n, b, h) == v for (ph, d, c, n, b, h), v in known.items())
            print(f"  split-KV default: the rule in this script matches {same} of the {len(known)} cases in {args.results}/fa2_resources.csv"
                  if known else f"  split-KV default: no {args.results}/fa2_resources.csv, so every count comes from the rule in this script")
        lines, configs = [], []
        for s in pareto.summarize([r for r in D.rows if r["group"] == group and r["status"] == "ok"], pargs):
            wkey = tuple(s[k] for k in pareto.GROUP)
            stats = {}
            for label, rs in work[wkey].items():
                stats[label] = (pareto.mean_se([float(r["ms_per_call"]) for r in rs])[0],
                                pareto.mean_se([pareto.energy(r, args.energy) for r in rs])[0],
                                pareto.is_default(rs[0]), rs[0], pareto.mean_cap(rs))
            t0, e0 = stats[s["fastest"]][:2]
            rel = {lab: (100 * (v[0] / t0 - 1), 100 * (v[1] / e0 - 1)) for lab, v in stats.items()}
            dflt = next((lab for lab, v in stats.items() if v[2]), None)
            ident = {"experiment": group, "flash": s["flash"], "precision": s["precision"], "phase": s["phase"],
                     "d": int(s["dim"]), "N": int(s["seqlen"]), "B": int(s["batch"]), "H": int(s["heads"]),
                     "causal": s["causal"]}
            line = {**ident, "fastest": s["fastest"], "chosen": s["chosen"], "default": dflt or "",
                    "chosen_time_pct": rel[s["chosen"]][0], "chosen_energy_pct": rel[s["chosen"]][1],
                    "default_time_pct": rel[dflt][0] if dflt else "", "default_energy_pct": rel[dflt][1] if dflt else "",
                    "fastest_cap_pct": s["fastest_cap_pct"], "chosen_cap_pct": s["chosen_cap_pct"],
                    "verdict": s["verdict"], "flags": s["flags"]}
            if group == "split_kv":
                key = (s["phase"], int(s["dim"]), str(s["causal"]), int(s["seqlen"]), int(s["batch"]), int(s["heads"]))
                source = "resources run" if key in known else "FA-2 rule"
                used[source] += 1
                line["default_splits"] = known[key] if key in known else fa2_default_splits(
                    int(s["dim"]), 1 if s["phase"] == "decode" else int(s["seqlen"]), int(s["seqlen"]), int(s["batch"]), int(s["heads"]))
                line["default_splits_source"] = source
            for lab in labels:  # one value per configuration: percent, the failure, or empty if it was not run
                line[f"time[{lab}]"], line[f"energy[{lab}]"] = rel.get(lab, (failed[wkey].get(lab, ""),) * 2)
            lines.append(line)
            for lab, (x, y) in rel.items():
                r0 = stats[lab][3]
                configs.append({**ident, "configuration": lab, "tile_m": r0["tile_m"], "tile_n": r0["tile_n"],
                                "warps": r0["warps"], "q_in_regs": r0["q_in_regs"], "share_qk": r0["share_qk"],
                                "num_splits": r0["num_splits"], "time_vs_fastest_pct": x, "energy_vs_fastest_pct": y,
                                "power_cap_pct": "" if math.isnan(stats[lab][4]) else 100 * stats[lab][4],
                                "default": lab == dflt, "fastest": lab == s["fastest"], "chosen": lab == s["chosen"],
                                "verdict": s["verdict"], "flags": s["flags"]})
        lines.sort(key=lambda r: (r["d"], r["phase"], r["N"], r["B"], r["H"]))

        def cell(r, lab):
            t, e = r[f"time[{lab}]"], r[f"energy[{lab}]"]
            if isinstance(t, float):
                return f"{signed_pct(t)}\n{signed_pct(e)}"
            return t or "\u2013"  # OOM, unsupported, or a dash for a configuration that was not run for this workload

        # columns: header, width in inches, alignment, text of a row, configuration (None for the others)
        txt = lambda lab_len: max(0.9, 0.062 * lab_len + 0.1)
        cols = [("d", 0.45, "l", lambda r: str(r["d"]), None)]
        if group == "split_kv":
            cols += [("phase", 0.65, "l", lambda r: r["phase"], None), ("N", 0.6, "r", lambda r: fmt_n(r["N"]), None),
                     ("H", 0.4, "r", lambda r: str(r["H"]), None)]
        else:
            cols += [("N", 0.6, "r", lambda r: fmt_n(r["N"]), None), ("B", 0.4, "r", lambda r: str(r["B"]), None)]
        cols += [(config_header(meta[lab]), 0.66, "r", lambda r, lab=lab: cell(r, lab), lab) for lab in labels]
        cols += [("Fastest", txt(max(len(r["fastest"]) for r in lines)), "l", lambda r: r["fastest"], None),
                 ("Chosen", txt(max(len(r["chosen"]) for r in lines)), "l", lambda r: r["chosen"], None),
                 ("Power cap\nfastest / chosen", 1.35, "r", lambda r: cap_text(r), None),
                 ("Verdict", 1.0, "l", lambda r: r["verdict"], None), ("Notes", 1.3, "l", lambda r: r["flags"], None)]
        gap, tight = 0.18, 0.07  # space between columns; between two configuration columns
        pad = 0.15
        gaps = [tight if c[4] and n[4] else gap for c, n in zip(cols, cols[1:])]
        width = pad * 2 + sum(c[1] for c in cols) + sum(gaps)
        nice = {"tiles": "Experiment 5: tile size and warps", "smem_modes": "Experiment 6: shared-memory modes",
                "split_kv": "Experiment 7: split-KV"}[group]
        what = {"tiles": "tile (M \u00d7 N) and number of warps", "smem_modes": "tile, warps and shared-memory mode",
                "split_kv": "number of splits of the keys and values, default = FA-2 chooses"}[group]
        note = (f"One row per workload, FA-2. One column per configuration measured ({what}); in each cell the top number is the time change "
                f"= 100 \u00d7 (t / t_fastest \u2212 1) and the bottom number the energy change = 100 \u00d7 (E / E_fastest \u2212 1), "
                f"means of the repeats, so the fastest is 0.0% / 0.0% and a negative energy means less energy than the fastest. "
                f"Chosen (shaded, bold) = the configuration with the lowest E among those with t \u2264 {1 + args.tolerance:g} \u00d7 t_fastest. "
                f"Outlined = the library default setting. OOM = ran out of memory, unsupported = the build or GPU does not support it, "
                f"\u2013 = not run for this workload.\n"
                f"Verdict: with saving = 1 \u2212 E_chosen / E_fastest, robust = saving > 2 \u00d7 SE(saving), within noise = saving \u2264 2 \u00d7 SE(saving), "
                f"fastest=best = the chosen configuration is the fastest. SE(saving) = (E_chosen / E_fastest) \u00d7 "
                f"\u221a(r_chosen\u00b2 + r_fastest\u00b2), where r = (standard error of the mean E) / (mean E) over the repeats.\n"
                f"Notes: drift = (max t_std \u2212 min t_std) / mean t_std over the workload's standard runs, shown above 2.5% (the GPU was not steady); "
                f"flat = max t / min t \u2212 1 < 2% over all configurations; clock = clock_chosen / clock_fastest \u2212 1, shown beyond \u00b13%.\n"
                f"Power cap = share of the samples in the measurement window in which the software power cap was active "
                f"(power_cap_fraction, mean of the repeats), for the fastest and the chosen configuration; at 100% the GPU was power-limited "
                f"for the whole window. Every configuration is in data/fig04_{group}_configs.csv, and the cells above are the time[...] and "
                f"energy[...] columns of data/fig04_{group}.csv."
                + (f"\nThe small number under the default cell is how many splits FA-2 chose on its own (1 = no split): grid_blocks / "
                   f"(query blocks \u00d7 B \u00d7 H) from the resources run for {used['resources run']} rows, and FA-2's own selection rule, "
                   f"written out again in make_figures.py, for {used['FA-2 rule']} rows"
                   + (f" (it reproduces {same} of {len(known)} cases the resources run has)." if known else ".") if group == "split_kv" else ""))
        wrapped = "\n".join(textwrap.fill(p, int(width * 17)) for p in note.split("\n"))
        sup_h = 0.28  # the line over the configuration columns
        head_lines = max(c[0].count("\n") + 1 for c in cols)
        row_h, head_h, top_h = (0.52 if group == "split_kv" else 0.4), 0.2 + 0.14 * head_lines + sup_h, 0.5
        foot_h = 0.2 + 0.15 * (wrapped.count("\n") + 1)
        height = top_h + head_h + row_h * len(lines) + foot_h
        fig = plt.figure(figsize=(width, height), layout="none")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")
        x = pad
        xs = []
        for (_, w, _, _, _), g in zip(cols, gaps + [0]):
            xs.append((x, x + w))
            x += w + g
        ax.text(0.0, height - 0.12, f"{nice}: every configuration for each workload", fontsize=11, fontweight="bold",
                color=INK, va="top", ha="left")
        y = height - top_h
        cfg_x = [xs[i] for i, c in enumerate(cols) if c[4]]
        ax.text((cfg_x[0][0] + cfg_x[-1][1]) / 2, y - 0.1, "time (top) and energy (bottom) relative to the fastest", fontsize=7.5,
                color=INK2, va="center", ha="center")
        ax.plot([cfg_x[0][0], cfg_x[-1][1]], [y - sup_h + 0.03] * 2, color=AXIS, lw=0.8)
        for (h, w, al, _, _), (x0, x1) in zip(cols, xs):
            ax.text(x1 if al == "r" else x0, y - head_h + 0.06, h, fontsize=7.5, fontweight="bold", color=INK, va="bottom",
                    ha="right" if al == "r" else "left", multialignment="right" if al == "r" else "left", linespacing=1.2)
        y -= head_h
        ax.plot([pad, width - pad], [y, y], color=INK2, lw=0.9)
        prev = None
        for r in lines:
            block = (r["d"], r["phase"]) if group == "split_kv" else r["d"]
            if prev is not None and block != prev:
                ax.plot([pad, width - pad], [y, y], color=AXIS, lw=0.9)
            prev = block
            for (h, w, al, get, lab), (x0, x1) in zip(cols, xs):
                text = get(r)
                bold = (h == "Verdict" and r["verdict"] == "robust") or (lab is not None and lab == r["chosen"])
                dim = (h in ("Verdict", "Notes") and not bold) or (lab is not None and not text[0] in "+\u2212-0")
                if lab is not None:  # shade the chosen cell, outline the default one
                    box = dict(xy=(x0 - tight / 2, y - row_h + 0.02), width=w + tight, height=row_h - 0.04)
                    if lab == r["chosen"]:
                        ax.add_patch(Rectangle(**box, facecolor=BLUE_RAMP[0], edgecolor="none", zorder=0))
                    if lab == r["default"]:
                        ax.add_patch(Rectangle(**box, facecolor="none", edgecolor=INK2, linewidth=0.8, zorder=1))
                split_row = group == "split_kv" and lab is not None  # leaves room under the numbers for the split count
                ax.text(x1 if al == "r" else x0, y - (0.23 if split_row else row_h / 2), text, fontsize=7.2 if lab else 7.5, va="center",
                        ha="right" if al == "r" else "left", multialignment="right" if al == "r" else "left", linespacing=1.25,
                        color=INK2 if dim else INK, fontweight="bold" if bold else "normal", zorder=3)
                if split_row and lab == "default" and r.get("default_splits") and text[0] in "+\u2212-0":
                    n = r["default_splits"]
                    ax.text(x1, y - 0.43, f"({n} split{'' if n == 1 else 's'})", fontsize=6.3, color=INK2, va="center", ha="right", zorder=3)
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
def paired_bars(D, args, group, field, a, b, a_label, b_label, name, heading, note, power=False):
    if not (D.has("fa1", group) or D.has("fa2", group)):
        return print(f"  skipped: no results for {group}")
    ns = D.values(group, "seqlen")
    shapes = sorted({(int(i["batch"]), int(i["dim"])) for fl in ("fa1", "fa2") for i, _ in D.pairs.get((fl, group), [])},
                    key=lambda s: (s[0], s[1]))
    rows = METRICS + (("w", "average power (W)"),) if power else METRICS  # power = energy per call / time per call
    fig, axes = plt.subplots(len(rows), len(ns), figsize=(5.6 * len(ns) + 0.6, 3.2 * len(rows)), squeeze=False)
    width, gap = 0.11, 0.045
    table = []
    for c, n in enumerate(ns):
        for r, (key, ylabel) in enumerate(rows):
            ax = axes[r, c]
            ax.grid(axis="x", visible=False)
            top = 0
            if key == "w" and args.tdp_w:
                ax.axhline(args.tdp_w, color=AXIS, lw=0.9, ls=":", zorder=1)
                top = args.tdp_w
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
                                          "ms_per_call": st["ms"], "joules_per_call": st["j"],
                                          **({"power_w": st["w"]} if power else {})})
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
    title(fig, heading, f"Within each pair, the left bar (light) is {a_label} and the right bar (dark) is {b_label}. " + note
          + (" Power = energy per call / time per call, the average power of the whole board, idle power included." if power else ""))
    save(fig, name, args, table, ["seqlen", "batch", "dim", "backend", field, "ms_per_call", "joules_per_call"] + (["power_w"] if power else []))


def fig5_paired(D, args):
    paired_bars(D, args, "causal_mask", "causal", "False", "True", "non-causal", "causal", "fig05_causal_mask",
                "Experiment 9: causal against non-causal attention",
                "Number above a pair = causal \u00f7 non-causal, for the quantity on that row's vertical axis. 8 heads, fp16, prefill. Causal has c = 1/2 "
                "in F = 4 \u00b7 B \u00b7 H \u00b7 N\u00b2 \u00b7 d \u00b7 c, so skipping every fully masked block would give 0.50\u00d7; "
                "'standard' computes the full N \u00d7 N scores either way.", power=True)
    paired_bars(D, args, "precision", "precision", "fp16", "bf16", "fp16", "bf16", "fig05_precision",
                "Experiment 8: fp16 against bf16",
                "Number above a pair = bf16 \u00f7 fp16, for the quantity on that row's vertical axis. 8 heads, causal, prefill. "
                "Both formats have the same Tensor Core peak on the A100 (312 TFLOPS), so a ratio of 1.00\u00d7 means no difference.", power=True)


# ----------------------------------------------------------------------------------------------
# Figure 6: prefill, decode and training
# ----------------------------------------------------------------------------------------------
def fig6_phases(D, args):
    """Experiment 10 as a 4 x 3 grid: one row per quantity (time, energy, throughput as a percent of peak,
    GFlops/W), one column per phase (prefill, decode, training). Bars are grouped by batch size; inside a group
    each backend has one bar per sequence length (light = the shorter one, dark = the longer one)."""
    dim = args.phases_dim
    if not (D.has("fa1", "phases") or D.has("fa2", "phases")):
        return print("  skipped: no results for experiment 10")
    cond = {"dim": dim}
    batches = sorted({int(i["batch"]) for fl in ("fa1", "fa2") for i, _ in D.pairs.get((fl, "phases"), []) if int(i["dim"]) == dim})
    lengths = sorted({int(i["seqlen"]) for fl in ("fa1", "fa2") for i, _ in D.pairs.get((fl, "phases"), []) if int(i["dim"]) == dim})
    if not batches:
        return print(f"  skipped: no results for experiment 10 with head dimension {dim}")
    dyn = args.energy == "dynamic"
    ekey = "jd" if dyn else "j"
    phases = [("prefill", "Prefill", D.pct_key, "% of peak TFLOPS"), ("decode", "Decode", "pct_bw", "% of peak memory bandwidth"),
              ("training", "Training (fwd + bwd)", D.pct_key, "% of peak TFLOPS")]
    cols = [("ms", "time per call", lambda p: "time per call (ms)", True),
            (ekey, "energy per call" + (" (idle subtracted)" if dyn else " (whole board)"), lambda p: "energy per call (J)", True),
            (None, "throughput", lambda p: f"throughput ({p[3]})", False),
            (D.gfw_key, "GFlops/W", lambda p: "GFlops/W", False)]
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 11.0), squeeze=False)
    gap = 0.05
    width = min(0.14, 0.84 / (3 * len(lengths)))  # the 3 backends' bars together stay inside one group, whatever the number of lengths
    shades = [0.42 + 0.58 * i / max(len(lengths) - 1, 1) for i in range(len(lengths))]
    table = []
    for r, ph in enumerate(phases):
        phase = ph[0]
        for c, (key, ctitle, ylabel, log_y) in enumerate(cols):
            k = key or ph[2]
            ax = axes[c, r]
            ax.grid(axis="x", visible=False)
            vals = []
            for gi, b in enumerate(batches):
                for bi, backend in enumerate(BACKENDS):
                    for ni, n in enumerate(lengths):
                        got = D.get(backend, "phases", dim=dim, seqlen=n, batch=b, phase=phase)
                        st = got[0][1] if got else None
                        x = gi + (bi - 1) * (len(lengths) * width + gap) + (ni - (len(lengths) - 1) / 2) * width
                        if st and st["status"] == "ok" and st.get(k) == st.get(k):
                            ax.bar(x, st[k], width=width, color=tint(COLORS[backend], shades[ni]), edgecolor=SURFACE, linewidth=0.7, zorder=3)
                            vals.append(st[k])
                            table.append({"phase": phase, "dim": dim, "seqlen": n, "batch": b, "backend": backend,
                                          "metric": k, "value": st[k]})
                        elif st and st["status"] == "OOM":
                            ax.text(x, 0.02, "OOM", rotation=90, ha="center", va="bottom", fontsize=6, color=INK2, zorder=5,
                                    transform=ax.get_xaxis_transform())
            ax.set_xticks(range(len(batches)), [f"B = {b}" for b in batches])
            ax.tick_params(axis="x", length=0)
            if log_y and vals:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,) if max(vals) / min(vals) > 1e3 else (1, 2, 5)))
                ax.yaxis.set_major_formatter(FuncFormatter(fmt_g))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.set_ylim(min(vals) / 2, max(vals) * 1.5)
            else:
                ax.set_ylim(0, max(vals) * 1.1 if vals else 1)
                if key is None and phase == "decode" and vals and max(vals) > 100:
                    ax.axhline(100, color=AXIS, lw=0.8, zorder=2)
            if r == 0 or key is None:  # one label per row; the throughput row keeps its own, its unit differs in decode
                ax.set_ylabel(ylabel(ph), fontsize=7.5)
            if c == 0:
                ax.set_title(ph[1])
    handles = [tuple(Patch(facecolor=tint(COLORS[b_], s)) for s in shades) for b_ in BACKENDS]
    fig.legend(handles=handles, labels=[NAMES[b_] for b_ in BACKENDS], ncol=3, fontsize=8, loc="outside upper right",
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=2.6, alignment="right",
               title="bars light to dark: N = " + ", ".join(fmt_n(n) for n in lengths), title_fontsize=8)
    over = any(row["metric"] == "pct_bw" and row["value"] > 100 for row in table)
    title(fig, f"Experiment 10: prefill, decode and training, head dimension {dim}",
          f"8 heads, fp16, default tile, grouped by batch size B. Time and energy are per call (energy of the whole board"
          + (", idle power subtracted" if dyn else ", idle power included") + "), on a log axis; OOM = the layer did not fit. "
          "Prefill and training: 100 × (F / t) / 312 TFLOPS, with F = 4 · B · H · N² · d · c (training 3.5 × F). "
          "Decode: 100 × BW / 1555 GB/s, with BW = 2 · B · N · H_kv · d · 2 bytes / t, the K/V cache read once."
          + (" Values above 100% mean the cache stayed in the 40 MB L2 cache." if over else "")
          + " Decode does F / bytes = H / H_kv FLOPs per byte of K/V read, against 312 TFLOPS / 1555 GB/s ≈ 200 needed to reach "
            "the compute peak, so its GFlops/W is small by nature: compare backends within a phase, not phases. "
            f"Numbers are in data/fig06_phases.csv.")
    save(fig, "fig06_phases", args, table, ["phase", "dim", "seqlen", "batch", "backend", "metric", "value"])


# ----------------------------------------------------------------------------------------------
FIGURES = {1: ("time, energy and power against N, B, heads and head dimension; models of experiment 4", (fig1_sweeps,)),
           2: ("speedup and energy saving over standard, as bars", (fig2_speedup_grid,)),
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
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=MODELS,
                   help="the models of experiment 4 drawn in fig01_models_* (at most 4); models without results are left out")
    p.add_argument("--tdp-w", type=float, default=250.0, help="figure 1: board power line in the power block, 0 for none")
    p.add_argument("--xmax", type=float, default=25, help="figure 4: widest time difference shown, in percent")
    p.add_argument("--fig4", choices=["table", "plot"], default="table", help="figure 4 as a table or as energy-against-time panels")
    p.add_argument("--phases-dim", type=int, default=128, choices=[64, 128], help="figure 6: the head dimension drawn")
    p.add_argument("--include-decode", action="store_true", help="figure 3: also count decode rows")
    p.add_argument("--peak-tflops", type=float, default=312.0)
    p.add_argument("--peak-clock-mhz", type=float, default=1410.0)
    p.add_argument("--peak-bw-gbs", type=float, default=1555.0)
    args = p.parse_args()
    if len(args.models) > len(MODEL_COLORS):
        p.error(f"--models: at most {len(MODEL_COLORS)} models")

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
