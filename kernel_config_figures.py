#!/usr/bin/env python3
"""Figures for the kernel-configuration experiments (tile size, warps, shared-memory mode), laid out like exp10.

Rows: time per call (ms), energy per call (J) and GFlops/W, all on log axes. Columns: sequence length N, grouped by batch size B.
One bar per configuration of the full sweep. Color = the tile (the same hue in every figure; the default tile, 128x64, is always
amber), and where a tile appears with several warp counts or shared-memory modes, lighter and darker shades tell them apart
(lightest = the smallest value). A black outline marks the default configuration. --palette tile re-steps the shades so they
pass the color-vision checks; --palette safe uses three hue families instead.

Head dimensions: --dims 64 128 (the default) puts both in one figure, one column each on a shared scale; --dims 128 draws one.

Inputs (all semicolon- or comma-separated; the delimiter is detected):
  --tiles    wide file of the tile sweep           (exp05_tile_sweep.csv)
  --warps    wide file of the warp sweep           (exp05_warp_sweep.csv)
  --smem     wide file of the shared-memory modes  (exp06_smem_modes.csv)
  --summary  results summary with the absolute time and energy of the fastest and the chosen configuration of every
             workload (columns experiment, dim, seqlen, batch, fastest, fastest_ms, fastest_j, chosen, chosen_ms, chosen_j)

The wide files hold time[...] and energy[...] as percentages relative to the fastest configuration of that file. The summary
gives one absolute anchor per workload, and that anchor turns every percentage into ms and J. The script checks that the anchors
agree with each other and prints how well the colors hold up under color-vision deficiency.

    python kernel_config_figures.py --summary results_summary.csv --tiles exp05_tile_sweep.csv \\
        --warps exp05_warp_sweep.csv --smem exp06_smem_modes.csv --out figures

Any of --tiles, --warps, --smem may be left out. Needs only matplotlib (Python 3.8+).
"""
import argparse
import csv
import itertools
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# ------------------------------------------------------------------------------------------------ colors
INK, AXIS, GRID, SURFACE = "#000000", "#c2c2c2", "#e7e7e7", "#ffffff"
FAMILIES = ("#ee7fac", "#008a17", "#6a4ce2")  # categorical slots magenta, green, violet: the triple that keeps the most
#                                                distance between all nine bars under protan, deutan and tritan simulation
LEVELS = (0.77, 0.61, 0.45)  # OKLCH lightness of the three shades, light to dark; 0.16 apart so every step reads as a step
# palette "tile": one hue per tile, the same in every figure (the default tile, 128x64, is always amber), shades by lightness
TILE_HUES = {(64, 64): "#257de0", (64, 128): "#f47230", (64, 256): "#00b894", (128, 64): "#f2a600", (128, 128): "#ee7fac",
             (256, 64): "#008a17"}
ORIGINAL_KEEP = (0.55, 0.78, 1.0)  # palette "original": the tile hue mixed with white; 1.0 is the hue itself
TILE_LEVELS = (0.779, 0.627, 0.475)  # as dark as the steps can go: the darkest amber is the one color a hair under chroma 0.10

MACHADO = {  # Machado, Oliveira and Fernandes (2009), severity 1, linear RGB
    "protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900)),
}
NORMAL_FLOOR, CVD_TARGET, CVD_FLOOR = 15.0, 8.0, 6.0  # OKLab distance x 100 (thresholds of the dataviz skill)


def cbrt(x):  # math.cbrt only exists from Python 3.11
    return math.copysign(abs(x) ** (1 / 3), x)


def s2l(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def l2s(c):
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def lin(h):
    h = h.lstrip("#")
    return [s2l(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)]


def to_hex(rgb):
    return "#" + "".join(f"{round(255 * l2s(c)):02x}" for c in rgb)


def oklab(c):
    r, g, b = c
    l, m, s = (cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b),
               cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b),
               cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def from_oklab(L, a, b):
    l, m, s = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, \
              (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)


def shade(hex_color, L):
    """The color of the same hue at OKLCH lightness L, with the most chroma that fits the sRGB gamut (up to 0.17)."""
    _, a0, b0 = oklab(lin(hex_color))
    hue, c = math.atan2(b0, a0), min(math.hypot(a0, b0) * 1.15, 0.17)
    while c > 0:
        rgb = from_oklab(L, c * math.cos(hue), c * math.sin(hue))
        if all(-1e-4 <= x <= 1 + 1e-4 for x in rgb):
            return to_hex(rgb)
        c -= 0.002
    return to_hex(from_oklab(L, 0, 0))


def tint(hex_color, keep):
    h = hex_color.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return "#" + "".join(f"{round(255 * (1 - (1 - x) * keep)):02x}" for x in c)


def delta_e(h1, h2, kind=None):
    def conv(h):
        c = lin(h)
        if kind:
            M = MACHADO[kind]
            c = [max(0.0, min(1.0, sum(M[i][j] * c[j] for j in range(3)))) for i in range(3)]
        return oklab(c)
    return 100 * math.dist(conv(h1), conv(h2))


def cvd_report(name, colors):
    """Worst distance between neighboring bars of a group (the order of the key) and between any two colors."""
    lines = []
    for label, pairs in (("neighbors", list(zip(colors, colors[1:]))), ("any two", list(itertools.combinations(colors, 2)))):
        worst = {k or "normal": min(delta_e(a, b, k) for a, b in pairs) for k in (None, "protan", "deutan", "tritan")}
        if label == "neighbors":
            ok = worst["normal"] >= NORMAL_FLOOR and min(worst["protan"], worst["deutan"]) >= CVD_TARGET
            verdict = "PASS" if ok else "CHECK"
        else:
            verdict = "ok: key order and lightness help" if min(worst["protan"], worst["deutan"], worst["tritan"]) >= CVD_FLOOR \
                else "weak"
        lines.append(f"    {label:9s} " + "  ".join(f"{k} {v:4.1f}" for k, v in worst.items()) + f"   [{verdict}]")
    print(f"  colors of {name}: " + " ".join(colors))
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ data
def read(path):
    with open(path, newline="") as f:
        text = f.read()
    delim = ";" if text.split("\n", 1)[0].count(";") > text.split("\n", 1)[0].count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delim))


def parse(cfg):
    """'128,64,4 q_in_regs share_qk' -> (tile_m, tile_n, warps, q_in_regs, share_qk)"""
    p = cfg.split(" ")
    m, n, w = (int(x) for x in p[0].split(","))
    return m, n, w, "q_in_regs" in p[1:], "share_qk" in p[1:]


class Sweep:
    """One wide file, turned into absolute values."""

    def __init__(self, path, experiment, summary, dim):
        self.rows = {}
        self.dim = dim
        for r in read(path):
            if int(r["d"]) == dim:
                self.rows[(int(r["N"]), int(r["B"]))] = r
        if not self.rows:
            sys.exit(f"{path}: no rows with d = {dim}")
        self.heads = int(next(iter(self.rows.values()))["H"])
        self.causal = next(iter(self.rows.values()))["causal"] == "True"
        self.default = next(iter(self.rows.values()))["default"]
        self.ns = sorted({n for n, _ in self.rows})
        self.bs = sorted({b for _, b in self.rows})
        self.cfgs = [k[5:-1] for k in next(iter(self.rows.values())) if k.startswith("time[")]
        self.anchors = {}  # (N, B) -> [(config, ms, J)] absolute values from the summary
        for key, r in self.rows.items():
            s = summary.get((experiment, dim) + (key[0], key[1]))
            if not s:
                continue
            for which in ("fastest", "chosen"):
                if s[which] in self.cfgs:
                    self.anchors.setdefault(key, []).append((s[which], float(s[which + "_ms"]), float(s[which + "_j"])))

    def pct(self, key, cfg):
        r = self.rows[key]
        return float(r["time[" + cfg + "]"]), float(r["energy[" + cfg + "]"])

    def scale(self, key):
        """(ms, J) of the 0% configuration of this file, from the first anchor; None if the summary has no anchor here."""
        if key not in self.anchors:
            return None
        cfg, ms, j = self.anchors[key][0]
        tp, ep = self.pct(key, cfg)
        return ms / (1 + tp / 100), j / (1 + ep / 100)

    def check(self):
        """Largest disagreement between two anchors of one workload, in percent."""
        worst = 0.0
        for key, anc in self.anchors.items():
            for (c1, m1, j1), (c2, m2, j2) in itertools.combinations(anc, 2):
                t1, e1 = self.pct(key, c1)
                t2, e2 = self.pct(key, c2)
                worst = max(worst, abs(m1 / (1 + t1 / 100) / (m2 / (1 + t2 / 100)) - 1) * 100,
                            abs(j1 / (1 + e1 / 100) / (j2 / (1 + e2 / 100)) - 1) * 100)
        return worst

    def absolute(self, sibling=None):
        """{(N, B): {config: (ms, J)}}. Where the summary has no anchor for this file, the default configuration, which the
        tile and warp files share, carries the scale over from the sibling file."""
        out = {}
        for key in self.rows:
            sc = self.scale(key)
            if sc is None:
                sc2 = sibling.scale(key) if sibling else None
                if sc2 is None or self.default not in sibling.cfgs:
                    sys.exit(f"no absolute anchor for N={key[0]}, B={key[1]}: the summary has neither the fastest nor the chosen "
                             f"configuration of this workload among the columns of this file (for the tile and warp files, give "
                             f"both --tiles and --warps: they share the default configuration and fill in each other's anchors)")
                tp2, ep2 = sibling.pct(key, self.default)
                tp, ep = self.pct(key, self.default)
                sc = (sc2[0] * (1 + tp2 / 100) / (1 + tp / 100), sc2[1] * (1 + ep2 / 100) / (1 + ep / 100))
            out[key] = {c: (sc[0] * (1 + self.pct(key, c)[0] / 100), sc[1] * (1 + self.pct(key, c)[1] / 100)) for c in self.cfgs}
        return out


# ------------------------------------------------------------------------------------------------ figures
def style(column=False):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.4, "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "pdf.fonttype": 42, "figure.constrained_layout.use": True, 
    })


def fmt_n(n):
    return f"{n // 1024}K" if n >= 1024 and n % 1024 == 0 else str(n)


# per figure: (title, experiment, how to split a config into (first factor, second factor), label of a config)
def factors_tile(c):
    m, n, _, _, _ = parse(c)
    return m, n


def factors_warps(c):
    m, n, w, _, _ = parse(c)
    return (m, n), w


def factors_smem(c):
    m, n, _, q, s = parse(c)
    return (m, n), (1 if s else 0.5 if q else 0)  # base, Q in registers, Q in registers + shared QK


def label_tile(c):
    m, n, *_ = parse(c)
    return f"{m}×{n}"


def label_warps(c):
    m, n, w, *_ = parse(c)
    return f"{m}×{n}, {w} warps"


def label_smem(c, compact=False):
    m, n, _, q, s = parse(c)
    if compact:
        return f"{m}×{n} " + ("Q+QK" if s else "Q regs" if q else "base")
    return f"{m}×{n}" + (", Q in regs, shared QK" if s else ", Q in regs" if q else ", base")


def draw(name, sweeps, vals, factors, label, out, palette="original", seqlens=None, column=False):
    """One figure; one column per head dimension (sweeps and vals are keyed by head dimension), one scale per row."""
    dims = sorted(sweeps)
    first_sweep = sweeps[dims[0]]
    cfgs = sorted(first_sweep.cfgs, key=lambda c: (parse(c)[:2], parse(c)[2:]))
    for d in dims:
        if set(sweeps[d].cfgs) != set(cfgs):
            sys.exit(f"{name}: the configurations at d = {d} differ from those at d = {dims[0]}")
    first = sorted({factors(c)[0] for c in cfgs})
    second = sorted({factors(c)[1] for c in cfgs})
    if palette == "safe" and (len(first) > len(FAMILIES) or len(second) > len(LEVELS)):
        sys.exit(f"{name}: {len(first)} color families and {len(second)} shades needed, at most {len(FAMILIES)} and {len(LEVELS)} "
                 f"are defined")
    tiles = {}
    for c in cfgs:
        tiles.setdefault(parse(c)[:2], []).append(c)
    if palette == "original" and all(t in TILE_HUES for t in tiles):
        if max(len(v) for v in tiles.values()) == 1:
            color = {c: TILE_HUES[parse(c)[:2]] for c in cfgs}
        else:
            color = {c: tint(TILE_HUES[parse(c)[:2]], ORIGINAL_KEEP[second.index(factors(c)[1])]) for c in cfgs}
    elif palette == "tile" and all(t in TILE_HUES for t in tiles):
        # one hue per tile; a tile that appears with several warp counts or modes gets lightness steps (lightest = smallest value)
        if max(len(v) for v in tiles.values()) == 1:
            color = {c: TILE_HUES[parse(c)[:2]] for c in cfgs}
        else:
            color = {c: shade(TILE_HUES[parse(c)[:2]], TILE_LEVELS[second.index(factors(c)[1])]) for c in cfgs}
    else:
        # lightest shade = smallest value of the second factor
        color = {c: shade(FAMILIES[first.index(factors(c)[0])], LEVELS[second.index(factors(c)[1])]) for c in cfgs}
    cvd_report(name, [color[c] for c in cfgs])
    nb, nd = len(cfgs), len(dims)
    w = 0.8 / nb

    def flops(d, n, b):
        sw = sweeps[d]
        return 4 * b * sw.heads * n * n * d * (0.5 if sw.causal else 1)  # prefill

    rows = (("time (ms)", lambda d, n, b, v: v[0]), ("energy (J)", lambda d, n, b, v: v[1]),
            ("GFlops/W", lambda d, n, b, v: flops(d, n, b) / v[1] / 1e9))
    fig, axes = plt.subplots(3, nd, figsize=(3.5, 4.6) if column else (7.16, 4.8), sharey="row", squeeze=False)
    table = []
    for r, (ylabel, fn) in enumerate(rows):
        seen = []
        for ci_, d in enumerate(dims):
            sw = sweeps[d]
            ns, bs = [n for n in sw.ns if seqlens is None or n in seqlens], sw.bs
            L = len(ns)
            pos = lambda gi, ni: gi * (L + 0.7) + ni
            ax = axes[r, ci_]
            ax.grid(axis="x", visible=False)
            for gi, b in enumerate(bs):
                for ni, n in enumerate(ns):
                    for ci, c in enumerate(cfgs):
                        v = fn(d, n, b, vals[d][(n, b)][c])
                        x = pos(gi, ni) + (ci - (nb - 1) / 2) * w
                        is_default = c == sw.default
                        ax.bar(x, v, width=w * 0.92, color=color[c], edgecolor=INK if is_default else SURFACE,
                               linewidth=0.8 if is_default else 0.3, zorder=3)
                        seen.append(v)
                        if r == 0:
                            ms, j = vals[d][(n, b)][c]
                            table.append({"dim": d, "config": c, "batch": b, "seqlen": n, "ms_per_call": ms, "joules_per_call": j,
                                          "gflops_per_watt": flops(d, n, b) / j / 1e9, "default": is_default})
            for gi in range(1, len(bs)):
                ax.axvline((pos(gi - 1, L - 1) + pos(gi, 0)) / 2, color=AXIS, lw=0.9, zorder=1)
            ax.set_xticks([pos(gi, ni) for gi in range(len(bs)) for ni in range(L)], [fmt_n(n) for _ in bs for n in ns])
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.65, pos(len(bs) - 1, L - 1) + 0.65)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="y", which="minor", length=0)
            if ci_ == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False, left=False)
            if r == 0:
                ax.set_title(f"d = {d}")
            if r == len(rows) - 1:
                sec = ax.secondary_xaxis(-0.17)
                sec.set_xticks([(pos(gi, 0) + pos(gi, L - 1)) / 2 for gi in range(len(bs))], [f"B = {b}" for b in bs])
                sec.tick_params(length=0)
                sec.spines["bottom"].set_visible(False)
        axes[r, 0].set_ylim(min(seen) / 1.6, max(seen) * 1.6)
    # the default depends on the head dimension: say for which one when they differ
    defaults = {d: sweeps[d].default for d in dims}
    same = len(set(defaults.values())) == 1

    def suffix(c):
        at = [d for d in dims if defaults[d] == c]
        if not at:
            return ""
        return " (default)" if same or len(at) == nd else f" (default, d = {', '.join(str(d) for d in at)})"

    handles = [Patch(facecolor=color[c], edgecolor=INK, linewidth=0.8 if any(defaults[d] == c for d in dims) else 0.0)
               for c in cfgs]
    labels = [(label(c, compact=True) if column and label is label_smem else label(c)) + suffix(c) for c in cfgs]
    ncol = min(len(first), 3)
    if column:
        ncol = 3 if max(len(t) for t in labels) <= 22 else 2
    fig.legend(handles=handles, labels=labels, loc="upper center", ncol=ncol, columnspacing=0.9 if column else 1.4,
               handlelength=1.1 if column else 1.5, handletextpad=0.4 if column else 0.8,
               frameon=True, facecolor=SURFACE, edgecolor=AXIS, framealpha=1, fancybox=False, borderpad=0.6)
    leg = fig.legends[0]
    fh = fig.get_figheight()
    leg.set_bbox_to_anchor((0.5, 1 - 0.04 / fh), transform=fig.transFigure)
    top_in = 0.04 + leg.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + 0.06
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - top_in / fh))
    fig.supxlabel("sequence length N, grouped by batch size B", fontsize=7 if column else 8)
    fig.align_ylabels()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)
    with open(os.path.join(out, f"{name}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    print(f"  wrote {name}.png, .pdf and .csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True, help="results summary with the absolute fastest and chosen ms and J")
    ap.add_argument("--tiles"), ap.add_argument("--warps"), ap.add_argument("--smem")
    ap.add_argument("--dims", type=int, nargs="+", default=[64, 128],
                    help="head dimensions to draw, one column each on a shared scale (default: 64 128)")
    ap.add_argument("--palette", choices=("original", "tile", "safe"), default="original",
                    help="original: one hue per tile, shades are the hue mixed with white (default); tile: the same hues with "
                         "shades re-stepped so they pass the color checks; safe: magenta, green, violet families, the combination "
                         "with the largest distance under color-vision simulation")
    ap.add_argument("--seqlens", type=int, nargs="+", default=None,
                    help="sequence lengths to draw (default: all), e.g. --seqlens 512 32768")
    ap.add_argument("--column", action="store_true",
                    help="single-column figure (3.5 in wide) instead of page width (7.16 in); use with --seqlens and --dims 128")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    if not (args.tiles or args.warps or args.smem):
        ap.error("give at least one of --tiles, --warps, --smem")
    summary = {}
    for r in read(args.summary):
        if r.get("flash", "fa2") == "fa2" and r["experiment"] in ("tiles", "smem_modes"):
            summary[(r["experiment"], int(r["dim"]), int(r["seqlen"]), int(r["batch"]))] = r
    style(args.column)
    os.makedirs(args.out, exist_ok=True)
    dims = sorted(set(args.dims))
    tiles = {d: Sweep(args.tiles, "tiles", summary, d) for d in dims} if args.tiles else {}
    warps = {d: Sweep(args.warps, "tiles", summary, d) for d in dims} if args.warps else {}
    smem = {d: Sweep(args.smem, "smem_modes", summary, d) for d in dims} if args.smem else {}
    for nm, group in (("tiles", tiles), ("warps", warps), ("smem", smem)):
        for d, sw in group.items():
            print(f"{nm}, d = {d}: {len(sw.cfgs)} configurations, anchors in {len(sw.anchors)} of {len(sw.rows)} workloads, "
                  f"anchors disagree by at most {sw.check():.3f}%")
    if tiles and warps:  # the two files measure the same configurations: they must agree where both have an anchor
        worst = 0.0
        for d in dims:
            for key in tiles[d].rows:
                a, b = tiles[d].scale(key), warps[d].scale(key)
                if a and b:
                    for c in set(tiles[d].cfgs) & set(warps[d].cfgs):
                        for i in (0, 1):
                            va = a[i] * (1 + tiles[d].pct(key, c)[i] / 100)
                            vb = b[i] * (1 + warps[d].pct(key, c)[i] / 100)
                            worst = max(worst, abs(va / vb - 1) * 100)
        print(f"tiles and warps: shared configurations agree by at most {worst:.3f}%")
    if tiles:
        draw("kc_tile_size", tiles, {d: tiles[d].absolute(warps.get(d)) for d in dims}, factors_tile, label_tile, args.out,
             args.palette, args.seqlens, args.column)
    if warps:
        draw("kc_warps", warps, {d: warps[d].absolute(tiles.get(d)) for d in dims}, factors_warps, label_warps, args.out,
             args.palette, args.seqlens, args.column)
    if smem:
        draw("kc_smem_mode", smem, {d: smem[d].absolute() for d in dims}, factors_smem, label_smem, args.out, args.palette, args.seqlens, args.column)


if __name__ == "__main__":
    main()
