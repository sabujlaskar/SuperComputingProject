"""Smoke tests for the experiment scripts. Run on an interactive GPU node, in the matching venv.

    python smoke_test.py --flash fa1             exp01-04, 08-10 and resources, FA-1
    python smoke_test.py --flash fa2             exp01-04, 07-10 and resources, FA-2
    python smoke_test.py --flash fa2             in venv_fa2_tiles it also tests exp05, exp06 and tiling
    python smoke_test.py --flash fa2 --only tiling exp05 exp06 resources
    python smoke_test.py --flash fa2 --dry-run   list what would run (no GPU needed)

What it does
- Runs every experiment script through its own command line, but only a sample of its
  configurations: one for each different kernel configuration (head dimension, causal, K/V heads,
  tile, Q in registers / shared Q/K memory, number of splits, precision, phase, model), with one
  repeat and a short window. Shapes are capped to sequence length 1024 and batch 2 so it is fast;
  --full-shapes keeps the real shapes and also runs the last (largest) configuration.
- Checks each results file: every run finished (`ok`, or FA-1 without grouped-query attention
  recorded as unsupported), `standard` and FlashAttention were both measured, the numbers are
  sane, and the tile columns match what was asked.
- tiling (patched build only): for every tile in experiments 5 and 6 and each head dimension it
  uses, checks that the choice is compiled in, that the output matches a float32 reference, and
  that the GPU kernel that ran has the requested tile sizes (the same test as verify.py).
- resources: runs resources.py on one small shape and checks that Nsight Compute (ncu) works.

Results go to smoke_results/<date>_<time>/, never to results/. Exit status is 1 if anything failed.
Expect about 5 minutes for FA-1 and 20 for FA-2 at the default settings.
"""
import argparse
import collections
import csv
import datetime
import importlib
import os
import re
import runpy
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Stop at once, before the slow torch import, if files from the zip are missing from this folder
_MISSING = [f for f in ("exp_common.py", "exp01_seqlen_batch.py", "exp02_heads.py", "exp03_dim.py",
                        "exp04_models.py", "exp05_tiles.py", "exp06_smem_modes.py",
                        "exp07_split_kv.py", "exp08_precision.py", "exp09_causal_mask.py",
                        "exp10_phases.py") if not os.path.exists(os.path.join(HERE, f))]
if _MISSING:
    raise SystemExit(f"Missing from {HERE}: {', '.join(_MISSING)}\n"
                     "Copy all the files from flash_experiments.zip into this folder.")

import torch

import measure

REAL_RUN_PAIR = measure.run_pair

SMOKE_SEQLEN = 1024
SMOKE_BATCH = 2

# experiment script -> FlashAttention versions it supports
EXPERIMENTS = {
    "exp01_seqlen_batch": ("fa1", "fa2"),
    "exp02_heads": ("fa1", "fa2"),
    "exp03_dim": ("fa1", "fa2"),
    "exp04_models": ("fa1", "fa2"),
    "exp05_tiles": ("fa2",),
    "exp06_smem_modes": ("fa2",),
    "exp07_split_kv": ("fa2",),
    "exp08_precision": ("fa1", "fa2"),
    "exp09_causal_mask": ("fa1", "fa2"),
    "exp10_phases": ("fa1", "fa2"),
}
TILE_EXPERIMENTS = ("exp05_tiles", "exp06_smem_modes")
FA2_ONLY = tuple(name for name, flashes in EXPERIMENTS.items() if flashes == ("fa2",))

# what run_pair assumes when a call leaves an argument out
DEFAULTS = dict(kv_heads=None, tile="default", q_in_regs=False, share_qk=False,
                num_splits="default", precision="fp16", phase="prefill")


# ---- choosing configurations ---------------------------------------------------------------

def normalise(call):
    call = dict(DEFAULTS, **call)
    call["kv_heads"] = call["kv_heads"] or call["heads"]
    return call


def collect(stem):
    """The run_pair calls an experiment makes, in order, without running anything."""
    calls = []
    measure.run_pair = lambda session, experiment, **kw: calls.append(
        normalise(dict(kw, experiment=experiment)))
    try:
        sys.modules.pop(stem, None)
        importlib.import_module(stem).run(None)
    finally:
        measure.run_pair = REAL_RUN_PAIR
        sys.modules.pop(stem, None)
    return calls


def kernel_key(call):
    """Calls with the same key run the same kernel configuration, just on other sizes."""
    return tuple(sorted((k, v) for k, v in call.items() if k not in ("batch", "seqlen")))


def select(calls, full_shapes=False, max_calls=0):
    """Indices of the calls to run: the first of each kernel configuration."""
    chosen, seen = [], set()
    for i, call in enumerate(calls):
        if kernel_key(call) not in seen:
            seen.add(kernel_key(call))
            chosen.append(i)
    if full_shapes and calls and len(calls) - 1 not in chosen:
        chosen.append(len(calls) - 1)  # the largest shape of the experiment
    if 0 < max_calls < len(chosen):  # spread evenly over the experiment
        step = (len(chosen) - 1) / max(max_calls - 1, 1)
        chosen = sorted({chosen[round(i * step)] for i in range(max_calls)})
    return chosen


def describe(call):
    parts = [f"{call['experiment']}", f"dim={call['dim']}", f"heads={call['heads']}"]
    if call["kv_heads"] != call["heads"]:
        parts.append(f"kv_heads={call['kv_heads']}")
    parts += [f"causal={call['causal']}", f"B={call['batch']}", f"N={call['seqlen']}"]
    if call["tile"] != "default":
        parts.append(f"tile={call['tile']} q_in_regs={call['q_in_regs']} share_qk={call['share_qk']}")
    for key in ("num_splits", "precision", "phase"):
        if call[key] != DEFAULTS[key]:
            parts.append(f"{key}={call[key]}")
    return " ".join(parts)


class Selector:
    """Stands in for run_pair inside an experiment script: runs only the chosen calls."""

    def __init__(self, chosen, full_shapes):
        self.chosen, self.full_shapes = set(chosen), full_shapes
        self.index = -1
        self.ran = []

    def __call__(self, session, experiment, **kw):
        self.index += 1
        if self.index not in self.chosen:
            return
        if not self.full_shapes:
            kw = dict(kw, seqlen=min(kw["seqlen"], SMOKE_SEQLEN), batch=min(kw["batch"], SMOKE_BATCH))
        self.ran.append(normalise(dict(kw, experiment=experiment)))
        REAL_RUN_PAIR(session, experiment, **kw)


# ---- checking results ----------------------------------------------------------------------

def validate(path, flash, ran, full_shapes):
    """Return (problems, notes) for a results file written by the calls in `ran`."""
    problems, notes = [], []
    if not os.path.exists(path):
        return [f"no results file {path}"], notes
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    pairs = collections.defaultdict(list)
    for row in rows:
        pairs[measure.pair_key(row)].append(row)
    if len(pairs) != len(ran):
        problems.append(f"{len(ran)} configurations were run but {len(pairs)} pairs were saved")
    for key, group in pairs.items():
        backends = {r["backend"] for r in group}
        if backends != {"standard", flash}:
            problems.append(f"pair {key[:6]} has backends {sorted(backends)}")

    for row in rows:
        where = (f"{row['backend']} [{row['experiment']}] dim={row['dim']} heads={row['heads']} "
                 f"kv={row['kv_heads']} B={row['batch']} N={row['seqlen']}")
        status = row["status"]
        if status == "ok":
            try:
                ok = (float(row["ms_per_call"]) > 0 and float(row["joules_per_call"]) > 0
                      and 0 < float(row["avg_power_w"]) < 1000 and int(row["calls"]) > 0)
            except ValueError:
                ok = False
            if not ok:
                problems.append(f"{where}: missing or implausible numbers")
        elif status.startswith("unsupported") and row["backend"] == "fa1" \
                and row["kv_heads"] != row["heads"]:
            notes.append(f"{where}: unsupported, as expected (FA-1 has no grouped-query attention)")
        elif status == "OOM" and full_shapes:
            notes.append(f"{where}: out of memory")
        else:
            problems.append(f"{where}: status {status}")

    want = {(*c["tile"].split(","), str(c["q_in_regs"]), str(c["share_qk"]))
            for c in ran if c["tile"] != "default"}
    have = {(r["tile_m"], r["tile_n"], r["warps"], r["q_in_regs"], r["share_qk"])
            for r in rows if r["tile_m"] != "default"}
    if want != have:
        problems.append(f"tile columns differ from the requested tiles: "
                        f"missing {sorted(want - have)[:3]}, unexpected {sorted(have - want)[:3]}")

    stem = os.path.splitext(path)[0]
    for extra in ("_summary.csv",):
        if not os.path.exists(stem + extra):
            problems.append(f"{os.path.basename(stem + extra)} was not written")
    if os.path.exists(stem + "_errors.csv"):
        problems.append(f"{os.path.basename(stem)}_errors.csv exists: see it for the errors")
    return problems, notes


def run_experiment(stem, flash, calls, chosen, args, outdir):
    """Run one experiment script on its chosen calls; return (problems, notes, detail)."""
    path = os.path.join(HERE, stem + ".py")
    out = os.path.join(outdir, f"{flash}_{stem}.csv")
    selector = Selector(chosen, args.full_shapes)
    argv = [path, "--repeats", "1", "--warmup", str(args.warmup), "--seconds", str(args.seconds),
            "--out", out]
    if stem not in FA2_ONLY:  # the FA-2-only scripts must also work without --flash
        argv += ["--flash", flash]
    problems, old_argv = [], sys.argv
    measure.run_pair, sys.argv = selector, argv
    try:
        runpy.run_path(path, run_name="__main__")  # the same entry point as `python exp...py`
    except SystemExit as e:
        if e.code not in (None, 0):
            problems.append(f"the script exited with: {e.code}")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        import traceback
        traceback.print_exc()
    finally:
        measure.run_pair, sys.argv = REAL_RUN_PAIR, old_argv
        os.environ.pop("FA_TILE", None)
    if selector.index + 1 != len(calls):
        problems.append(f"the script made {selector.index + 1} calls, expected {len(calls)}")
    more, notes = validate(out, flash, selector.ran, args.full_shapes)
    return problems + more, notes, f"{len(selector.ran)} of {len(calls)} configurations"


# ---- tiling and resources ------------------------------------------------------------------

def compiled_tiles():
    try:
        import flash_attn
    except ImportError:
        return []
    return list(getattr(flash_attn, "TILE_CHOICES", []))


def kernel_names(kernel):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        kernel()
        torch.cuda.synchronize()
    return [e.key for e in prof.key_averages() if "fmha" in e.key or "flash_" in e.key]


def tile_pattern(dim, tile, q_in_regs, share_qk):
    """Regex for the template values of the kernel name (the same as in verify.py)."""
    wanted = r"Flash_fwd_kernel_traits<" + "".join(
        rf"\D*{number}," for number in [dim, *tile.split(",")])
    for flag in (q_in_regs, share_qk):  # printed as true/false or (bool)1/(bool)0
        wanted += rf"\s*(?:{str(flag).lower()}|\(bool\){int(flag)}),"
    return wanted


def test_tiling(calls):
    """Every tile configuration of experiments 5 and 6, for each head dimension it is used with."""
    import verify
    compiled = set(compiled_tiles())
    configs = sorted({(c["dim"], c["tile"], c["q_in_regs"], c["share_qk"])
                      for c in calls if c["tile"] != "default"})
    problems = []
    for dim, tile, q_in_regs, share_qk in configs:
        choice = f"{tile},{int(q_in_regs)},{int(share_qk)}"
        label = f"dim {dim} tile {choice}"
        if choice not in compiled:
            problems.append(f"{label}: not compiled into this build")
            continue
        try:
            measure.set_tile("fa2", tile, q_in_regs, share_qk)
            shape = dict(batch=2, seqlen=1024, heads=8, kv_heads=8, dim=dim, causal=True,
                         precision="fp16", phase="prefill")
            kernel, error = verify.check("fa2", shape)
            names = kernel_names(kernel)
        except Exception as e:
            problems.append(f"{label}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
            continue
        if not error < 1e-2:
            problems.append(f"{label}: relative error {error:.2e} against the float32 reference")
        if not any(re.search(tile_pattern(dim, tile, q_in_regs, share_qk), n) for n in names):
            problems.append(f"{label}: the kernel that ran does not have these sizes: {names}")
        print(f"  {label}: error {error:.1e}, {len(names)} kernel(s)", flush=True)
    measure.set_tile("fa2", "default")
    return problems, [], f"{len(configs)} tile configurations"


def test_resources(flash, outdir, tiles_build):
    """resources.py on one small shape: profiler columns and Nsight Compute columns."""
    import resources
    path = os.path.join(outdir, f"{flash}_resources.csv")
    session = resources.new_session(path)
    shape = dict(batch=1, seqlen=512, heads=8, dim=64, causal=True)
    for backend in ("standard", flash):
        resources.run_config(session, backend, **shape)
    if tiles_build and flash == "fa2":
        resources.run_config(session, "fa2", **shape, tile="128,64,4")
        os.environ.pop("FA_TILE", None)
    problems = []
    if session["failed"]:
        problems.append(f"{session['failed']} configurations failed, see the messages above")
    if not os.path.exists(path):
        return problems + ["no results file"], [], ""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        problems.append("no rows written")
    for status in sorted({r["status"] for r in rows} - {"ok"}):
        problems.append(f"{sum(r['status'] == status for r in rows)} rows have status {status}; "
                        f"for no_ncu see the .log files in {os.path.splitext(path)[0]}_ncu "
                        f"({session['ncu_problem'] or 'no reason recorded'})")
    flash_rows = [r for r in rows if r["backend"] == flash
                  and ("flash_" in r["kernel_name"] or "fmha" in r["kernel_name"])]
    if rows and not flash_rows:
        problems.append("no FlashAttention kernel in the profiler trace")
    try:
        if flash_rows and not any(float(r["tensor_util_active_pct"]) > 0 for r in flash_rows):
            problems.append("Tensor Core utilization of the FlashAttention kernel is 0")
    except ValueError:
        pass  # empty column: already reported as no_ncu
    return problems, [], f"{len(rows)} kernel rows"


# ---- main ----------------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--flash", required=True, choices=["fa1", "fa2"])
    p.add_argument("--only", nargs="+", metavar="TEST",
                   help="run only tests whose name contains one of these: exp01, exp05_tiles, "
                        "tiling, resources, ...")
    p.add_argument("--dry-run", action="store_true",
                   help="list the configurations that would run, without a GPU")
    p.add_argument("--full-shapes", action="store_true",
                   help="keep the real sizes (no cap) and also run each experiment's last "
                        "configuration; slower, and out-of-memory is then only a note")
    p.add_argument("--max-calls", type=int, default=0,
                   help="at most this many configurations per experiment (0: all chosen)")
    p.add_argument("--warmup", type=float, default=1.0, help="seconds before each window")
    p.add_argument("--seconds", type=float, default=2.0, help="minimum measured window")
    p.add_argument("--outdir", default="smoke_results", help="folder for the results")
    return p.parse_args()


def main():
    args = parse_args()
    flash = args.flash
    measure.flash_attn_version(flash)  # stop now if the wrong environment is active
    tiles_build = bool(compiled_tiles()) and flash == "fa2"

    def wanted(name):
        return not args.only or any(s in name for s in args.only)

    stems = [s for s, flashes in EXPERIMENTS.items() if flash in flashes]
    plan = {s: collect(s) for s in stems if wanted(s)}
    if wanted("tiling") and flash == "fa2":
        tile_calls = [c for s in TILE_EXPERIMENTS for c in (plan.get(s) or collect(s))]

    if args.dry_run:
        for stem, calls in plan.items():
            chosen = select(calls, args.full_shapes, args.max_calls)
            print(f"{stem}: {len(chosen)} of {len(calls)} configurations")
            for i in chosen:
                print("   ", describe(calls[i]))
        return

    if not torch.cuda.is_available():
        raise SystemExit("No GPU: run this on a GPU node, e.g. srun --partition=gpu "
                         "--gres=gpu:a100:1 --pty bash -i")
    os.makedirs(args.outdir, exist_ok=True)
    outdir = tempfile.mkdtemp(prefix=datetime.datetime.now().strftime("%Y%m%d_%H%M%S_"),
                              dir=args.outdir)  # a fresh folder, so nothing counts as finished
    print(f"GPU: {torch.cuda.get_device_name()}   results in {outdir}", flush=True)

    outcomes = []  # (name, "PASS"/"FAIL"/"SKIP", detail, problems, notes)

    def record(name, test):
        print(f"\n=== {name}", flush=True)
        try:
            problems, notes, detail = test()
            status = "FAIL" if problems else "PASS"
        except Exception as e:
            import traceback
            traceback.print_exc()
            problems, notes, detail, status = [f"{type(e).__name__}: {e}"], [], "", "FAIL"
        torch.cuda.empty_cache()
        outcomes.append((name, status, detail, problems, notes))

    def skip(name, why):
        outcomes.append((name, "SKIP", why, [], []))

    if wanted("tiling"):
        if flash != "fa2" or not tiles_build:
            skip("tiling", "needs the patched FA-2 build (venv_fa2_tiles)")
        else:
            record("tiling", lambda: test_tiling(tile_calls))
    for stem, calls in plan.items():
        if stem in TILE_EXPERIMENTS and not tiles_build:
            skip(stem, "needs the patched FA-2 build (venv_fa2_tiles)")
            continue
        chosen = select(calls, args.full_shapes, args.max_calls)
        record(stem, lambda: run_experiment(stem, flash, calls, chosen, args, outdir))
    if wanted("resources"):
        record("resources", lambda: test_resources(flash, outdir, tiles_build))

    print("\n" + "=" * 78)
    if not outcomes:
        raise SystemExit("--only matched no test")
    for name, status, detail, problems, notes in outcomes:
        print(f"{status}  {name}  {detail}")
        for line in problems[:8]:
            print(f"        problem: {line}")
        if len(problems) > 8:
            print(f"        ... and {len(problems) - 8} more")
        for line in notes[:3]:
            print(f"        note: {line}")
        if len(notes) > 3:
            print(f"        ... and {len(notes) - 3} more notes")
    failed = [o[0] for o in outcomes if o[1] == "FAIL"]
    print("\n" + (f"FAILED: {', '.join(failed)}" if failed else "All tests passed.")
          + f"   (details in {outdir})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()