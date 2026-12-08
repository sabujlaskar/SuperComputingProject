"""Shared memory, registers, occupancy and Tensor Core utilization of the default kernels.

    python resources.py --flash fa1      runs `standard` and `fa1`
    python resources.py --flash fa2      runs `standard` and `fa2`
    python resources.py --flash fa2 --tiles
                                         every tile and shared-memory mode (venv_fa2_tiles)

One row per GPU kernel that one attention call launches. Results go to
results/<flash>_resources.csv (with --tiles: results/fa2_tiles_resources.csv) unless --out is
given. Finished configurations are skipped.

- Resources (grid, block, registers, shared memory) come from a PyTorch profiler trace.
- Blocks per SM and occupancy are calculated here from those and the GPU's limits.
- Tensor Core utilization and achieved occupancy come from Nsight Compute (`ncu`). If `ncu`
  cannot be used, those columns stay empty, the status is "no_ncu" and a later run retries.
"""
import argparse
import csv
import datetime
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import torch
from torch.profiler import ProfilerActivity, profile

import measure

MAX_BLOCKS_PER_SM = 32     # A100 limit
REGISTER_GRANULARITY = 8   # registers per thread are allocated in groups of 8

# ncu metric -> column
NCU_METRICS = {
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active": "tensor_util_active_pct",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed": "tensor_util_elapsed_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "sm__maximum_warps_per_active_cycle_pct": "ncu_theoretical_occupancy_pct",
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed": "sm_active_pct",
}

KEYS = ["backend", "tile_m", "tile_n", "warps", "q_in_regs", "share_qk", "num_splits",
        "precision", "phase",
        "batch", "seqlen", "heads", "kv_heads", "dim", "causal"]
FIELDS = ["timestamp", "gpu"] + KEYS + [
    "status", "kernels", "launch", "kernel_name",
    "grid_blocks", "threads_per_block", "warps_per_block", "regs_per_thread",
    "smem_per_thread_b", "smem_per_warp_b", "smem_per_block_b", "smem_per_sm_b", "smem_per_gpu_b",
    "max_blocks_per_sm", "limited_by", "blocks_per_sm", "blocks_on_gpu",
    "max_occupancy_pct", "kineto_occupancy_pct",
] + list(NCU_METRICS.values())


def read_launches(kernel):
    """Profile one call; return (kernel launches in order, GPU properties)."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        kernel()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as f:
            trace = json.load(f)
    launches = [e for e in trace["traceEvents"] if "registers per thread" in e.get("args", {})]
    if not launches:
        raise RuntimeError("the profiler trace has no GPU kernels")
    launches.sort(key=lambda e: e["ts"])
    device = trace["deviceProperties"][launches[0]["args"]["device"]]
    return launches, device


def resources(event, device):
    """Shared memory, registers and occupancy of one kernel launch."""
    args = event["args"]
    grid = math.prod(args["grid"])
    threads = math.prod(args["block"])
    warps = math.ceil(threads / device["warpSize"])
    regs = args["registers per thread"]
    smem = args["shared memory"]  # bytes per thread block

    # How many of these blocks fit on one SM: the tightest of four limits
    regs_per_block = threads * REGISTER_GRANULARITY * math.ceil(max(regs, 1) / REGISTER_GRANULARITY)
    limits = {
        "registers": device["regsPerMultiprocessor"] // regs_per_block,
        "warps": device["maxThreadsPerMultiprocessor"] // device["warpSize"] // warps,
        "blocks": MAX_BLOCKS_PER_SM,
    }
    if smem:
        limits["shared_memory"] = device["sharedMemPerMultiprocessor"] // smem
    max_blocks = min(limits.values())

    sms = device["numSms"]
    blocks_per_sm = min(max_blocks, math.ceil(grid / sms))  # what this grid really puts on an SM
    blocks_on_gpu = min(grid, max_blocks * sms)             # resident at the same time
    max_warps = device["maxThreadsPerMultiprocessor"] // device["warpSize"]
    return {
        "kernel_name": event["name"],
        "grid_blocks": grid,
        "threads_per_block": threads,
        "warps_per_block": warps,
        "regs_per_thread": regs,
        "smem_per_thread_b": smem / threads,
        "smem_per_warp_b": smem / warps,
        "smem_per_block_b": smem,
        "smem_per_sm_b": smem * blocks_per_sm,
        "smem_per_gpu_b": smem * blocks_on_gpu,
        "max_blocks_per_sm": max_blocks,
        "limited_by": "|".join(name for name, n in limits.items() if n == max_blocks),
        "blocks_per_sm": blocks_per_sm,
        "blocks_on_gpu": blocks_on_gpu,
        "max_occupancy_pct": 100 * max_blocks * warps / max_warps,
        "kineto_occupancy_pct": args.get("est. achieved occupancy %", ""),
    }


def run_ncu(backend, shape, report):
    """Run one call under ncu; return the metrics of each kernel launch, in order."""
    # Only the launches inside the "measured" range are profiled
    code = ("import torch, measure\n"
            f"kernel = measure.make_kernel({backend!r}, **{shape!r})\n"
            "kernel(); torch.cuda.synchronize()\n"
            "torch.cuda.nvtx.range_push('measured')\n"
            "kernel(); torch.cuda.synchronize()\n"
            "torch.cuda.nvtx.range_pop()\n")
    folder = os.path.dirname(os.path.abspath(__file__))
    report = os.path.abspath(report)
    if os.path.exists(report + ".ncu-rep"):
        os.remove(report + ".ncu-rep")

    run = subprocess.run(
        ["ncu", "--nvtx", "--nvtx-include", "measured/", "--metrics", ",".join(NCU_METRICS),
         "-o", report, sys.executable, "-c", code],
        cwd=folder, capture_output=True, text=True)
    output = run.stdout + run.stderr
    if run.returncode != 0 or "ERR_NVGPUCTRPERM" in output or not os.path.exists(report + ".ncu-rep"):
        with open(report + ".log", "w") as f:
            f.write(output)
        if "ERR_NVGPUCTRPERM" in output:
            raise PermissionError("no permission to read GPU counters (ERR_NVGPUCTRPERM)")
        raise RuntimeError(f"ncu failed, see {report}.log")

    table = subprocess.run(["ncu", "--import", report + ".ncu-rep", "--page", "raw", "--csv"],
                           capture_output=True, text=True, check=True).stdout
    with open(report + ".csv", "w") as f:
        f.write(table)
    lines = table.splitlines()
    start = next((i for i, line in enumerate(lines) if "Kernel Name" in line), len(lines))
    # The row of units under the header has no kernel name
    rows = [r for r in csv.DictReader(lines[start:]) if r.get("Kernel Name")]
    missing = [m for m in NCU_METRICS if not rows or m not in rows[0]]
    if missing:
        raise RuntimeError(f"metrics missing from {report}.csv: {', '.join(missing)}")
    return [{column: r[metric].replace(",", "") for metric, column in NCU_METRICS.items()}
            for r in rows]


def load_finished(path):
    """Return the keys of finished configurations, and drop the other rows from the file."""
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            lines = f.read().splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            lines.pop()  # a line cut off while it was being written
        reader = csv.DictReader(lines)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f"{path} has different columns; move it or use another --out")
        rows = list(reader)

    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in KEYS), []).append(row)
    done = {key for key, group in groups.items()
            if all(r["status"] in ("ok", "OOM") for r in group)
            and len(group) == int(group[0]["kernels"])}

    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(r for r in rows if tuple(r[k] for k in KEYS) in done)
    os.replace(path + ".tmp", path)
    return done


def new_session(results):
    """Output files, finished configurations and whether ncu can be tried."""
    ncu_dir = os.path.splitext(results)[0] + "_ncu"
    os.makedirs(ncu_dir, exist_ok=True)  # also creates the results folder
    return {
        "results": results, "ncu_dir": ncu_dir, "done": load_finished(results), "failed": 0,
        "ncu_problem": "" if shutil.which("ncu") else "ncu is not on the PATH",
    }


def run_config(session, backend, batch, seqlen, heads, dim, causal, tile="default",
               q_in_regs=False, share_qk=False, num_splits="default", precision="fp16",
               phase="prefill"):
    """Collect one backend and shape, and append its rows to the results file."""
    shape = {"batch": batch, "seqlen": seqlen, "heads": heads, "dim": dim, "causal": causal}
    columns = dict(measure.tile_columns(tile, q_in_regs, share_qk, num_splits), precision=precision,
                   phase=phase)
    key = dict(shape, backend=backend, kv_heads=heads, **columns)
    config = "default" if tile == "default" else f"{tile} q_in_regs={q_in_regs} share_qk={share_qk}"
    if num_splits != "default":
        config = f"num_splits={num_splits}"
    config = f"{config} {precision} {phase}"
    if tuple(str(key[k]) for k in KEYS) in session["done"]:
        print(f"skip (finished): {backend} {config} {shape}", flush=True)
        return
    base = dict(key, timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
                gpu=torch.cuda.get_device_name(), status="ok")

    measure.set_tile(backend, tile, q_in_regs, share_qk)  # the ncu process inherits this
    kernel = None
    try:
        kernel = measure.make_kernel(backend, **shape, num_splits=num_splits, precision=precision,
                                     phase=phase)
        kernel()  # one-time setup happens here, not inside the profile
        launches, device = read_launches(kernel)
        rows = [dict(base, kernels=len(launches), launch=i, **resources(event, device))
                for i, event in enumerate(launches)]
    except Exception as e:
        if measure.is_oom(e):
            rows = [dict(base, status="OOM", kernels=1, launch=0)]
        else:
            session["failed"] += 1
            print(f"ERROR: {backend} {config} {shape}: {e}", flush=True)
            return
    finally:
        del kernel
        gc.collect()
        torch.cuda.empty_cache()  # ncu runs in another process and needs the memory

    if rows[0]["status"] == "ok":
        suffix = "" if tile == "default" else f"_t{tile.replace(',', 'x')}_q{int(q_in_regs)}s{int(share_qk)}"
        if num_splits != "default":
            suffix = f"_splits{num_splits}"
        if precision != "fp16":
            suffix += f"_{precision}"
        if phase != "prefill":
            suffix += f"_{phase}"
        name = f"{backend}{suffix}_b{batch}_n{seqlen}_h{heads}_d{dim}_causal{int(causal)}"
        try:
            if session["ncu_problem"]:
                raise RuntimeError(session["ncu_problem"])
            metrics = run_ncu(backend, dict(shape, num_splits=num_splits, precision=precision,
                                            phase=phase),
                              os.path.join(session["ncu_dir"], name))
            if len(metrics) != len(rows):
                raise RuntimeError(f"ncu saw {len(metrics)} kernels, the profiler {len(rows)}")
            for row, values in zip(rows, metrics):
                row.update(values)
        except Exception as e:
            if isinstance(e, PermissionError):
                session["ncu_problem"] = str(e)  # will not change, so do not try again
            for row in rows:
                row["status"] = "no_ncu"
            print(f"no ncu metrics for {backend} {config} {shape}: {e}", flush=True)

    with open(session["results"], "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerows(rows)
    session["done"].add(tuple(str(key[k]) for k in KEYS))  # some shapes are listed twice
    print(f"{backend} {config} {shape}: {rows[0]['status']}, {len(rows)} kernel(s)", flush=True)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--flash", required=True, choices=["fa1", "fa2"],
                   help="FlashAttention version to compare with `standard`")
    p.add_argument("--tiles", action="store_true",
                   help="every tile and shared-memory mode (patched FA-2 build)")
    p.add_argument("--out", help="results CSV file, default: see the top of this file")
    args = p.parse_args()
    measure.flash_attn_version(args.flash)  # stop now if the wrong environment is active

    # (backend, tile, q_in_regs, share_qk)
    variants = [("standard", "default", False, False), (args.flash, "default", False, False)]
    name = args.flash + "_resources.csv"
    if args.tiles:  # `standard` is already covered without --tiles
        # "M,N,warps"; keep the same lists as in measure.py (Experiments 5 and 6)
        tiles = ("64,64,4", "64,128,4", "64,256,4", "128,64,4", "128,128,4", "256,64,4",
                 "128,64,2", "128,128,2", "128,64,8", "128,128,8")
        smem_tiles = ("64,64,4", "128,64,4", "128,128,4")
        modes = ((True, False), (True, True))  # Q in smem is already covered by `tiles`
        variants = [("fa2", tile, False, False) for tile in tiles]
        variants += [("fa2", tile, *mode) for tile in smem_tiles for mode in modes]
        name = "fa2_tiles_resources.csv"
    session = new_session(args.out or os.path.join("results", name))

    # Shapes: sequence length x batch size x head dimension, causal off and on
    seqlens = (512, 32768) if args.tiles else (512, 4096, 32768)
    batches = (1, 8)
    dims = (64, 128)
    causal_modes = (True,) if args.tiles else (False, True)  # tiles: causal, as in LLMs
    heads = 8
    for dim in dims:
        for causal in causal_modes:
            for seqlen in seqlens:
                for batch in batches:
                    for backend, tile, q_in_regs, share_qk in variants:
                        run_config(session, backend, batch=batch, seqlen=seqlen, heads=heads,
                                   dim=dim, causal=causal, tile=tile, q_in_regs=q_in_regs,
                                   share_qk=share_qk)

    # Split-KV settings (FA-2 only), the same shapes as Experiment 7 (its four lengths)
    if args.flash == "fa2" and not args.tiles:
        splits = ("default", 1, 2, 4, 8, 16, 32)
        for dim in (64, 128):
            for seqlen in (512, 2048, 8192, 32768):
                for heads in (1, 8):
                    for phase in ("prefill", "decode"):
                        for num_splits in splits:
                            run_config(session, "fa2", batch=1, seqlen=seqlen, heads=heads, dim=dim,
                                       causal=phase == "prefill", num_splits=num_splits, phase=phase)

    # bf16, on the shapes of Experiment 8 in measure.py (their fp16 results are collected above)
    if not args.tiles:
        for dim in (64, 128):
            for seqlen in (512, 32768):
                for batch in (1, 8):
                    for backend in ("standard", args.flash):
                        run_config(session, backend, batch=batch, seqlen=seqlen, heads=8, dim=dim,
                                   causal=True, precision="bf16")

    # Decode and training, on the shapes of Experiment 10 in measure.py (their prefill results are
    # collected above)
    if not args.tiles:
        for dim in (64, 128):
            for seqlen in (512, 32768):
                for batch in (1, 8):
                    for backend in ("standard", args.flash):
                        for phase in ("decode", "training"):
                            run_config(session, backend, batch=batch, seqlen=seqlen, heads=8,
                                       dim=dim, causal=phase == "training", phase=phase)

    if session["failed"]:
        raise SystemExit(f"{session['failed']} configurations failed; see above and run again")


if __name__ == "__main__":
    main()
