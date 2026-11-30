"""Time, energy and power of one attention layer (forward pass).

    python measure.py --flash fa1      runs `standard` and `fa1`
    python measure.py --flash fa2      runs `standard` and `fa2`
    python measure.py --flash fa2 --tiles
                                       tiles, warps and shared-memory modes (venv_fa2_tiles)
    python measure.py --help           all options

The matching environment (venv_fa1 or venv_fa2) must be active. The experiments are the
loops in main(). Results go to results/<flash>.csv (with --tiles: results/fa2_tiles.csv)
unless --out is given.

`standard` and FlashAttention are measured as a pair in the same job (so on the same GPU),
and their rows are appended to the results file only when both are done. Running again skips
finished pairs and redoes the others.
"""
import argparse
import csv
import datetime
import gc
import math
import os
import time

import torch

from nvml_utils import StateSampler, energy_mj, gpu_handle, throttle_names
from summarize import write_summary

DEVICE = "cuda"

FIELDS = [
    "run_id", "timestamp", "gpu", "backend", "tile_m", "tile_n", "warps",
    "q_in_regs", "share_qk", "num_splits",
    "precision", "experiment", "batch", "seqlen", "heads", "kv_heads", "dim", "causal", "repeats", "warmup_s",
    "min_window_s", "repeat", "status", "calls", "window_s",
    "ms_per_call", "total_energy_j", "joules_per_call", "avg_power_w", "sampled_power_w",
    "idle_power_w", "sm_clock_mhz",
    "mem_clock_mhz", "start_temp_c", "max_temp_c", "throttle_reasons",
    "power_cap_fraction",
]
# One finished pair is identified by these columns
PAIR_KEY = ["experiment", "batch", "seqlen", "heads", "kv_heads", "dim", "causal",
            "repeats", "warmup_s", "min_window_s", "tile_m", "tile_n", "warps",
            "q_in_regs", "share_qk", "num_splits", "precision"]
TRACE_FIELDS = ["t_s", "power_w", "sm_clock_mhz", "mem_clock_mhz", "temp_c", "throttle"]


def flash_attn_version(backend):
    if backend == "standard":
        return ""
    import flash_attn
    version = flash_attn.__version__
    if version.split(".")[0] != backend[-1]:
        raise SystemExit(f"{backend} requested but flash_attn {version} is installed")
    return version


def tile_columns(tile, q_in_regs=False, share_qk=False, num_splits="default"):
    """CSV columns of a kernel configuration; "default" means FlashAttention chose it."""
    names = ("tile_m", "tile_n", "warps", "q_in_regs", "share_qk")
    values = ("default",) * 5 if tile == "default" else (*tile.split(","), q_in_regs, share_qk)
    # a chosen tile always runs with split-KV off, which is 1 split
    return dict(zip(names, values), num_splits=num_splits if tile == "default" else 1)


def set_tile(flash, tile, q_in_regs=False, share_qk=False):
    """Select the kernel for the next FlashAttention calls. tile is "M,N,warps" or "default"."""
    if share_qk and not q_in_regs:
        raise SystemExit("share_qk needs q_in_regs: FlashAttention keeps Q in registers when sharing")
    if tile == "default":
        if q_in_regs:
            raise SystemExit("q_in_regs and share_qk need an explicit tile, not the default")
        os.environ.pop("FA_TILE", None)  # unchanged FlashAttention
        return
    # Any other choice needs the patched build; the normal package would silently ignore it
    if flash == "fa2":
        import flash_attn
    choice = f"{tile},{int(q_in_regs)},{int(share_qk)}"
    if flash != "fa2" or choice not in getattr(flash_attn, "TILE_CHOICES", []):
        raise SystemExit(f"{choice} (M,N,warps,q_in_regs,share_qk) needs the patched FA-2 build "
                         "(venv_fa2_tiles) with it compiled; see patch_flash_attn.py")
    os.environ["FA_TILE"] = choice


def make_kernel(backend, batch, seqlen, heads, dim, kv_heads=None, causal=False,
                num_splits="default", precision="fp16"):
    """Create the inputs once and return a function that runs attention once."""
    kv_heads = kv_heads or heads
    if heads % kv_heads:
        raise ValueError("heads must be a multiple of kv_heads")
    if backend == "fa1" and kv_heads != heads:
        raise ValueError("unsupported: FA-1 has no grouped-query attention")
    flash_attn_version(backend)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]

    def rand(n_heads):
        return torch.randn(batch, seqlen, n_heads, dim, device=DEVICE, dtype=dtype)

    q, k, v = rand(heads), rand(kv_heads), rand(kv_heads)
    if backend == "standard":
        q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))  # (B, H, N, D)
        if kv_heads != heads:  # copy each K/V head for its group of query heads, once
            k, v = (x.repeat_interleave(heads // kv_heads, dim=1) for x in (k, v))
        future = None
        if causal:
            future = torch.ones(seqlen, seqlen, dtype=torch.bool, device=DEVICE).triu(1)

        def standard():
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim)
            if future is not None:
                scores.masked_fill_(future, float("-inf"))
            return torch.matmul(torch.softmax(scores, dim=-1), v)

        return standard

    if backend == "fa2":
        if num_splits == "default":
            from flash_attn import flash_attn_func
            return lambda: flash_attn_func(q, k, v, causal=causal)
        # The same attention through the KV-cache function, which accepts the number of splits
        # of K/V: 1 turns split-KV off
        from flash_attn import flash_attn_with_kvcache
        return lambda: flash_attn_with_kvcache(q, k, v, causal=causal, num_splits=num_splits)

    from flash_attn.flash_attn_interface import flash_attn_unpadded_func
    q, k, v = (x.reshape(batch * seqlen, heads, dim) for x in (q, k, v))
    cu = torch.arange(0, (batch + 1) * seqlen, seqlen, device=DEVICE, dtype=torch.int32)
    return lambda: flash_attn_unpadded_func(q, k, v, cu, cu, seqlen, seqlen, 0.0, causal=causal)


def run_for(kernel, seconds, calls_per_sync):
    """Call the kernel for at least `seconds`; return (calls, elapsed_s)."""
    calls, start = 0, time.perf_counter()
    while True:
        for _ in range(calls_per_sync):
            kernel()
        torch.cuda.synchronize()
        calls += calls_per_sync
        elapsed = time.perf_counter() - start
        if elapsed >= seconds:
            return calls, elapsed


def measure(handle, kernel, warmup_s, window_s):
    calls, elapsed = run_for(kernel, warmup_s, 1)
    # Wait for the GPU about every 0.1 s, so short kernels are not interrupted constantly
    calls_per_sync = max(1, round(0.1 * calls / elapsed))

    with StateSampler(handle) as sampler:
        e0 = energy_mj(handle)
        calls, elapsed = run_for(kernel, window_s, calls_per_sync)
        energy_j = (energy_mj(handle) - e0) / 1000

    s = sampler.samples
    masks = [x["throttle"] for x in s if x["throttle"] is not None]
    union = 0
    for mask in masks:
        union |= mask

    def mean(key):
        return sum(x[key] for x in s) / len(s)

    row = {
        "calls": calls,
        "window_s": elapsed,
        "ms_per_call": 1000 * elapsed / calls,
        "total_energy_j": energy_j,
        "joules_per_call": energy_j / calls,
        "avg_power_w": energy_j / elapsed,
        "sampled_power_w": mean("power_w"),
        "sm_clock_mhz": mean("sm_clock_mhz"),
        "mem_clock_mhz": mean("mem_clock_mhz"),
        "start_temp_c": s[0]["temp_c"],
        "max_temp_c": max(x["temp_c"] for x in s),
        "throttle_reasons": throttle_names(union) if masks else "unavailable",
        "power_cap_fraction": sum(bool(m & 0x4) for m in masks) / len(masks) if masks else "",
    }
    return row, s


def write_trace(path, samples):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
        w.writeheader()
        w.writerows(samples)


def is_oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def pair_key(row):
    return tuple(str(row[k]) for k in PAIR_KEY)


def is_complete(rows, backends):
    """True if every backend has all its repeats, or ended with OOM / unsupported."""
    for backend in backends:
        mine = [r for r in rows if r["backend"] == backend]
        ok = sum(r["status"] == "ok" for r in mine)
        gave_up = any(r["status"] == "OOM" or r["status"].startswith("unsupported") for r in mine)
        if not gave_up and (not mine or ok < int(mine[0]["repeats"])):
            return False
    return True


def load_finished(path, backends):
    """Return the keys of finished pairs, and drop rows of unfinished ones from the file."""
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
        return set()
    with open(path, newline="") as f:
        text = f.read()
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()  # a line cut off while it was being written
    reader = csv.DictReader(lines)
    if reader.fieldnames != FIELDS:
        raise SystemExit(f"{path} has different columns; move it or use another --out")
    rows = [r for r in reader if None not in r.values()]

    groups = {}
    for row in rows:
        groups.setdefault(pair_key(row), []).append(row)
    done = {key for key, group in groups.items() if is_complete(group, backends)}
    kept = [r for r in rows if pair_key(r) in done]
    if len(kept) != len(rows) or "".join(lines) != text:
        with open(path + ".tmp", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(kept)
        os.replace(path + ".tmp", path)
    return done


def last_run_numbers(path):
    """Highest run number of each experiment in the results file; run_id is <experiment>_<number>."""
    last = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            number = int(row["run_id"].rsplit("_", 1)[1])
            last[row["experiment"]] = max(number, last.get(row["experiment"], 0))
    return last


class Session:
    """Everything shared by all runs: GPU handle, output files and finished pairs."""

    def __init__(self, args, results):
        self.args, self.results = args, results
        stem = os.path.splitext(results)[0]  # e.g. results/fa1
        self.summary, self.errors = stem + "_summary.csv", stem + "_errors.csv"
        self.traces = stem + "_traces"
        self.backends = ("standard", args.flash)
        os.makedirs(self.traces, exist_ok=True)  # also creates the results folder
        self.done = load_finished(self.results, self.backends)
        self.counts = last_run_numbers(self.results)  # new runs continue the numbering
        print(f"{self.results}: {len(self.done)} pairs already finished", flush=True)
        self.failed = 0

        self.handle = gpu_handle()
        self.gpu = torch.cuda.get_device_name()

        time.sleep(5)
        with StateSampler(self.handle) as idle:
            time.sleep(5)
        self.idle_w = sum(x["power_w"] for x in idle.samples) / len(idle.samples)

    def save(self, rows):
        """Append a finished pair to the results file right away and refresh the summary."""
        with open(self.results, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        write_summary([self.results], self.summary)

    def log_error(self, row, message):
        self.failed += 1
        with open(self.errors, "a", newline="") as f:
            csv.writer(f).writerow([row["timestamp"], self.gpu,
                                    row["backend"], pair_key(row), message])
        print(f"ERROR, pair not saved: {row['backend']} {pair_key(row)}: {message}", flush=True)


def run_backend(session, experiment, backend, shape, tile, q_in_regs, share_qk, num_splits,
                precision):
    """Rows for all repeats of one backend, or None after an unexpected error."""
    args = session.args
    rows = []
    for repeat in range(args.repeats):
        session.counts[experiment] = session.counts.get(experiment, 0) + 1
        run_id = f"{experiment}_{session.counts[experiment]}"
        row = dict(shape, run_id=run_id,
                   timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
                   gpu=session.gpu,
                   **tile_columns(tile, q_in_regs, share_qk, num_splits), precision=precision,
                   backend=backend, experiment=experiment, repeats=args.repeats,
                   warmup_s=args.warmup, min_window_s=args.seconds,
                   repeat=repeat, idle_power_w=session.idle_w, status="ok")
        kernel = error = None
        try:
            # `standard` ignores num_splits
            kernel = make_kernel(backend, **shape, num_splits=num_splits, precision=precision)
            metrics, samples = measure(session.handle, kernel, args.warmup, args.seconds)
            row.update(metrics)
            write_trace(os.path.join(session.traces, run_id + ".csv"), samples)
        except Exception as e:
            message = (str(e).splitlines() or [type(e).__name__])[0]
            if is_oom(e):
                row["status"] = "OOM"
            elif message.startswith("unsupported"):
                row["status"] = message
            else:
                error = message

        del kernel
        gc.collect()
        if error:
            session.log_error(row, error)
        torch.cuda.empty_cache()  # raises if a failure left the GPU context unusable
        if error:
            return None
        rows.append(row)
        print(f"{experiment} {backend} {shape} tile={tile} q_in_regs={q_in_regs} "
              f"share_qk={share_qk} num_splits={num_splits} {precision} repeat={repeat} {row['status']} "
              f"{row.get('joules_per_call', '')}", flush=True)
        if row["status"] != "ok":
            break
    return rows


def run_pair(session, experiment, batch, seqlen, heads, dim, causal, kv_heads=None,
             tile="default", q_in_regs=False, share_qk=False, num_splits="default",
             precision="fp16"):
    """Measure `standard` and FlashAttention for one configuration, then save both."""
    shape = {"batch": batch, "seqlen": seqlen, "heads": heads,
             "kv_heads": kv_heads or heads, "dim": dim, "causal": causal}
    args = session.args
    if num_splits != "default" and (args.flash != "fa2" or tile != "default"):
        raise SystemExit("num_splits needs --flash fa2 and the default tile (split-KV has its "
                         "own tile sizes)")
    set_tile(args.flash, tile, q_in_regs, share_qk)  # `standard` is not affected by it
    columns = dict(tile_columns(tile, q_in_regs, share_qk, num_splits), precision=precision)
    key = pair_key(dict(shape, **columns, experiment=experiment, repeats=args.repeats,
                        warmup_s=args.warmup, min_window_s=args.seconds))
    if key in session.done:
        print(f"skip (finished): {experiment} {shape} {columns}", flush=True)
        return

    pair = []
    for backend in session.backends:
        rows = run_backend(session, experiment, backend, shape, tile, q_in_regs, share_qk,
                           num_splits, precision)
        if rows is None:
            return  # nothing is saved, so the whole pair is redone next time
        pair += rows
    session.save(pair)
    session.done.add(key)


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--flash", required=True, choices=["fa1", "fa2"],
                   help="FlashAttention version to compare with `standard`")
    p.add_argument("--tiles", action="store_true",
                   help="run the tile, warps and shared-memory experiments (patched FA-2 build)")
    p.add_argument("--out", help="results CSV file, default: see the top of this file")
    p.add_argument("--repeats", type=int, default=5, help="runs of each configuration")
    p.add_argument("--warmup", type=float, default=5.0, help="seconds before each window")
    p.add_argument("--seconds", type=float, default=10.0, help="minimum measured window")

    return p.parse_args()


def main():
    args = parse_args()
    flash_attn_version(args.flash)  # stop now if the wrong environment is active

    name = "fa2_tiles.csv" if args.tiles else args.flash + ".csv"
    session = Session(args, args.out or os.path.join("results", name))

    if not args.tiles:
        # Experiment 1: sequence length x batch size (causal)
        seqlens = (512, 1024, 2048, 4096, 8192, 16384, 32768)
        batches = (1, 2, 4, 8, 16, 32)
        heads, dim, causal = 8, 64, True
        for seqlen in seqlens:
            for batch in batches:
                run_pair(session, "seqlen_batch", batch=batch, seqlen=seqlen, heads=heads,
                         dim=dim, causal=causal, tile="default")

        # Experiment 2: number of heads (causal)
        heads_list = (1, 4, 8, 16, 32, 64)
        batch, seqlen, dim, causal = 8, 4096, 64, True
        for heads in heads_list:
            run_pair(session, "heads", batch=batch, seqlen=seqlen, heads=heads, dim=dim,
                     causal=causal, tile="default")

        # Experiment 3: head dimension (causal)
        dims = (32, 64, 128)
        batch, seqlen, heads, causal = 8, 4096, 8, True
        for dim in dims:
            run_pair(session, "dim", batch=batch, seqlen=seqlen, heads=heads, dim=dim,
                     causal=causal, tile="default")

        # Experiment 4: model shapes, each with its own causal mode and K/V heads
        # Shape of ONE attention layer of each model: (heads, kv_heads, head dim, causal, max length).
        models = {
            "bert-base": (12, 12, 64, False, 512),
            "modernbert-base": (12, 12, 64, False, 8192),
            "gpt2-small": (12, 12, 64, True, 1024),
            "gpt2-xl": (25, 25, 64, True, 1024),
            "llama2-7b": (32, 32, 128, True, 4096),
            "llama2-13b": (40, 40, 128, True, 4096),
            "llama2-70b": (64, 8, 128, True, 4096),
            "llama3.1-8b": (32, 8, 128, True, 131072),
            "llama3.1-70b": (64, 8, 128, True, 131072),
            "llama3.1-405b": (128, 8, 128, True, 131072),
        }
        seqlens = (512, 1024, 4096, 16384, 65536, 131072)  # those up to the model's maximum
        batches = (1, 8)
        for model, (heads, kv_heads, dim, causal, max_len) in models.items():
            for seqlen in seqlens:
                if seqlen > max_len:
                    continue
                for batch in batches:
                    run_pair(session, model, batch=batch, seqlen=seqlen, heads=heads, dim=dim,
                             causal=causal, kv_heads=kv_heads, tile="default")

        # Experiment 7 (FA-2 only): split-KV off (1), a chosen number of splits, and FA-2's own
        # choice. Batch 1 and few heads, where the normal kernel can have too few thread blocks
        # to keep all SMs busy
        if args.flash == "fa2":
            splits = ("default", 1, 2, 4, 8, 16, 32)
            seqlens = (512, 32768)
            heads_list = (1, 8)
            dims = (64, 128)
            batch, causal = 1, True
            for dim in dims:
                for seqlen in seqlens:
                    for heads in heads_list:
                        for num_splits in splits:
                            run_pair(session, "split_kv", batch=batch, seqlen=seqlen,
                                     heads=heads, dim=dim, causal=causal, tile="default",
                                     num_splits=num_splits)

        # Experiment 8: precision. fp16 and bf16 are the two data types FlashAttention accepts
        precisions = ("fp16", "bf16")
        seqlens = (512, 32768)
        batches = (1, 8)
        dims = (64, 128)
        heads, causal = 8, True
        for dim in dims:
            for seqlen in seqlens:
                for batch in batches:
                    for precision in precisions:
                        run_pair(session, "precision", batch=batch, seqlen=seqlen, heads=heads,
                                 dim=dim, causal=causal, tile="default", precision=precision)

        # Experiment 9: causal mask off and on, same shapes
        causal_modes = (False, True)
        seqlens = (512, 32768)
        batches = (1, 8)
        dims = (64, 128)
        heads = 8
        for dim in dims:
            for seqlen in seqlens:
                for batch in batches:
                    for causal in causal_modes:
                        run_pair(session, "causal_mask", batch=batch, seqlen=seqlen, heads=heads,
                                 dim=dim, causal=causal, tile="default")

    else:
        # Experiment 5: tile size and warps. The default is 128,128,4 for head dim 64 and
        # 128,64,4 for head dim 128
        tiles = ("64,64,4", "64,128,4", "64,256,4", "128,64,4", "128,128,4", "256,64,4",
                 "128,64,2", "128,128,2", "128,64,8", "128,128,8")  # "M,N,warps"
        seqlens = (512, 32768)
        batches = (1, 8)
        dims = (64, 128)
        heads, causal = 8, True  # causal, as in LLMs
        for dim in dims:
            for seqlen in seqlens:
                for batch in batches:
                    for tile in tiles:
                        run_pair(session, "tiles", batch=batch, seqlen=seqlen, heads=heads,
                                 dim=dim, causal=causal, tile=tile)

        # Experiment 6: Q in registers and shared Q/K memory
        tiles = ("64,64,4", "128,64,4", "128,128,4")
        modes = ((False, False), (True, False), (True, True))  # (q_in_regs, share_qk)
        seqlens = (512, 32768)
        batches = (1, 8)
        dims = (64, 128)
        heads, causal = 8, True
        for dim in dims:
            for seqlen in seqlens:
                for batch in batches:
                    for tile in tiles:
                        for q_in_regs, share_qk in modes:
                            run_pair(session, "smem_modes", batch=batch, seqlen=seqlen,
                                     heads=heads, dim=dim, causal=causal, tile=tile,
                                     q_in_regs=q_in_regs, share_qk=share_qk)

    if session.failed:
        raise SystemExit(f"{session.failed} pairs failed; see {session.errors} and run again")


if __name__ == "__main__":
    main()
