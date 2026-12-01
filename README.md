# FlashAttention energy study

## Progress so far

**Goal:** measure how FlashAttention's kernel configuration affects energy on A100 GPUs (TAMU
Grace). We use the existing FA-1 (1.0.9) and FA-2 (2.5.6) packages, a patched FA-2 build with
selectable tile sizes, and compare them with standard
attention.

**Done and checked on Grace**
- Separate environments for FA-1 and FA-2, and the patched FA-2 (PyTorch 2.0.1, CUDA 11.8).
- `verify.py` passes: attention outputs are correct, and in the patched build the kernel that ran has
  the requested tile.
- The GPU's energy counter and power are readable.
- Full batch jobs with `sbatch` (one job per experiment) and the FA-2 build from source work: all
  ten experiments below ran.
- Nsight Compute (`ncu`) hardware counters are restristed to admin access, so we were unable to analyze those.
- Throttle reasons are readable: every results row has `throttle_reasons` and `power_cap_fraction`. Only
  `sw_power_cap` and `none` were recorded, so there was no thermal or hardware slowdown. 

**Early result** (batch 8, length 4096, 8 heads, head dim 64; from a first, simpler script)

| | Time per call | Energy per call |
|---|---|---|
| Standard | ~11.4 ms | ~2.84 J |
| FA-1 | ~3.25 ms | ~0.81 J |
| FA-2 | ~1.68 ms | ~0.42 J |

Nearly all runs were at the 250 W power cap, so energy followed time.

**Code written, not yet run on a GPU**
- Steps 1 and 2 (`measure.py`): time, energy, power, clocks, temperature and throttling over
  sequence length, batch size, heads, head dimension and model attention shapes.
- Step 3 (`resources.py`): shared memory, registers, blocks per SM, occupancy and Tensor Core
  utilization of the default kernels.

### Experiments

A "pair" is one configuration measured for `standard` and for FlashAttention on the same GPU.
FA-1 and FA-2 are always measured in separate jobs.

| Exp | Name | Script | Results file | Runs with |
|---|---|---|---|---|
| 1 | Sequence length x batch | `exp01_seqlen_batch.py` | `<flash>_seqlen_batch.csv` | FA-1, FA-2 |
| 2 | Heads | `exp02_heads.py` | `<flash>_heads.csv` | FA-1, FA-2 |
| 3 | Head dimension | `exp03_dim.py` | `<flash>_dim.csv` | FA-1, FA-2 |
| 4 | Model shapes | `exp04_models.py` | `<flash>_models.csv` | FA-1, FA-2 |
| 5 | Tile size and warps | `exp05_tiles.py` | `fa2_tiles.csv` | patched FA-2 |
| 6 | Q in registers, shared Q/K memory | `exp06_smem_modes.py` | `fa2_smem_modes.csv` | patched FA-2 |
| 7 | Split-KV | `exp07_split_kv.py` | `fa2_split_kv.csv` | FA-2 |
| 8 | fp16 against bf16 | `exp08_precision.py` | `<flash>_precision.csv` | FA-1, FA-2 |
| 9 | Causal mask off / on | `exp09_causal_mask.py` | `<flash>_causal_mask.csv` | FA-1, FA-2 |
| 10 | Prefill, decode, training | `exp10_phases.py` | `<flash>_phases.csv` | FA-1, FA-2 |
| 3b | Kernel resources (Step 3) | `resources.py` | `<flash>_resources.csv` | FA-1, FA-2 |

## First run on TAMU HPRC

1. Copy this folder (not `venv/`) to your scratch space on a cluster with A100s (Grace or FASTER).
2. Load the modules 

```module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy.```

3. Get an interactive session on one A100, then create the environments
   (the scripts load the modules themselves):
  ```
       srun --partition=gpu --gres=gpu:a100:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=02:00:00 --pty bash
       bash setup_fa2.sh
       bash setup_fa2_tiles.sh
       bash setup_fa1.sh
  ```
   If the compute node has no internet access, check the HPRC docs for their web proxy.
4. Check energy access first:

       module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
       source $SCRATCH/SuperComputingProject/venv_fa2/bin/activate
       python check_energy_access.py

5. Add your account to `run_experiment.slurm` if needed (the `--account` line).

## Running the experiments

Run from the project folder. It holds `measure.py`, the library every experiment script uses (kernels, timing,
energy, the results file, skipping finished pairs), and the environments.

1. Optional test of every script:
```
srun --partition=gpu --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=01:00:00 --pty bash -i
cd $SCRATCH/SuperComputingProject
module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
source venv_fa2_tiles/bin/activate
python smoke_test.py --flash fa2 --only tiling exp05 exp06 resources
```
Then repeat in `venv_fa2` with `python smoke_test.py --flash fa2`, and in `venv_fa1` with `--flash fa1`. 

2. Submit everything, one job per experiment (each gets its own A100; jobs run in parallel):

       ./submit_all.sh fa1     # exp 1-4 and 8-10 in venv_fa1, plus resources.py
       ./submit_all.sh fa2     # exp 1-4, 7-10 in venv_fa2; exp 5-6 in venv_fa2_tiles; resources.py

   Each `expNN_*.py` script holds one experiment's sweep. `resources.py` satisfies Step 3.

   `submit_all.sh` passes a job name and a time limit to `run_experiment.slurm`, which runs
   `verify.py` (a correctness check: the attention outputs are right and, in the patched build, the kernel that
   ran has the requested tile) and then the experiment script. Jobs with the same name wait for each other, so one results file never has two writers. One experiment alone:

       sbatch --job-name=exp01_fa2 --time=04:00:00 run_experiment.slurm fa2 venv_fa2 exp01_seqlen_batch.py --flash fa2

**Resuming:** if a job fails or times out, run `./submit_all.sh` again (or the single `sbatch` line). `standard`
and FlashAttention are measured as a pair on the same GPU, and both are appended to the results file only when
both are done. Finished pairs are skipped. A pair counts as finished only for the same `--repeats`, `--warmup`
and `--seconds`. To measure everything again, move the old CSV file. The time limits in `submit_all.sh` are
estimates.

## Analysis

Run these on the login node, from the project folder. They only read `results/`.

    python derive.py          # adds throughput, percent of peak, GFlops/W, bandwidth -> derived/<name>.csv
    python pareto.py          # lowest-energy configuration within the time band, per workload -> pareto_summary.csv
    python make_figures.py    # figures 1 to 6 -> figures/fig01 ... fig06 and figures/data/*.csv (';'-separated)

`make_figures.py` needs matplotlib, which is not in the experiment environments. Use a separate environment on scratch:
```
    module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0
    python -m venv $SCRATCH/venv_plot
    source $SCRATCH/venv_plot/bin/activate
    export PIP_CACHE_DIR=$SCRATCH/.pip_cache
    pip install --no-cache-dir matplotlib
```

### Analysis definitions

- FLOPs per call: F = 4 B H N^2 d c for prefill (c = 1/2 if causal), 4 B H N d for decode, 3.5 x the prefill
  count for training. d is the head dimension. Only the two matrix multiplications are counted.
- Throughput = F / t. Percent of peak = 100 (F / t) / 312 TFLOPS. GFlops/W = F / E / 1e9.
- Decode bandwidth: BW = 2 B N H_kv d 2 bytes / t; percent of peak = 100 BW / 1555 GB/s.
- Energy E is whole-board energy per call, idle power included (`--energy dynamic` subtracts P_idle x t).
- Chosen configuration: the lowest E among configurations with t <= 1.05 x t_fastest.
- Verdict: saving = 1 - E_chosen / E_fastest. `robust` if saving > 2 SE(saving), `within noise` otherwise,
  `fastest=best` if the chosen configuration is the fastest. SE(saving) = (E_chosen / E_fastest) x
  sqrt(r_chosen^2 + r_fastest^2), where r = standard error of the mean E / mean E over the repeats.
  This is a screening rule (independent errors, a few repeats), so re-measure the rows you report.
- Notes column: `drift` = (max t_std - min t_std) / mean t_std over the workload's `standard` runs, shown above
  2.5% (the GPU was not steady); `flat` = all configurations within 2% in time; `clock` = clock of the chosen run
  differs from the fastest by more than 3%.
- Power cap: `power_cap_fraction` = (samples in the measurement window with the software power cap active) /
  (samples in the window), mean over the repeats, shown as a percent. It is information, not a flag.

## What to look for

- `total energy counter` OK: energy is measured directly.
- Only `power draw` OK: energy must be integrated from power samples (not yet in `measure.py`).
- MIG enabled: per-job power and energy may be unavailable or cover the whole GPU.

## Measurement notes

- Energy is for the GPU board only, and includes idle power. `idle_power_w` is recorded.
- Forward pass in fp16, except Step 8 (bf16) and training in Step 10. The shape sweeps are causal; model shapes use their model's own mask.
- fa1 and fa2 both use PyTorch 2.0.1 with CUDA 11.8. Each batch job runs `standard` and its own FlashAttention version.
- Model rows are one attention layer with that model's shape, not the whole model.

## Experiments in detail

### Experiments 1 to 4: metrics and shape sweeps

Scripts `exp01_seqlen_batch.py` (batch 1 to 32 x length 512 to 32768), `exp02_heads.py`, `exp03_dim.py` and
`exp04_models.py` (ten model shapes with their own causal mode and K/V heads; lengths up to each model's
maximum, batch 1 and 8). Results go to `results/<flash>_<name>.csv`. FA-1 has no grouped-query attention, so
those models are recorded as `unsupported` for FA-1.

### Step 3: shared memory, registers, occupancy and Tensor Core utilization

`resources.py` runs as its own job in `submit_all.sh` (and a second one for the patched build). To run only
this part, on a GPU node with the matching environment:

    python resources.py --flash fa2     # -> results/fa2_resources.csv

One row per GPU kernel that an attention call launches (`standard` launches several). The shapes are the loops
in `main()` of `resources.py`. Finished configurations are skipped.

| Columns | Source |
|---|---|
| grid, threads, warps, registers, shared memory per block | PyTorch profiler trace |
| shared memory per thread, warp, SM, GPU; blocks per SM; `max_occupancy_pct` | calculated |
| `tensor_util_*`, `achieved_occupancy_pct`, `ncu_theoretical_occupancy_pct`, `sm_active_pct` | `ncu` |

- Per thread and per warp are the block's shared memory divided evenly.
- `max_blocks_per_sm` is an estimate. Check it against `ncu_theoretical_occupancy_pct`.
- `tensor_util_active_pct` counts only cycles in which an SM is active, `elapsed` counts all cycles.
- Status `no_ncu` means the `ncu` columns are empty. The next run retries these rows. The reason is in the job's
  `.out` file, and ncu's output is in `results/<flash>_resources_ncu/`.
- [FILL IN: whether the `ncu` metric names worked on Grace. To check them: `ncu --query-metrics`.]
- Do not use these runs for time or energy: `ncu` replays and slows the kernels.

### Experiment 5: tile size and warps

FlashAttention fixes tile M, tile N and warps when it is compiled. `patch_flash_attn.py` adds 16 configurations
to the FA-2 source (10 tile and warp choices, plus Experiment 6's), and
`FA_TILE="M,N,warps,q_in_regs,share_qk"` picks one at run time (forward pass, head dimension 64 or 128, no
dropout). It lives in its own environment, so `venv_fa2` stays unmodified.

1. Build once, in an interactive session (takes a long time):

       srun --partition=gpu --gres=gpu:a100:1 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G --time=04:00:00 --pty bash
       bash setup_fa2_tiles.sh

2. `./submit_all.sh fa2` submits `exp05_tiles.py`, `exp06_smem_modes.py` and `resources.py --tiles` in
   `venv_fa2_tiles`. Results: `results/fa2_tiles.csv` and `results/fa2_tiles_resources.csv`.

Each job first runs `verify.py fa2`, which checks every tile: correct output, and that the kernel that ran really
has the requested M, N and warps. The tiles are in `exp05_tiles.py`, `resources.py` and `patch_flash_attn.py`
(keep the lists the same). To add a combination, edit `TILES` in `patch_flash_attn.py`, build again and add it
to the scripts.

- `tile_m`, `tile_n`, `warps`, `q_in_regs`, `share_qk` say `default` when FlashAttention chose the kernel itself
  (Experiments 1 to 4). Each tile is saved as a pair with its own `standard` measurement, which carries the same
  tile values although the tile does not affect it.
- Choosing a tile switches split-KV off, so compare tiles with each other, not with the Experiment 1 to 4 FA-2
  rows (which may use split-KV).
- The default tile is 128 x 128, 4 warps for head dimension 64, and 128 x 64, 4 warps for 128. This was checked
  against the FA-2 launch code: on an A100 (sm80) without dropout it picks exactly these.
- The patched build is compiled for the A100 only. The tile experiment is causal only.
- Results CSVs written before this experiment have fewer columns. Move them before running again.

### Experiment 6: Q in registers and shared Q/K memory

Part of the same patched build and environment as Experiment 5 (`exp06_smem_modes.py`).

| `q_in_regs` | `share_qk` | Where Q and K are |
|---|---|---|
| False | False | both in shared memory |
| True | False | Q is copied to registers; its shared memory stays allocated |
| True | True | Q is copied to registers, then K and V reuse its shared memory |

- Compiled for tiles 64x64, 128x64 and 128x128 with 4 warps (`SMEM_MODE_TILES`).
- `share_qk` without `q_in_regs` is not a separate mode, so the scripts refuse it.
- The job time limits in `submit_all.sh` are 6 h (Experiment 5) and 5 h (Experiment 6) with 5 repeats, plus the
  resource part. If a job stops at the time limit, submit it again.
- After changing `patch_flash_attn.py`, delete `venv_fa2_tiles` and run `setup_fa2_tiles.sh` again.

### Experiment 7: split-KV

`exp07_split_kv.py`, FA-2 only, in the normal `venv_fa2` (no patch or rebuild). It covers prefill and decode.

| `num_splits` | Meaning | How it is called |
|---|---|---|
| `default` | FA-2 decides from the shape | `flash_attn_func` |
| 1 | split-KV off | `flash_attn_with_kvcache(..., num_splits=1)` |
| 2 to 32 | K/V cut into that many parts | `flash_attn_with_kvcache(..., num_splits=N)` |

- With more than 1 split, FA-2 uses a different kernel (fixed tile 64 x 256 for head dimension 64, 64 x 128 for
  128) plus a second kernel that combines the partial results.
- At length 512 there are only 2 or 4 key blocks, so larger numbers leave some splits empty.
- In decode, appending to the cache uses the split-KV kernel even with 1 split; only more than 1 split adds the
  combine kernel.
- A chosen tile (Experiments 5 and 6) always runs with 1 split, and `num_splits` cannot be combined with it.
- `default` does not record which number FA-2 chose. In the resources CSV, the kernel names show whether the
  split kernel ran, and `grid_blocks` the size of its grid.
- Prefill with `default` goes through `flash_attn_func`, while the explicit split counts go through
  `flash_attn_with_kvcache`. Differences between `default` and the explicit counts in prefill can therefore come
  from the different code path as well as from the number of splits.
- Results CSVs written before this experiment have fewer columns. Move them before running again.

### Experiment 8: precision

`exp08_precision.py` compares fp16 and bf16, for both FlashAttention versions; no rebuild is needed.

- Both are 16-bit. bf16 has the range of fp32 but fewer digits of precision than fp16.
- FA-1 and FA-2 accept only these two types, so there are no 8-bit or 4-bit runs. Quantized models usually
  quantize the weights (and sometimes the stored K/V); their attention is still computed on 16-bit values with
  these kernels.

### Experiment 9: causal mask

`exp09_causal_mask.py` measures the same shapes with the causal mask off and on. The matching resource results
are part of `resources.py`.

- `standard` computes all scores and then hides the masked ones, so it is not expected to get faster with the
  mask. FlashAttention can skip the blocks that are fully masked.

### Experiment 10: prefill, decode and training

`exp10_phases.py`; the column is `phase`.

| `phase` | What one call does | `seqlen` means |
|---|---|---|
| `prefill` | all tokens of the prompt attend at once (causal) | prompt length |
| `decode` | one new token per sequence: add its K and V to the cache, attend with its query | cached keys, the new one included |
| `training` | prefill followed by the backward pass (gradients of Q, K, V), no dropout | sequence length |

- FA-2 appends to the cache inside its kernel (`flash_attn_with_kvcache`). FA-1 and `standard` have no such
  kernel here, so the new K and V are copied first, and that copy is measured too.
- For energy per generated token, divide a decode row's `joules_per_call` by `batch`.
- The cost of the backward pass is a `training` row minus the matching `prefill` row. `standard` keeps all scores
  for the backward pass, so expect it to run out of memory at long lengths.
- Training uses FlashAttention's default kernels: tile and split settings are not allowed.
- A decode step can be very short. The GPU may then wait for Python to launch the next call, so the energy
  includes idle power: compare `sampled_power_w` with prefill and `idle_power_w`.
