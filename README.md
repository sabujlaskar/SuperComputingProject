# FlashAttention energy study

## Progress so far

**Goal:** measure how FlashAttention's kernel configuration affects energy on A100 GPUs (TAMU
Grace). We use the existing FA-1 (1.0.9) and FA-2 (2.5.6) packages and compare them with standard
attention.

**Done and checked on Grace**
- Separate environments for FA-1 and FA-2 (PyTorch 2.0.1, CUDA 11.8).
- `verify.py` passes for both: attention outputs are correct.
- The GPU's energy counter and power are readable.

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

**Still to check on Grace**
- A full batch job with `sbatch`.
- Nsight Compute (`ncu`) access to hardware counters (needed for Tensor Core utilization).
- Throttle reasons readable.
- FA-2 builds from source (needed from Step 4).

**Next:** run Steps 1 to 3, then Step 4 onward (tile sizes and warps, ...). The full list is in
`TODO.md`.

## First run on TAMU HPRC

1. Copy this folder (not `venv/`) to your scratch space on a cluster with A100s (Grace or FASTER).
2. Find the settings: `maxconfig -g a100`, `module spider Python`, `module spider CUDA`.
3. Get an interactive session on one A100, then create the environments
   (the scripts load the modules themselves):

       bash setup_fa2.sh
       bash setup_fa1.sh

   If the compute node has no internet access, check the HPRC docs for their web proxy.
4. Check energy access first:

       module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
       source $SCRATCH/SuperComputingProject/venv_fa2/bin/activate
       python check_energy_access.py

5. Add your account to `run_fa1.slurm` and `run_fa2.slurm` if needed, then submit them
   (see "Steps 1 and 2" below).

## What to look for

- `total energy counter` OK: energy is measured directly.
- Only `power draw` OK: energy must be integrated from power samples (not yet in `measure.py`).
- MIG enabled: per-job power and energy may be unavailable or cover the whole GPU.
- Nsight Compute is a separate permission check. In a GPU session:
  `ncu --set basic python -c "import torch, measure; measure.make_kernel('fa2', 1, 1024, 8, 64)(); torch.cuda.synchronize()"`
  (this is slow; an `ERR_NVGPUCTRPERM` error means counters are restricted).

## Measurement notes

- Energy is for the GPU board only, and includes idle power. `idle_power_w` is recorded.
- Forward pass in fp16, except Step 8 (bf16) and training in Step 10. The shape sweeps are causal; model shapes use their model's own mask.
- fa1 and fa2 both use PyTorch 2.0.1 with CUDA 11.8. Each batch job runs `standard` and its own FlashAttention version.

srun --partition=gpu --gres=gpu:a100:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=02:00:00 --pty bash

## Steps 1 and 2: metrics and shape sweeps

`measure.py` runs the experiments. The command line has only the run
settings (`python measure.py --help`). The swept values are variables set before each
experiment block in `main()`.

Batch jobs (submit from the project folder; extra options go to `measure.py`):

    sbatch run_fa1.slurm     # standard + fa1 -> results/fa1.csv and fa1_resources.csv
    sbatch run_fa2.slurm     # standard + fa2 -> results/fa2.csv and fa2_resources.csv

Each job runs `verify.py`, then `resources.py` (Step 3), then `measure.py`.

**Resuming:** if a job fails or times out, submit it again. `standard` and FlashAttention are
measured as a pair on the same GPU, and both are appended to the results file only when both are
done. Finished pairs are skipped. A pair counts as finished only for the same `--repeats`,
`--warmup` and `--seconds`. To measure everything again, move the old CSV file.

Quick test on a GPU node (use a separate file; shorten the lists in `main()` first):

    python measure.py --flash fa2 --repeats 2 --seconds 2 --warmup 1 --out results/test.csv

Next to `results/fa2.csv` are `fa2_summary.csv` (mean and standard deviation over repeats),
`fa2_traces/` (power over time) and, if something failed unexpectedly, `fa2_errors.csv`.
`OOM` and `unsupported` rows are final. Other errors are not saved and are retried.
Model rows are one attention layer with that model's shape, not the whole model.

## Step 3: shared memory, registers, occupancy and Tensor Core utilization

Collected by the same two jobs, `run_fa1.slurm` and `run_fa2.slurm`. To run only this part, on
a GPU node with the matching environment:

    python resources.py --flash fa2     # -> results/fa2_resources.csv

One row per GPU kernel that an attention call launches (`standard` launches several). The shapes
are the loops in `main()` of `resources.py`. Finished configurations are skipped.

| Columns | Source |
|---|---|
| grid, threads, warps, registers, shared memory per block | PyTorch profiler trace |
| shared memory per thread, warp, SM, GPU; blocks per SM; `max_occupancy_pct` | calculated |
| `tensor_util_*`, `achieved_occupancy_pct`, `ncu_theoretical_occupancy_pct`, `sm_active_pct` | `ncu` |

- Per thread and per warp are the block's shared memory divided evenly.
- `max_blocks_per_sm` is an estimate. Check it against `ncu_theoretical_occupancy_pct`.
- `tensor_util_active_pct` counts only cycles in which an SM is active, `elapsed` counts all cycles.
- Status `no_ncu` means the `ncu` columns are empty. The next run retries these rows. The reason
  is in the job's `.out` file, and ncu's output is in `results/<flash>_resources_ncu/`.
- The `ncu` metric names have not been tried on Grace. To check them: `ncu --query-metrics`.
- Do not use these runs for time or energy: `ncu` replays and slows the kernels.

## Step 4: tile size and warps

FlashAttention fixes tile M, tile N and warps when it is compiled. `patch_flash_attn.py` adds 16
configurations to the FA-2 source (10 tile and warp choices, plus Step 5's), and `FA_TILE="M,N,warps,q_in_regs,share_qk"` picks one at run time (forward pass,
head dimension 64 or 128, no dropout). It lives in its own environment, so `venv_fa2` stays
unmodified.

1. Build once, in an interactive session (takes a long time):

       srun --partition=gpu --gres=gpu:a100:1 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G --time=04:00:00 --pty bash
       bash setup_fa2_tiles.sh

2. Submit from the project folder:

       sbatch run_fa2_tiles.slurm     # -> results/fa2_tiles_resources.csv and fa2_tiles.csv

The job first runs `verify.py fa2`, which checks every tile: correct output, and that the kernel that
ran really has the requested M, N and warps. It then runs `resources.py --flash fa2 --tiles`
and `measure.py --flash fa2 --tiles`. The shapes and tiles are variables in `main()` of each script
(keep the two tile lists the same). To add a combination, edit `TILES` in `patch_flash_attn.py`, build again and add it to both lists.

- `tile_m`, `tile_n`, `warps`, `q_in_regs`, `share_qk` say `default` when FlashAttention chose the
  kernel itself (Steps 1-3).
  Each tile is saved as a pair with its own `standard` measurement, which carries the same
  tile values although the tile does not affect it.
- Choosing a tile switches split-KV off, so compare tiles with each other, not with the Step 1-2
  FA-2 rows (which may use split-KV).
- The default tile is 128 x 128, 4 warps for head dimension 64, and 128 x 64, 4 warps for 128.
- The patched build is compiled for the A100 only.
- The tile experiment is causal only.
- Results CSVs written before this step have fewer columns. Move them before running again.

## Step 5: Q in registers and shared Q/K memory

Part of the same patched build, scripts and job as Step 4 (`run_fa2_tiles.slurm`), as Experiment 6.

| `q_in_regs` | `share_qk` | Where Q and K are |
|---|---|---|
| False | False | both in shared memory |
| True | False | Q is copied to registers; its shared memory stays allocated |
| True | True | Q is copied to registers, then K and V reuse its shared memory |

- Compiled for tiles 64x64, 128x64 and 128x128 with 4 warps (`SMEM_MODE_TILES`).
- `share_qk` without `q_in_regs` is not a separate mode, so the scripts refuse it.
- Experiments 5 and 6 together take about 6 hours (5 repeats) by a rough estimate, plus the resource part. If
  the job stops at the time limit, submit it again.
- After changing `patch_flash_attn.py`, delete `venv_fa2_tiles` and run `setup_fa2_tiles.sh` again.

## Step 6: split-KV

Experiment 7 in `measure.py` (and the matching block in `resources.py`), FA-2 only. It runs as part
of `run_fa2.slurm` with the normal package: no patch or rebuild is needed. It covers prefill and
decode (see Step 10).

| `num_splits` | Meaning | How it is called |
|---|---|---|
| `default` | FA-2 decides from the shape | `flash_attn_func` |
| 1 | split-KV off | `flash_attn_with_kvcache(..., num_splits=1)` |
| 2 to 32 | K/V cut into that many parts | `flash_attn_with_kvcache(..., num_splits=N)` |

- With more than 1 split, FA-2 uses a different kernel (fixed tile 64 x 256 for head dimension 64,
  64 x 128 for 128) plus a second kernel that combines the partial results.
- At length 512 there are only 2 or 4 key blocks, so larger numbers leave some splits empty.
- In decode, appending to the cache uses the split-KV kernel even with 1 split; only more than 1
  split adds the combine kernel.
- A chosen tile (Steps 4-5) always runs with 1 split, and `num_splits` cannot be combined with it.
- `default` does not record which number FA-2 chose. In the resources CSV, the kernel names show
  whether the split kernel ran, and `grid_blocks` the size of its grid.
- Results CSVs written before this step have fewer columns. Move them before running again.

## Step 8: precision

Experiment 8 in `measure.py` (and the matching block in `resources.py`) compares fp16 and bf16.
It runs as part of `run_fa1.slurm` and `run_fa2.slurm`; no rebuild is needed.

- Both are 16-bit. bf16 has the range of fp32 but fewer digits of precision than fp16.
- FA-1 and FA-2 accept only these two types, so there are no 8-bit or 4-bit runs. Quantized models
  usually quantize the weights (and sometimes the stored K/V); their attention is still computed
  on 16-bit values with these kernels.
- Results CSVs written before this step have fewer columns. Move them before running again.

## Step 9: causal mask

Experiment 9 in `measure.py` measures the same shapes with the causal mask off and on. It runs as
part of `run_fa1.slurm` and `run_fa2.slurm`. The matching resource results are already part of
Step 3 in `resources.py`.

- `standard` computes all scores and then hides the masked ones, so it is not expected to get
  faster with the mask. FlashAttention can skip the blocks that are fully masked.

## Step 10: prefill, decode and training

Experiment 10 in `measure.py` (and the matching block in `resources.py`) runs as part of
`run_fa1.slurm` and `run_fa2.slurm`; no rebuild is needed. The column is `phase`.

| `phase` | What one call does | `seqlen` means |
|---|---|---|
| `prefill` | all tokens of the prompt attend at once (causal) | prompt length |
| `decode` | one new token per sequence: add its K and V to the cache, attend with its query | cached keys, the new one included |
| `training` | prefill followed by the backward pass (gradients of Q, K, V), no dropout | sequence length |

- FA-2 appends to the cache inside its kernel (`flash_attn_with_kvcache`). FA-1 and `standard`
  have no such kernel here, so the new K and V are copied first, and that copy is measured too.
- For energy per generated token, divide a decode row's `joules_per_call` by `batch`.
- The cost of the backward pass is a `training` row minus the matching `prefill` row. `standard`
  keeps all scores for the backward pass, so expect it to run out of memory at long lengths.
- Training uses FlashAttention's default kernels: tile and split settings are not allowed.
- A decode step can be very short. The GPU may then wait for Python to launch the next call, so
  the energy includes idle power: compare `sampled_power_w` with prefill and `idle_power_w`.
- Results CSVs written before this step have fewer columns. Move them before running again.
