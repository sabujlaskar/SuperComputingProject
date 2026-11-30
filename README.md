# FlashAttention energy study: first run on TAMU HPRC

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
- Forward pass only, fp16, with the causal mask off and on.
- fa1 and fa2 both use PyTorch 2.0.1 with CUDA 11.8. Each batch job runs `standard` and its own FlashAttention version.

srun --partition=gpu --gres=gpu:a100:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=02:00:00 --pty bash

## Steps 1 and 2: metrics and shape sweeps

`measure.py` runs the experiments. The command line has only the run
settings (`python measure.py --help`). The swept values are variables set before each
experiment block in `main()`.

Batch jobs (submit from the project folder; extra options go to `measure.py`):

    sbatch run_fa1.slurm     # standard + fa1 -> results/fa1.csv
    sbatch run_fa2.slurm     # standard + fa2 -> results/fa2.csv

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
