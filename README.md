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

5. Add your account to `run_bench.slurm` if needed, then:

       sbatch run_bench.slurm fa2
       sbatch run_bench.slurm fa1

## What to look for

- `total energy counter` OK: energy is measured directly.
- Only `power draw` OK: energy must be integrated from power samples (not yet in `bench.py`).
- MIG enabled: per-job power and energy may be unavailable or cover the whole GPU.
- Nsight Compute is a separate permission check. In a GPU session:
  `ncu --set basic python bench.py --backend fa2 --seconds 0.1 --repeats 1`
  (this is slow; an `ERR_NVGPUCTRPERM` error means counters are restricted).

## Measurement notes

- Energy is for the GPU board only, and includes idle power. `idle_watts` is recorded.
- Forward pass only, non-causal, fp16.
- fa1 and fa2 both use PyTorch 2.0.1 with CUDA 11.8. Each batch job runs `standard` and its own FlashAttention version.
- Compare runs from the same node where possible.

srun --partition=gpu --gres=gpu:a100:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=02:00:00 --pty bash
