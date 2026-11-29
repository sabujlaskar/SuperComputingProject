#!/bin/bash
#SBATCH --job-name=fa-energy
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# Submit: sbatch run_bench.slurm fa1   (or fa2)
module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
set -euo pipefail

ENV=${1:?usage: sbatch run_bench.slurm fa1|fa2}
source "$SCRATCH/SuperComputingProject/venv_$ENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"

nvidia-smi
python check_energy_access.py

BACKENDS="standard $ENV"

for n in 1024 2048 4096 8192; do
  for b in $BACKENDS; do
    python bench.py --backend "$b" --seqlen "$n" --out "results_${ENV}_${SLURM_JOB_ID}.csv" \
      || echo "FAILED: backend=$b seqlen=$n"
  done
done
