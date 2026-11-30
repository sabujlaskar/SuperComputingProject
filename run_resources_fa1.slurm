#!/bin/bash
#SBATCH --job-name=res_fa1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --dependency=singleton   # never two of these jobs writing at once
# standard + FlashAttention-1. Submit from the project folder: sbatch run_resources_fa1.slurm [resources.py options]
module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source venv_fa1/bin/activate

nvidia-smi
python verify.py fa1
python resources.py --flash fa1 "$@"
