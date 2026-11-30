#!/bin/bash
#SBATCH --job-name=fa2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --dependency=singleton   # never two of these jobs writing at once
# standard + FlashAttention-2. Submit from the project folder: sbatch run_fa2.slurm [measure.py options]
# Collects resource details (resources.py) first, then time and energy (measure.py).
module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source venv_fa2/bin/activate

nvidia-smi
python verify.py fa2

# A failure in one part does not stop the next, but the job still ends as FAILED
status=0
python resources.py --flash fa2 || status=1
python measure.py --flash fa2 "$@" || status=1
exit $status
