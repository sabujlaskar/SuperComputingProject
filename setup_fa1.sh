#!/bin/bash
# FlashAttention-1 environment.
# Run on a GPU node: bash setup_fa1.sh
module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
set -eu
cd "$SCRATCH/SuperComputingProject"
python -m venv venv_fa1
source venv_fa1/bin/activate
pip install --upgrade pip wheel
pip install -r requirements.txt
MAX_JOBS=4 pip install flash-attn==1.0.9 --no-build-isolation
