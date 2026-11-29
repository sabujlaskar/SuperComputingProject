#!/bin/bash
# FlashAttention-2 environment.
# Run on a GPU node: bash setup_fa2.sh
module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
set -eu
cd "$SCRATCH/SuperComputingProject"

python -m venv venv_fa2
source venv_fa2/bin/activate
pip install --upgrade pip wheel
pip install -r requirements.txt
MAX_JOBS=4 pip install flash-attn==2.5.6 --no-build-isolation
