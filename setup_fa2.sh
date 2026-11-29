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
# Build in scratch: flash-attn 2.5.6 fails if the temp and pip cache folders are on different filesystems
mkdir -p "$SCRATCH/tmp"
export TMPDIR="$SCRATCH/tmp"
MAX_JOBS=2 pip install flash-attn==2.5.6 --no-build-isolation
