#!/bin/bash
# Build the patched FlashAttention-2 (Step 4) in its own environment. Compiles from source:
# run it in an interactive session with 16 CPUs and 64 GB; it takes a long time.
module load GCCcore/11.3.0 Python/3.10.4 GCC/11.3.0 CUDA/11.8.0 WebProxy
set -eu
cd "$SCRATCH/SuperComputingProject"

python -m venv venv_fa2_tiles
source venv_fa2_tiles/bin/activate
pip install --upgrade pip wheel
pip install -r requirements.txt

mkdir -p "$SCRATCH/tmp"
export TMPDIR="$SCRATCH/tmp"
SRC=$(mktemp -d "$SCRATCH/fa2_tiles_src.XXXXXX")   # outside the project folder
pip download flash-attn==2.5.6 --no-deps --no-binary flash-attn --no-build-isolation -d "$SRC"
tar -xzf "$SRC"/flash_attn-2.5.6.tar.gz -C "$SRC"
python patch_flash_attn.py "$SRC/flash_attn-2.5.6"

FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-4} pip install "$SRC/flash_attn-2.5.6" --no-build-isolation
echo "Built from $SRC"
