#!/bin/bash

#BSUB -q gpuv100
#BSUB -J moljepa_extract
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 0:40
#BSUB -o moljepa/logs/extract_%J.out
#BSUB -e moljepa/logs/extract_%J.err

set -euo pipefail

cd "${LS_SUBCWD:?Submit from the project directory}"

source .venv-moljepa/bin/activate

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

BATCH_SIZE="${BATCH_SIZE:-64}"

nvidia-smi

python -u moljepa/extract_embeddings.py \
    --data data \
    --batch-size "$BATCH_SIZE"
