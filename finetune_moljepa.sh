#!/bin/bash
#BSUB -q c02516
#BSUB -J moljepa_finetune
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 02:00
#BSUB -o outputs/moljepa_%J.out
#BSUB -e outputs/moljepa_%J.err
set -euo pipefail

MODEL="${MODEL:-mol_jepa}"
TASK="${TASK:-regression}"
OVERRIDES="${OVERRIDES:-}"

cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/02456}/bin/activate"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

nvidia-smi
python -u finetune_moljepa.py model="$MODEL" task="$TASK" device=cuda evaluate_test=false $OVERRIDES
