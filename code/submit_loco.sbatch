#!/bin/bash
#SBATCH --job-name=egnexus_loco
#SBATCH --partition=preemptable
#SBATCH --array=1-22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/loco_chr%a_%j.out
#SBATCH --error=logs/loco_chr%a_%j.err

# =============================================================================
# egNexus LOCO training — SLURM array job (one task per chromosome).
#
# Submit from the repo root with the config path as a positional argument:
#     cd /path/to/egnexus
#     sbatch code/submit_loco.sbatch configs/train_strict.yaml
#
# For fast experimentation (skip the 9M-row feature matrix load + genome-wide
# scoring), also pass --eval-only:
#     sbatch code/submit_loco.sbatch configs/train_strict.yaml --eval-only
# =============================================================================

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

CONFIG="${1:-}"
EXTRA_ARGS="${@:2}"
if [ -z "$CONFIG" ]; then
    echo "Usage: sbatch $0 <path/to/config.yaml> [--eval-only]" >&2
    exit 1
fi

# Conda activation — adjust this path if your conda lives elsewhere
# ie source ~/miniconda3/etc/profile.d/conda.sh

source ~/miniforge3/etc/profile.d/conda.sh
conda activate egnexus

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "=== chr${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date) ==="
echo "Submit dir: $SLURM_SUBMIT_DIR"
echo "Working dir: $(pwd)"
echo "Config:     $CONFIG"
echo "Extra:      $EXTRA_ARGS"

python code/loco_train_predict.py \
    --config "$CONFIG" \
    --chrm   "$SLURM_ARRAY_TASK_ID" \
    --n-jobs "$SLURM_CPUS_PER_TASK" \
    $EXTRA_ARGS

echo "=== Done at $(date) ==="
