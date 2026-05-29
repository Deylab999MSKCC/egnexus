#!/bin/bash
#SBATCH --job-name=egnexus_loco
#SBATCH --partition=cpu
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

# SLURM copies the sbatch script to a staging directory and runs it from
# there — so $0 inside the script points at the staged copy, not the
# original. Switch back to the submit directory so relative paths
# (configs/..., code/..., labels/..., data/...) resolve as the user expects.
cd "$SLURM_SUBMIT_DIR"

CONFIG="${1:-}"
EXTRA_ARGS="${@:2}"
if [ -z "$CONFIG" ]; then
    echo "Usage: sbatch $0 <path/to/config.yaml> [--eval-only]" >&2
    exit 1
fi

# Conda activation — adjust this path if your conda lives elsewhere
source ~/miniconda3/etc/profile.d/conda.sh
conda activate egnexus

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
