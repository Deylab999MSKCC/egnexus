#!/bin/bash
#SBATCH --job-name=egnexus_loco
#SBATCH --partition=cpu
#SBATCH --array=1-22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/data1/deyk/berk/egnexus/logs/loco_chr%a_%j.out
#SBATCH --error=/data1/deyk/berk/egnexus/logs/loco_chr%a_%j.err

# ============================================================================
# SLURM array job: trains one chromosome per array task (1..22).
# Submit with:   sbatch submit_loco.sbatch
#
# Adjust the partition, time, memory, and CPU counts to match iris' setup.
# `--cpus-per-task` is also passed to XGBoost as the thread count.
# ============================================================================

set -euo pipefail

# Activate conda environment. Adjust this path if your conda lives elsewhere.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate egnexus

CODE_DIR=/data1/deyk/berk/egnexus/code
mkdir -p /data1/deyk/berk/egnexus/logs

echo "=== chr${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date) ==="
python "${CODE_DIR}/loco_train_predict.py" \
    --chrm  "${SLURM_ARRAY_TASK_ID}" \
    --n-jobs "${SLURM_CPUS_PER_TASK}"
echo "=== Done at $(date) ==="
