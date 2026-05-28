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
#
# Two modes:
#   - DEFAULT (this file as-is): full run. Trains + held-out eval +
#     genome-wide prediction. ~5-15 min per task, ~10 GB RAM peak per task.
#   - EVAL ONLY: append `--eval-only` to the python invocation below for fast
#     experimentation (~30 sec per task, <2 GB RAM). Skips reading the large
#     9.2M-row feature-matrix TSV (features for the ~10K labeled rows are
#     already in training_set.parquet) and skips the genome-wide prediction.
#     Only writes eval/chrN_holdout.parquet.
#
# Submit with:   sbatch submit_loco.sbatch
# Adjust partition, time, memory, CPUs to match your cluster.
# ============================================================================

set -euo pipefail

# Activate conda environment. Adjust this path if your conda lives elsewhere.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate egnexus

CODE_DIR=/data1/deyk/berk/egnexus/code
mkdir -p /data1/deyk/berk/egnexus/logs

echo "=== chr${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date) ==="
python "${CODE_DIR}/loco_train_predict.py" \
    --chrm   "${SLURM_ARRAY_TASK_ID}" \
    --n-jobs "${SLURM_CPUS_PER_TASK}"
    # add `--eval-only` above for fast experimentation runs
echo "=== Done at $(date) ==="
