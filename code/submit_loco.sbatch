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
# egNexus LOCO training - SLURM array job
#
# Edit the three variables below for your run, then submit with:
#     sbatch code/submit_loco.sbatch
#
# Each array task trains ONE chromosome's models and produces ONE chromosome's
# scores. All 22 tasks run independently and in parallel.
# =============================================================================

# --- EDIT THESE ---
RUN_DIR=runs/my_first_run                              # output dir for this run
FEAT=data/egNexus_cp_de_featureset.txt                 # path to feature matrix TSV
EVAL_ONLY=""                                           # set to "--eval-only" for fast experimentation (skips genome-wide prediction)
# --- END EDIT ---

# Conda activation - adjust this path if your conda lives elsewhere
source ~/miniconda3/etc/profile.d/conda.sh
conda activate egnexus

# Find this script's directory so we can locate the python script
CODE_DIR=$(dirname "$(realpath "$0")")
mkdir -p logs

echo "=== chr${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date) ==="
echo "Run dir:        $RUN_DIR"
echo "Feature matrix: $FEAT"
echo "Mode:           ${EVAL_ONLY:-full}"

python "$CODE_DIR/loco_train_predict.py" \
    --chrm    "$SLURM_ARRAY_TASK_ID" \
    --run-dir "$RUN_DIR" \
    --feat    "$FEAT" \
    --n-jobs  "$SLURM_CPUS_PER_TASK" \
    $EVAL_ONLY

echo "=== Done at $(date) ==="
