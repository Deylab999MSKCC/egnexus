# egNexus

XGBoost-based binary classifier for predicting whether an scE2G candidate
peak regulates a given gene, trained on CRISPRi-derived labels and evaluated
with leave-one-chromosome-out (LOCO) validation.

This is a self-contained pipeline: clone the repo, install the environment,
drop your feature matrix and label files into place, edit a few lines in the
SLURM submit script, and run. Multiple training runs and cross-evaluations
against different label sets are first-class — each run lives in its own
directory with full provenance.

---

## Table of contents

1. [What the pipeline does](#what-the-pipeline-does)
2. [Repo layout](#repo-layout)
3. [What gets created when you run](#what-gets-created-when-you-run)
4. [Setup](#setup)
5. [End-to-end walkthrough](#end-to-end-walkthrough)
6. [Cross-evaluation: multiple training runs, multiple label sets](#cross-evaluation-multiple-training-runs-multiple-label-sets)
7. [Bookkeeping: manifests](#bookkeeping-manifests)
8. [Pipeline steps in detail](#pipeline-steps-in-detail)
9. [How the model works](#how-the-model-works)
10. [Customizing the SLURM script](#customizing-the-slurm-script)
11. [Troubleshooting](#troubleshooting)

---

## What the pipeline does

You have:
1. A **feature matrix** (~9 million rows): every candidate (gene, peak) pair
   in the genome, with ~35 numeric features per row.
2. A **small set of labels** (~10K rows): subset of those pairs with known
   "yes regulates / no doesn't" from CRISPRi screens.

The pipeline:
1. Joins labels with features, runs hyperparameter tuning, and trains 110
   XGBoost models (22 chromosomes × 5 seeds) under strict leave-one-chromosome-out
   validation.
2. Produces a **genome-wide score table**: every (gene, peak) pair in the
   feature matrix gets a predicted probability.
3. Computes honest LOCO metrics (AUROC, AUPRC, Brier, calibration) against
   the training labels — and against any other label set you point it at.

---

## Repo layout

This is what you get from cloning the repo:

    egnexus/
    ├── README.md                       # this file
    ├── environment.yml                 # conda environment definition
    ├── code/                           # all pipeline scripts
    │   ├── _common.py                  # shared helpers (manifest, file copying)
    │   ├── prepare_training_data.py    # Step 1: join labels with features
    │   ├── hpo.py                      # Step 2: Optuna hyperparameter search
    │   ├── loco_train_predict.py       # Step 3: train + predict for one chromosome
    │   ├── aggregate_and_eval.py       # Step 4: aggregate + canonical eval
    │   ├── evaluate.py                 # Step 5: arbitrary cross-evaluation
    │   └── submit_loco.sbatch          # SLURM array submission
    ├── data/                           # YOU put your feature matrix here
    │   └── README.md
    ├── labels/                         # YOU put your pos/neg label files here
    │   └── README.md
    └── runs/                           # populated by the pipeline; one subdir per run
        └── README.md

Three things you provide:
- **`data/`** — feature matrix (the 9M-row TSV). Symlink or copy your file in.
- **`labels/`** — pos/neg trio files for the label sets you want to use.
- A few edits to **`code/submit_loco.sbatch`** to point at your run directory and feature matrix path.

---

## What gets created when you run

After running the pipeline on a training run named `train_A`, you'll have:

    runs/train_A/
    ├── manifest.json                       # every step, with timestamps and input file info
    ├── labels/                             # copies of the pos/neg files used for THIS run
    │   ├── pos.txt
    │   └── neg.txt
    ├── training_set.parquet                # ~10K labeled rows × features (Step 1)
    ├── best_params.json                    # tuned XGBoost hyperparameters (Step 2)
    ├── models/                             # 110 trained boosters (Step 3)
    │   ├── chr1/seed{1..5}.json
    │   ├── ...
    │   └── chr22/seed{1..5}.json
    ├── scores/                             # genome-wide predictions (Step 3, full mode)
    │   ├── chr{1..22}_predictions.parquet  # per-chromosome: trio + score_mean + score_std
    │   ├── egNexus_DE.chr{1..22}.txt       # per-chromosome TSV (trio + egNexus score)
    │   └── egnexus_scores.parquet          # all 22 chromosomes concatenated; the deliverable
    └── eval/                               # per-label-set evaluations
        ├── chr{1..22}_holdout.parquet      # per-chr LOCO held-out predictions
        ├── holdout_predictions.parquet     # concatenated; ~10K rows with label + score
        ├── feature_importance.csv          # averaged across all 110 models
        ├── canonical/                      # automatic eval vs training labels
        │   ├── manifest.json
        │   ├── overall_metrics.json        # AUROC, AUPRC, Brier on full pool
        │   ├── per_chromosome_metrics.json # same broken down by chromosome
        │   ├── calibration.png
        │   └── evaluation_table.parquet
        ├── against_B/                      # eval against another label set (from evaluate.py)
        │   ├── manifest.json
        │   ├── labels/                     # copies of B_pos.txt and B_neg.txt
        │   ├── overall_metrics.json
        │   └── ...
        └── against_C/
            └── ...

Every artifact is paired with provenance:
- The run dir's `manifest.json` records every Step (1–4) that touched it, with timestamps and input file paths/sizes/line counts.
- Each eval dir has its own `manifest.json` recording exactly which predictions file, pos file, and neg file went in.
- Pos/neg files are physically copied into `labels/` subdirectories so the run is reproducible even if you delete or move the originals.

---

## Setup

1. **Clone the repo and install the environment:**

   ```bash
   git clone <wherever-you-host-this> egnexus
   cd egnexus
   conda env create -f environment.yml
   conda activate egnexus
   ```

2. **Place your feature matrix** (the ~9M-row TSV) somewhere on disk. Either
   copy it into `data/` or leave it wherever it lives and pass its full path
   via the `--feat` argument.

3. **Place your label files** in `labels/`. Each label set is a pair of
   files (positives and negatives), one trio per line. Example:

   ```
   labels/
   ├── strict_pos.txt
   ├── strict_neg.txt
   ├── lenient_pos.txt
   └── lenient_neg.txt
   ```

   Trio format must match the `chrm_gene_peak` column of your feature matrix
   (typically `chr{N}_GENE_START_END`).

---

## End-to-end walkthrough

A complete run from raw inputs to evaluated outputs, training with one label
set and evaluating against three different label sets.

### Step 1 — Build the training set

Reads your label files and feature matrix, joins them, writes a small
parquet, and copies the labels into the run dir for tracking.

```bash
python code/prepare_training_data.py \
    --pos     labels/strict_pos.txt \
    --neg     labels/strict_neg.txt \
    --feat    data/egNexus_cp_de_featureset.txt \
    --run-dir runs/train_strict
```

After this, `runs/train_strict/` exists with `training_set.parquet`,
`labels/{pos,neg}.txt`, and `manifest.json` recording when and from what.

### Step 2 — Hyperparameter tuning

Optuna with 100 trials, 5-fold stratified CV, maximizing AUPRC.

```bash
python code/hpo.py --run-dir runs/train_strict
```

Writes `runs/train_strict/best_params.json` and appends to the manifest.
Takes ~30 minutes single-machine. To use more or fewer trials:
`--trials 50` (faster) or `--trials 200` (more thorough).

### Step 3 — LOCO training, genome-wide prediction

Edit `code/submit_loco.sbatch` and set the two lines near the top:

```bash
RUN_DIR=runs/train_strict
FEAT=data/egNexus_cp_de_featureset.txt
EVAL_ONLY=""
```

Then submit:

```bash
sbatch code/submit_loco.sbatch
```

22 array tasks launch — one per chromosome. Each trains 5 XGBoost models on
the other 21 chromosomes' labels, predicts on the held-out chromosome's
labels (for evaluation), and predicts on every row of the feature matrix
on that chromosome (for the genome-wide deliverable). ~10–15 minutes per
task, all in parallel.

**For fast experimentation only**, set `EVAL_ONLY="--eval-only"`. That
skips the genome-wide prediction step — only the LOCO held-out eval gets
written. Per-task runtime drops to ~30 seconds. But you can't cross-evaluate
against arbitrary external label sets afterward, because the genome-wide
scores are how that works.

### Step 4 — Aggregate and run the canonical eval

After all 22 array tasks complete:

```bash
python code/aggregate_and_eval.py --run-dir runs/train_strict
```

This concatenates per-chromosome outputs into:
- `scores/egnexus_scores.parquet` — the genome-wide deliverable (~9M rows × `[chrm_gene_peak, score_mean, score_std]`)
- `eval/holdout_predictions.parquet` — all ~10K labeled rows with their LOCO predictions

And runs the **canonical evaluation**: how well the model's LOCO held-out
predictions match the labels it was trained on. Outputs go to
`eval/canonical/` (overall metrics, per-chromosome metrics, calibration
plot). Also writes `eval/feature_importance.csv` averaged across all 110
boosters.

### Step 5 — Evaluate against other label sets

The canonical eval tells you how the model does against its own training
labels. To compare against any other label set, point `evaluate.py` at the
genome-wide scores plus the new (pos, neg) files:

```bash
# Same model, evaluated against the 'lenient' label set
python code/evaluate.py \
    --scores runs/train_strict/scores/egnexus_scores.parquet \
    --pos    labels/lenient_pos.txt \
    --neg    labels/lenient_neg.txt \
    --out    runs/train_strict/eval/against_lenient

# And against a third label set
python code/evaluate.py \
    --scores runs/train_strict/scores/egnexus_scores.parquet \
    --pos    labels/other_pos.txt \
    --neg    labels/other_neg.txt \
    --out    runs/train_strict/eval/against_other
```

Each produces a `manifest.json`, copies of the pos/neg files into
`labels/`, overall metrics, per-chromosome metrics, calibration plot, and
the merged evaluation table.

You can run as many evaluations as you want. They live side by side under
`eval/` and never interfere with each other.

---

## Cross-evaluation: multiple training runs, multiple label sets

If you want a full N × M matrix of `(training labels) × (evaluation
labels)`, the pattern is:

```bash
# Train one model per label set (each in its own run directory)
for X in strict lenient other; do
    python code/prepare_training_data.py \
        --pos     labels/${X}_pos.txt \
        --neg     labels/${X}_neg.txt \
        --feat    data/egNexus_cp_de_featureset.txt \
        --run-dir runs/train_${X}

    python code/hpo.py --run-dir runs/train_${X}

    # Edit submit_loco.sbatch RUN_DIR to runs/train_${X}, then sbatch
    sbatch code/submit_loco.sbatch
    # ... wait for SLURM array to complete ...

    python code/aggregate_and_eval.py --run-dir runs/train_${X}
done

# Then cross-evaluate every model against every label set
for TRAIN in strict lenient other; do
    for EVAL in strict lenient other; do
        # Skip the canonical (already computed in Step 4)
        [ "$TRAIN" = "$EVAL" ] && continue
        python code/evaluate.py \
            --scores runs/train_${TRAIN}/scores/egnexus_scores.parquet \
            --pos    labels/${EVAL}_pos.txt \
            --neg    labels/${EVAL}_neg.txt \
            --out    runs/train_${TRAIN}/eval/against_${EVAL}
    done
done
```

Now to build the metric matrix in pandas:

```python
import json
from pathlib import Path
import pandas as pd

rows = []
for run in Path("runs").iterdir():
    if not run.is_dir(): continue
    for eval_dir in (run / "eval").iterdir():
        m = eval_dir / "overall_metrics.json"
        if not m.exists(): continue
        with open(m) as f: metrics = json.load(f)
        rows.append({
            "train": run.name,
            "eval":  eval_dir.name,
            "AUROC": metrics["AUROC"],
            "AUPRC": metrics["AUPRC"],
            "n":     metrics["n_total"],
        })

matrix = pd.DataFrame(rows).pivot(index="train", columns="eval", values="AUPRC")
print(matrix)
```

---

## Bookkeeping: manifests

Every artifact in this pipeline is traceable back to its inputs.

**Per training run** (`runs/<run>/manifest.json`):

```json
{
  "run_dir": "/abs/path/to/runs/train_strict",
  "created_at": "2026-05-28T18:00:00+00:00",
  "steps": [
    {
      "step": "prepare_training_data",
      "timestamp": "2026-05-28T18:00:01+00:00",
      "inputs": {
        "pos":  {"original_path": "/abs/.../strict_pos.txt", "size_bytes": 41203, "line_count": 1760},
        "neg":  {"original_path": "/abs/.../strict_neg.txt", "size_bytes": 191450, "line_count": 8080},
        "feat": {"original_path": "/abs/.../egNexus_cp_de_featureset.txt", "size_bytes": 1500000000, "line_count": 9227988}
      },
      "outputs": {"training_set": "training_set.parquet", "labels_dir": "labels/"},
      "stats": {"n_pos": 1760, "n_neg": 8080, "n_features": 35, ...}
    },
    {"step": "hpo", "best_score": 0.61, "best_params": {...}, ...},
    {"step": "loco_train_predict", "chromosome": 1, "mode": "full", ...},
    ... (one entry per chromosome)
    {"step": "aggregate_and_eval", ...}
  ]
}
```

**Per evaluation** (`runs/<run>/eval/<eval-name>/manifest.json`):

```json
{
  "evaluation_dir": "/abs/path/.../eval/against_lenient",
  "created_at": "2026-05-28T19:30:00+00:00",
  "inputs": {
    "scores": {"original_path": ".../egnexus_scores.parquet", "size_bytes": ..., "line_count": null},
    "pos":    {"original_path": "/abs/.../lenient_pos.txt", ...},
    "neg":    {"original_path": "/abs/.../lenient_neg.txt", ...},
    "score_column": "score_mean"
  },
  "overall_metrics": {"AUROC": 0.83, "AUPRC": 0.55, "Brier": 0.12, "n_total": 9421, "n_pos": 1654, ...}
}
```

So at any time you can answer: "what produced this number, and from what
inputs?" by reading the manifest.

---

## Pipeline steps in detail

### How evaluation works (no leakage)

For each chromosome N from 1 to 22, one training round happens:

1. **Training data** = labeled rows where `chr != N` (~9,500 rows from the other 21 chromosomes).
2. **Held-out test data** = labeled rows where `chr == N` (~500 rows from this chromosome).
3. Train the 5-seed XGBoost ensemble on the training data only.
4. Predict on the held-out test data.
5. Save those predictions (we have the true labels; metrics come later).

After 22 rounds, every labeled row gets a prediction from a model that did
not see it. That's why there's no leakage: the chromosome model predicting
on chr5 labels was trained on chrs 1, 2, 3, 4, 6, 7, ..., 22 — it never
saw any chr5 labels.

Pooled predictions go into `eval/canonical/`. Per-chromosome metrics come
out of the same pool, broken down by chromosome.

### Genome-wide scoring vs evaluation

Two independent outputs from the same trained models:

- **Evaluation** — predictions on the small set of labeled held-out rows
  (~500 per chromosome). Used for AUROC, AUPRC, etc.
- **Genome-wide scoring** — predictions on **all** rows of the feature
  matrix (~400K per chromosome). The deliverable: every candidate gets
  a score, including the millions without labels.

Both come from the same model. For chromosome N, the model trained on
chr ≠ N predicts on (a) labeled chr N rows → eval, and (b) every chr N row
in the feature matrix → deliverable.

### Why LOCO at all (vs random splits)

Random train/test splits on this data look much more optimistic than they
should. Pairs on the same chromosome share regional context (accessibility
patterns, distance distributions, regulatory neighborhood). If you randomly
split labels, the test set ends up sharing chromosome with rows the model
saw, and the model gets credit for context it picked up during training.
LOCO eliminates this — the test chromosome is fully unseen.

### 5-seed ensemble

For each chromosome's training round, 5 XGBoost models are trained with
`random_state = 1, 2, 3, 4, 5`. They differ slightly because XGBoost's
`subsample` and `colsample_bytree` parameters introduce stochasticity.
Their predictions are averaged for the final score; the standard deviation
across them is also reported as `score_std` — a useful confidence proxy.

This is nearly free in walltime (training one chromosome's 5 seeds takes
~30 seconds total) and gives more stable predictions on the ~10K-row
dataset than a single model would.

---

## How the model works

**Algorithm:** XGBoost gradient-boosted trees, binary classifier, `binary:logistic` objective.

**Features:** All 35 numeric columns of the feature matrix are used as-is.
No additional preprocessing, scaling, or imputation — XGBoost handles
missing values and zero entries natively.

**Hyperparameter search space** (Optuna TPE, 100 trials by default):

| Parameter | Range | Type |
|---|---|---|
| `learning_rate` | [0.01, 0.3] | log-uniform |
| `max_depth` | [3, 10] | int |
| `n_estimators` | [50, 500] | int |
| `min_child_weight` | [1, 15] | int |
| `gamma` | [0, 5] | float |
| `subsample` | [0.5, 1.0] | float |
| `colsample_bytree` | [0.5, 1.0] | float |
| `reg_alpha` | [1e-8, 10] | log-uniform |
| `reg_lambda` | [1e-8, 10] | log-uniform |
| `scale_pos_weight` | [1.0, 5.0] | float |

Fixed: `objective="binary:logistic"`, `eval_metric="aucpr"`, `tree_method="hist"`.

**HPO uses random 5-fold stratified CV on training labels** — that's just
for choosing hyperparameters, not for final evaluation. Final evaluation is
done with LOCO.

---

## Customizing the SLURM script

`code/submit_loco.sbatch` is intentionally simple. The three lines you edit:

```bash
RUN_DIR=runs/my_first_run                       # output dir for this run
FEAT=data/egNexus_cp_de_featureset.txt          # feature matrix path
EVAL_ONLY=""                                    # or "--eval-only" for fast experimentation
```

You may also need to adjust:
- **`#SBATCH --partition=cpu`** — your cluster's partition name
- **`#SBATCH --time=02:00:00`** — bump up if your cluster is slow
- **`#SBATCH --mem=16G`** — full mode uses ~10 GB peak; eval-only uses < 2 GB
- **`#SBATCH --cpus-per-task=4`** — also gets passed as XGBoost's thread count
- **`source ~/miniconda3/etc/profile.d/conda.sh`** — adjust to wherever your conda installation lives

Everything else is generic.

---

## Troubleshooting

### Step 1 reports "label rows did not find a match in FEAT"
Some trios in your label files aren't present as rows in the feature
matrix. The merge drops them silently with a count warning. Check that the
trio format in your label files matches the `chrm_gene_peak` column in the
feature matrix exactly: `chr{N}_GENE_START_END` with underscore separators.
A different separator, a different gene name, or a typo will silently
fail to join.

### `evaluate.py` reports "0 label rows matched the predictions file"
Same root cause as above. Print the first few rows of each file and check
the trio format matches.

### `evaluate.py` fails with "No score column found"
The predictions parquet doesn't have any of the expected score column
names (`score_mean`, `egNexus`, `score`). Pass the correct name with
`--score-col`.

### Canonical eval is missing after Step 4
This needs `eval/chr{1..22}_holdout.parquet` — i.e., Step 3 must have
completed for all 22 chromosomes. Check the SLURM logs for failed array
tasks. Use `sacct -j <job_id>` to see which array indices failed.

### Cross-evaluation against external labels gives few matched rows
External label sets only match rows that are also in your feature matrix.
If you're seeing many warnings, your label set has trios not covered by
the feature matrix (likely from a different annotation/coordinate system).

### "Out of memory" during Step 3 full mode
The feature matrix load is the heavy part — ~4 GB peak in pandas. Bump
SLURM `--mem` to 32G if your cluster's machines are tight.
