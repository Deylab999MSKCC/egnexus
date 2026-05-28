# egNexus

XGBoost-based binary classifier for predicting whether an scE2G candidate
peak regulates a given gene, trained on CRISPRi-derived labels and evaluated
with leave-one-chromosome-out (LOCO) validation.

**How you use it:** write a small YAML config with the paths to your feature
matrix and label files. Pass that config to each pipeline step. Done.
Switching experiments = swapping in a different config. Evaluating against
new label sets = writing a second config that lists them.

---

## Table of contents

1. [What the pipeline does](#what-the-pipeline-does)
2. [Repo layout](#repo-layout)
3. [What gets created when you run](#what-gets-created-when-you-run)
4. [Setup](#setup)
5. [End-to-end walkthrough](#end-to-end-walkthrough)
6. [Cross-evaluation: one model, many label sets](#cross-evaluation-one-model-many-label-sets)
7. [Multiple training runs](#multiple-training-runs)
8. [Bookkeeping: manifests and provenance](#bookkeeping-manifests-and-provenance)
9. [Pipeline details](#pipeline-details)
10. [How the model works](#how-the-model-works)
11. [Customizing the SLURM script](#customizing-the-slurm-script)
12. [Troubleshooting](#troubleshooting)

---

## What the pipeline does

You have:
1. A **feature matrix** (~9M rows): every candidate (gene, peak) pair in
   the genome, with ~35 numeric features per row.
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

After cloning, you get:

    egnexus/
    ├── README.md                       # this file
    ├── environment.yml                 # conda environment definition
    ├── code/                           # all pipeline scripts
    │   ├── _common.py                  # shared helpers
    │   ├── prepare_training_data.py    # Step 1
    │   ├── hpo.py                      # Step 2
    │   ├── loco_train_predict.py       # Step 3 (one chromosome)
    │   ├── aggregate_and_eval.py       # Step 4
    │   ├── evaluate.py                 # Step 5 (custom evals)
    │   └── submit_loco.sbatch          # SLURM submission
    ├── configs/                        # YAML configs go here
    │   ├── README.md
    │   ├── train_example.yaml          # training config template
    │   └── eval_example.yaml           # evaluation config template
    ├── data/                           # YOU put your feature matrix here
    │   └── README.md
    ├── labels/                         # YOU put your pos/neg label files here
    │   └── README.md
    └── runs/                           # populated by the pipeline; one subdir per run
        └── README.md

Three things you provide:
- **`data/`** — feature matrix. Copy or symlink your TSV here.
- **`labels/`** — pos/neg trio files for the label sets you care about.
- **`configs/<your_config>.yaml`** — a copy of `train_example.yaml` with your paths filled in.

---

## What gets created when you run

For one training run `configs/train_strict.yaml` (with `run_name: train_strict`):

    runs/train_strict/
    ├── manifest.json                       # every step, with timestamps and input file info
    ├── config.yaml                         # copy of the training config used
    ├── labels/                             # copies of the pos/neg used to train
    │   ├── pos.txt
    │   └── neg.txt
    ├── training_set.parquet                # ~10K labeled rows × features (Step 1)
    ├── best_params.json                    # tuned hyperparameters (Step 2)
    ├── models/                             # 110 trained boosters (Step 3)
    │   ├── chr1/seed{1..5}.json ... chr22/seed{1..5}.json
    ├── scores/                             # genome-wide predictions (Step 3 + 4)
    │   ├── chr{1..22}_predictions.parquet
    │   ├── egNexus_DE.chr{1..22}.txt       # per-chromosome TSV format
    │   └── egnexus_scores.parquet          # all 22 chromosomes; the deliverable
    └── eval/                               # per-label-set evaluations
        ├── chr{1..22}_holdout.parquet      # per-chr LOCO held-out predictions
        ├── holdout_predictions.parquet     # concatenated
        ├── feature_importance.csv
        ├── summary.json                    # written by evaluate.py batch mode
        ├── canonical/                      # automatic: model vs its own training labels
        │   ├── overall_metrics.json
        │   ├── per_chromosome_metrics.json
        │   ├── calibration.png
        │   └── evaluation_table.parquet
        ├── lenient/                        # eval vs an alternative label set
        │   ├── manifest.json
        │   ├── labels/{pos,neg}.txt        # copies of the labels used for THIS eval
        │   ├── overall_metrics.json
        │   ├── per_chromosome_metrics.json
        │   ├── calibration.png
        │   └── evaluation_table.parquet
        └── other/
            └── ...

Every artifact comes paired with provenance:
- `manifest.json` (at the run level) records every step that touched the run.
- `config.yaml` is the exact config that produced the run.
- Each eval subdirectory has its own `manifest.json` and copies of the label files used.
- Originals can move or disappear; reproducibility stays intact.

---

## Setup

1. **Clone and install the environment:**

   ```bash
   git clone <wherever-you-host-this> egnexus
   cd egnexus
   conda env create -f environment.yml
   conda activate egnexus
   ```

2. **Put your feature matrix in `data/`** (or symlink it):

   ```bash
   ln -s /absolute/path/to/feature_matrix.txt data/egNexus_cp_de_featureset.txt
   ```

3. **Put your label files in `labels/`** (one trio per line, no header,
   trios formatted as `chr{N}_GENE_START_END`):

   ```bash
   cp /some/path/strict_pos.txt labels/
   cp /some/path/strict_neg.txt labels/
   # add as many label sets as you want
   ```

4. **Make a training config** by copying the template and editing it:

   ```bash
   cp configs/train_example.yaml configs/train_strict.yaml
   # edit configs/train_strict.yaml:
   #   run_name: train_strict
   #   feat: data/egNexus_cp_de_featureset.txt
   #   pos:  labels/strict_pos.txt
   #   neg:  labels/strict_neg.txt
   ```

   That's it. Every script reads from this one file.

---

## End-to-end walkthrough

```bash
CONFIG=configs/train_strict.yaml

# Step 1 — Build the training set (joins labels with features)
python code/prepare_training_data.py --config $CONFIG

# Step 2 — Hyperparameter tuning (~30 min)
python code/hpo.py --config $CONFIG

# Step 3 — LOCO training, parallel on SLURM (~10-15 min wall clock)
sbatch code/submit_loco.sbatch $CONFIG
# (for fast experimentation, add --eval-only:
#  sbatch code/submit_loco.sbatch $CONFIG --eval-only)

# wait for the 22 array tasks to finish, then:

# Step 4 — Aggregate per-chromosome outputs, run canonical eval
python code/aggregate_and_eval.py --config $CONFIG
```

After Step 4 you have:
- `runs/train_strict/scores/egnexus_scores.parquet` — genome-wide predictions
- `runs/train_strict/eval/canonical/` — metrics for the model vs its own training labels
- `runs/train_strict/eval/feature_importance.csv`

To evaluate against *other* label sets, see the next section.

---

## Cross-evaluation: one model, many label sets

You trained a model on `strict` labels. You want to know how it performs
against several alternative label sets you've built. Write one eval config:

```yaml
# configs/eval_strict_compare.yaml
train_run: train_strict
label_sets:
  - name: strict_self          # evaluate against the same labels used to train
    pos: labels/strict_pos.txt
    neg: labels/strict_neg.txt
  - name: lenient
    pos: labels/lenient_pos.txt
    neg: labels/lenient_neg.txt
  - name: high_conf
    pos: labels/high_conf_pos.txt
    neg: labels/high_conf_neg.txt
```

Run all the evaluations at once:

```bash
python code/evaluate.py --config configs/eval_strict_compare.yaml
```

For each entry under `label_sets`, this produces
`runs/train_strict/eval/<name>/` with overall + per-chromosome metrics,
calibration plot, evaluation table, copies of the label files, and a
manifest. It also writes `runs/train_strict/eval/summary.json` with all
results in one place, plus prints a summary table to the terminal:

    ========= Summary: train_strict vs N label sets =========
    eval set               AUROC   AUPRC   Brier        n
    strict_self           0.8421  0.5234  0.0982    9,840
    lenient               0.8103  0.4567  0.1102   12,341
    high_conf             0.9012  0.7891  0.0654    3,209

**One-off evaluation without a config:**

If you just want a single eval (no config), evaluate.py also takes explicit
CLI args:

```bash
python code/evaluate.py \
    --scores runs/train_strict/scores/egnexus_scores.parquet \
    --pos    labels/lenient_pos.txt \
    --neg    labels/lenient_neg.txt \
    --out    runs/train_strict/eval/lenient
```

**Constraint:** for cross-eval against external labels, the training run
must have been Step-3-trained in **full mode** (not `--eval-only`), because
genome-wide scores are how cross-eval works. Eval-only mode only stores
predictions for the training labels themselves.

---

## Multiple training runs

If you want models trained from N different label sets, repeat the
training workflow with N different training configs:

```bash
for X in strict lenient custom; do
    python code/prepare_training_data.py --config configs/train_${X}.yaml
    python code/hpo.py                   --config configs/train_${X}.yaml
    sbatch code/submit_loco.sbatch        configs/train_${X}.yaml
done
# ... wait for all SLURM arrays to finish ...
for X in strict lenient custom; do
    python code/aggregate_and_eval.py    --config configs/train_${X}.yaml
done
```

Each run lives in its own `runs/<run_name>/` directory and doesn't conflict
with the others. Then for each run, run cross-evaluation via an eval config
(or several).

To assemble a full N × M comparison matrix (each model evaluated against
every label set), one eval config per training run does it:

```bash
for X in strict lenient custom; do
    # configs/eval_${X}.yaml has train_run: train_${X} and the same label_sets list
    python code/evaluate.py --config configs/eval_${X}.yaml
done
```

To pull all metrics into one DataFrame:

```python
import json
from pathlib import Path
import pandas as pd

rows = []
for run in Path("runs").iterdir():
    summary_file = run / "eval" / "summary.json"
    if not summary_file.exists():
        continue
    with open(summary_file) as f:
        s = json.load(f)
    for ev in s["evaluations"]:
        if "error" in ev: continue
        rows.append({"train": s["train_run"], "eval": ev["name"], **ev})

matrix = pd.DataFrame(rows).pivot(index="train", columns="eval", values="AUPRC")
print(matrix)
```

---

## Bookkeeping: manifests and provenance

Every artifact in this pipeline is traceable back to its inputs.

**Per training run** (`runs/<run>/manifest.json`):

```json
{
  "run_dir": "/abs/path/to/runs/train_strict",
  "created_at": "2026-05-28T18:00:00+00:00",
  "steps": [
    {
      "step": "prepare_training_data",
      "timestamp": "...",
      "config_path": "/abs/path/to/configs/train_strict.yaml",
      "inputs": {
        "pos":  {"original_path": "...", "size_bytes": 41203, "line_count": 1760},
        "neg":  {"original_path": "...", "size_bytes": 191450, "line_count": 8080},
        "feat": {"original_path": "...", "size_bytes": 1500000000, "line_count": 9227988}
      },
      "outputs": {"training_set": "training_set.parquet", "labels_dir": "labels/", "config": "config.yaml"},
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
  "evaluation_dir": "...",
  "created_at": "...",
  "inputs": {
    "scores": {"original_path": "...", "size_bytes": ...},
    "pos":    {"original_path": "...", "size_bytes": ..., "line_count": ...},
    "neg":    {"original_path": "...", "size_bytes": ..., "line_count": ...},
    "score_column": "score_mean"
  },
  "overall_metrics": {"AUROC": 0.83, "AUPRC": 0.55, "Brier": 0.12, ...}
}
```

Also: the original config is copied into `runs/<run>/config.yaml` and the
pos/neg files into `runs/<run>/labels/` and `runs/<run>/eval/<name>/labels/`.
You can delete the originals from `data/` or `labels/` and the runs still
reproduce.

---

## Pipeline details

### How LOCO evaluation works (no leakage)

For each chromosome N from 1 to 22, one training round happens:

1. **Training data** = labeled rows where `chr != N` (~9,500 rows from the other 21 chromosomes).
2. **Held-out test data** = labeled rows where `chr == N` (~500 rows from this chromosome).
3. Train the 5-seed XGBoost ensemble on the training data only.
4. Predict on the held-out test data.
5. Save those predictions.

After 22 rounds, every labeled row has been held out exactly once — when
*its own* chromosome was the held-out one. So every labeled row gets a
prediction from a model that did not see it during training. That's why
there's no leakage.

After all 22 rounds the held-out predictions are pooled into one big table.
AUROC, AUPRC, Brier are computed on that pooled table.

### Genome-wide scoring vs evaluation

Two independent outputs from the same trained models:

- **Evaluation** — predictions on the small set of labeled held-out rows. Used for metrics.
- **Genome-wide scoring** — predictions on every row of the feature matrix. The deliverable.

For chromosome N, the model trained on chr ≠ N predicts on (a) labeled chr
N rows → eval, and (b) every chr N row in the feature matrix → deliverable.

### Why LOCO at all (vs random splits)

Random train/test splits look more optimistic than they should. Pairs on
the same chromosome share regional context. If you randomly split labels,
the test set ends up sharing chromosome with rows the model saw, and the
model gets credit for context it picked up during training. LOCO eliminates
this — the test chromosome is fully unseen.

### 5-seed ensemble

For each chromosome's training round, 5 XGBoost models are trained with
`random_state = 1, 2, 3, 4, 5`. They differ because XGBoost's `subsample`
and `colsample_bytree` introduce stochasticity. Predictions are averaged
for the final score; the std across them is `score_std`, a useful
confidence proxy.

---

## How the model works

**Algorithm:** XGBoost gradient-boosted trees, binary classifier, `binary:logistic` objective.

**Features:** All 35 columns of the feature matrix are used as-is. XGBoost
handles zero and missing values natively.

**Hyperparameter search space** (Optuna TPE, 100 trials default):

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

**HPO uses random 5-fold stratified CV** on training labels — that's just
for hyperparameter selection. Final evaluation uses LOCO.

---

## Customizing the SLURM script

`code/submit_loco.sbatch` is intentionally simple. It takes the config path
as a positional argument:

```bash
sbatch code/submit_loco.sbatch configs/train_strict.yaml
sbatch code/submit_loco.sbatch configs/train_strict.yaml --eval-only
```

You may need to adjust the SBATCH directives at the top:
- `#SBATCH --partition=cpu` — your cluster's partition name
- `#SBATCH --time=02:00:00` — bump up if your cluster is slow
- `#SBATCH --mem=16G` — full mode uses ~10 GB peak; eval-only uses < 2 GB
- `#SBATCH --cpus-per-task=4` — also passed as XGBoost's thread count
- `source ~/miniconda3/etc/profile.d/conda.sh` — adjust if conda lives elsewhere

---

## Troubleshooting

### Step 1 reports "label rows did not find a match in FEAT"
Some label trios aren't present as rows in the feature matrix. Verify the
trio format in your label files matches the `chrm_gene_peak` column
exactly: `chr{N}_GENE_START_END` with underscore separators.

### `evaluate.py` reports "0 label rows matched the predictions file"
Same root cause. Print the first few rows of both files and check the trio
format.

### Cross-evaluation fails: "egnexus_scores.parquet not found"
The named training run was either not trained, or was trained only with
`--eval-only`, which skips genome-wide prediction. Re-run Step 3 in full
mode (no `--eval-only` flag) to enable cross-evaluation.

### Out of memory during Step 3 full mode
The feature matrix load is the heavy part (~4 GB peak in pandas). Bump
SLURM `--mem=32G` for tight clusters.

### Canonical eval is missing after Step 4
Step 3 must have completed for all 22 chromosomes. Use `sacct -j <job_id>`
to see which array tasks failed.
