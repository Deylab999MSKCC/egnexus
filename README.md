# egNexus Python Pipeline

An XGBoost-based binary classifier for predicting whether an scE2G candidate
peak regulates a given gene, trained on CRISPRi-derived labels.

This README documents **every choice** the pipeline makes, why, and how to
change it. Read top to bottom before running, or jump to the relevant section.

---

## Table of contents

1. [Overview](#overview)
2. [Data](#data)
3. [Quick start](#quick-start)
4. [Pipeline steps](#pipeline-steps)
   - [Step 1 — Prepare training data](#step-1--prepare-training-data)
   - [Step 2 — Hyperparameter optimization](#step-2--hyperparameter-optimization)
   - [Step 3 — LOCO training + prediction](#step-3--loco-training--prediction)
   - [Step 4 — Aggregate & evaluate](#step-4--aggregate--evaluate)
5. [What the model is](#what-the-model-is)
6. [Output formats](#output-formats)
7. [How to change things](#how-to-change-things)
   - [Running experiments with different label sets](#running-experiments-with-different-label-sets)
8. [Troubleshooting](#troubleshooting)

---

## Overview

**Task.** Binary classification: for each candidate (gene, scE2G peak) pair,
predict the probability that the peak regulates the gene.

**Data.** ~9.2M candidate (gene, peak) pairs from scE2G, each with 35 features.
A small subset (~10K) has CRISPRi-derived labels.

**Approach.**
- **Hyperparameter tuning** via Optuna (100 trials, 5-fold stratified CV, AUPRC).
- **Training** via leave-one-chromosome-out (LOCO) across 22 autosomes.
- **Ensemble** of 5 XGBoost models per fold with different random seeds;
  predictions are averaged for the final score, std reported as confidence.
- **Output** is per-(gene, peak) probability scores for every candidate in the
  feature matrix, in two formats: a TSV per chromosome and a consolidated
  parquet.

### How evaluation works (no leakage)

For each chromosome N from 1 to 22, one round happens:

1. **Training data** = labeled rows where `chr ≠ N` (all other 21 chromosomes' labels).
2. **Held-out test data** = labeled rows where `chr == N` (this chromosome's labels).
3. Train the 5-seed XGBoost ensemble on the **training data only**.
4. Predict on the held-out test data.
5. Save those held-out predictions (we have the true labels; metrics are computed in Step 4).

We do this 22 times. Every labeled row ends up in the held-out test set
**exactly once** — when its own chromosome is the one being held out. So every
labeled row gets a prediction from a model that did not see it during training.
That's why there's no leakage: when the model predicts on chr5 labels, it was
trained on chrs 1,2,3,4,6,7,...,22 — never on chr5.

After all 22 rounds, the held-out predictions are pooled into one big table
(~10K rows). AUROC, AUPRC, etc. are computed on that pooled table. Per-chromosome
metrics are computed separately for each chromosome's held-out batch.

### Genome-wide scoring vs evaluation

These are two **independent** outputs produced by the same trained models:

- **Evaluation**: predictions on the small set of *labeled* held-out rows
  (~500 per chromosome, ~10K total). Used to compute AUROC, AUPRC, etc.
- **Genome-wide scores**: predictions on **all** rows of the feature matrix
  (~9.2M total, ~400K per chromosome). Used as the final deliverable — every
  candidate (gene, peak) pair gets a score, including the millions without
  labels.

Both come from the same model: for chromosome N, the model trained on chr ≠ N
predicts on (a) the labeled chr N rows → eval, and (b) every chr N row in the
feature matrix → deliverable.

During experimentation (trying label sets, HPO settings), you usually only
need the eval. Run Step 3 with `--eval-only` to skip the slow genome-wide
prediction. Once you're happy with the setup, run Step 3 again without the
flag to produce the genome-wide deliverable.

### Why LOCO at all (vs random splits)

Each (gene, peak) pair on the same chromosome shares regional context —
accessibility patterns, regulatory motifs, distance distributions. If we used
random train/test splits, two examples from the same chromosome could end up
in different splits, and the model could exploit chromosome-specific patterns
it picked up during training when evaluated on the test side. That inflates
apparent performance. LOCO eliminates this by guaranteeing the test chromosome
is genuinely unseen.

---

## Data

### Inputs

| File | Path (default) | Description |
| --- | --- | --- |
| Feature matrix | `/data1/deyk/fabiha/copied/20241009_renhe_multiome/DE48h_e2g_results/de/features/egNexus_cp_de_featureset.txt` | 9,227,987 rows × 35 features. First column = `chrm_gene_peak` identifier. |
| POS labels | `/data1/deyk/berk/egnexus/pos.txt` (default) | Positive trios, one per line, no header. |
| NEG labels | `/data1/deyk/berk/egnexus/neg.txt` (default) | Negative trios, one per line, no header. |

The pipeline is intentionally agnostic about which label files you use — point
`--pos` and `--neg` at any pair of trio files and the rest of the pipeline
flows from there. You can swap label sets freely between runs to compare how
different positive/negative definitions affect the model. See
[Running experiments with different label sets](#running-experiments-with-different-label-sets)
for the workflow.

Within a single run, the script allows POS and NEG to overlap. If a trio
appears in both files, the training set ends up with two rows for it — one
labeled 1, one labeled 0, both with identical features. The pipeline does not
deduplicate or assert against this.

### Feature columns

The 35 features in the matrix:

| Group | Columns |
| --- | --- |
| Distance / base scores | `distance`, `normalized_atac_prom`, `ABC.Score`, `ABC.Score.Numerator`, `numCandidateEnhGene`, `sumNearbyEnhancers`, `numTSSEnhGene`, `numNearbyEnhancers`, `Kendall`, `is_ubiquitous_uniform`, `powerlaw_contact`, `powerlaw.Score.Numerator`, `powerlaw.Score`, `ARC.E2G.Score`, `activity_base`, `normalized_atac_enh`, `TargetGenePromoterActivityQuantile` |
| Signac scores | `sig_signac`, `score_signac` |
| ArchR scores | `sig_archr`, `Score_archr` |
| ATAC accessibility over time | `ATAC_DE-12h`, `ATAC_DE-24h`, `ATAC_DE-36h`, `ATAC_DE-48h`, `ATAC_DE-60h`, `ATAC_DE-72h` |
| Histone / TF chromatin profiling | `DED1-EOMES`, `DED1-GATA6`, `DED1-H3K27ac`, `DED2-EOMES`, `DED2-GATA6`, `DED2-H3K27ac`, `DED2-SOX17`, `DED3-H3K27ac` |

Some rows may have `score_signac` and/or `Score_archr` equal to 0, meaning the
respective upstream tool did not score that (gene, peak) link. XGBoost treats
0 as a regular feature value, which is fine for this purpose.

---

## Quick start

```bash
# (0) Create the conda environment
conda env create -f environment.yml
conda activate egnexus

# (0.5) Make sure all pipeline scripts live in CODE_DIR
mkdir -p /data1/deyk/berk/egnexus/code
cp *.py *.sbatch /data1/deyk/berk/egnexus/code/

# (1) Build the training set (~2 min)
python prepare_training_data.py --pos pos.txt --neg neg.txt

# (2) Hyperparameter tuning (~30 min, single machine)
python hpo.py
```

**Experimentation phase — fast LOCO eval only, no genome-wide scoring:**

```bash
# (3a) Eval-only LOCO. ~30 sec per chromosome, ~1-2 min wall time total.
# Edit submit_loco.sbatch to append `--eval-only` to the python call, then:
sbatch /data1/deyk/berk/egnexus/code/submit_loco.sbatch

# (4a) Aggregate + look at metrics
python aggregate_and_eval.py
# Inspect eval/overall_metrics.json. If you don't like it, change the label
# files or HPO settings and re-run from Step 1.
```

**Deliverable phase — once you're happy with the eval:**

```bash
# (3b) Full LOCO with genome-wide scoring. ~10 min per chromosome.
# Remove `--eval-only` from submit_loco.sbatch, then:
sbatch /data1/deyk/berk/egnexus/code/submit_loco.sbatch

# (4b) Aggregate everything (scores + eval)
python aggregate_and_eval.py
```

Final outputs land in `/data1/deyk/berk/egnexus/scores/` and
`/data1/deyk/berk/egnexus/eval/`.

---

## Pipeline steps

### Step 1 — Prepare training data

**Script:** `prepare_training_data.py`

**What it does**

1. Reads the POS and NEG files (one trio per line, no header).
2. Reports informational counts: total lines, unique trios within each file,
   and how many trios appear in both POS and NEG.
3. Loads the full feature matrix and inner-joins it with the labeled trios.
4. Adds a `label` column (1 from POS, 0 from NEG) and a `chr` column extracted
   from the trio string.
5. Reorders columns and saves as `training_set.parquet`.

**Duplicates and overlap are allowed, not removed.** The script does not
deduplicate within a single label file, and does not check for trios shared
between POS and NEG. If a trio is in both files, the training set ends up with
two rows for it — one labeled 1, one labeled 0, both sharing the same feature
values. This is intentional: it lets you experiment with overlapping label
definitions (e.g. "include CRISPRi hits as positives, but also include the
same trio as a negative if scE2G doesn't predict it") without the pipeline
second-guessing you.

**Inputs:** `--pos`, `--neg`, `--feat`, `--out` (paths, all configurable).

**Output:** `training_set.parquet` — N rows × (1 trio + 1 label + 1 chr + 35 features).

**Runtime/memory:** ~2 minutes, peak ~4 GB RAM (driven by loading the full
9.2M-row feature matrix).

**Why parquet:** columnar, fast reload, ~3× smaller than TSV, preserves dtypes.

---

### Step 2 — Hyperparameter optimization

**Script:** `hpo.py`

**What it does**

1. Loads `training_set.parquet`.
2. Runs Optuna with a TPE sampler for **100 trials** (configurable).
3. Each trial: train XGBoost on 4 folds of 5-fold stratified CV, evaluate
   AUPRC on the held-out fold, return the mean.
4. The best-scoring parameter set is saved to `best_params.json`.

**The HPO is K-fold CV, NOT LOCO.** It's a fast first pass to find good
hyperparameters; the chosen params are then used for all 22 LOCO folds in
Step 3. Doing per-fold LOCO HPO would be 22× more expensive for marginal
gain.

**Search space:**

| Parameter | Range | Distribution |
| --- | --- | --- |
| `learning_rate` | [0.01, 0.3] | log-uniform |
| `max_depth` | [3, 10] | int |
| `n_estimators` | [50, 500] | int |
| `min_child_weight` | [1, 15] | int |
| `gamma` | [0.0, 5.0] | float |
| `subsample` | [0.5, 1.0] | float |
| `colsample_bytree` | [0.5, 1.0] | float |
| `reg_alpha` | [1e-8, 10] | log-uniform |
| `reg_lambda` | [1e-8, 10] | log-uniform |
| `scale_pos_weight` | [1.0, 5.0] | float |

**Fixed:**
- `objective = "binary:logistic"`
- `eval_metric = "aucpr"`
- `tree_method = "hist"` (fast, low-memory histogram-based splits)

**Why AUPRC, not AUROC.** With a 1:4.6 class imbalance, AUROC is overly
optimistic — a random classifier still gets AUROC ≈ 0.5 even when it's
useless on the minority class. AUPRC focuses on the precision/recall behaviour
on positives, which is what we actually care about (prioritising real peak-gene
links over the long tail of non-links).

**Why `scale_pos_weight` ∈ [1, 5].** Default 1 ignores class imbalance.
Setting it to `neg/pos` (~4.6) over-corrects. Letting Optuna search the range
finds the empirically-best value.

**Runtime/memory:** ~30 minutes on a single machine with 4 CPUs (each trial is
5 quick XGBoost fits on ~9,800 rows). Memory <2 GB.

**CLI flags worth knowing:**
- `--trials 200` — more trials, longer HPO
- `--metric auroc` — switch back to AUROC
- `--n-folds 10` — more folds, slower but more stable estimates
- `--seed 123` — change the seed for sampler + fold splits + xgboost

**Output:** `best_params.json`. Contains both the searched best params and the
fixed params, with a record of search ranges and metric used.

---

### Step 3 — LOCO training + prediction

**Script:** `loco_train_predict.py --chrm <N>` (one chromosome per invocation)

**Two modes:**
- **Full run** (default): train + held-out eval + genome-wide score. ~5-15 min
  per chromosome. Use this when you want the genome-wide deliverable.
- **Eval-only** (`--eval-only`): train + held-out eval. Skips reading the
  large 9.2M-row feature-matrix TSV (the features for labeled rows are already
  in `training_set.parquet` from Step 1), and skips the genome-wide score
  files. ~30 sec per chromosome. Use this during experimentation when you only
  care about LOCO metrics.

**What it does** (per chromosome N):

1. Loads `training_set.parquet` and `best_params.json`.
2. Builds train set = labeled rows where `chr != chrN`. Held-out set = labeled
   rows where `chr == chrN`.
3. (Full mode only) Loads the full feature matrix and filters to rows where
   the trio starts with `chrN_` (~30K–400K rows per chromosome).
4. Trains 5 XGBoost models with `random_state` ∈ {1, 2, 3, 4, 5}. Each model
   sees the same data but XGBoost's internal stochasticity (subsample,
   colsample_bytree) produces slightly different trees.
5. Each model is saved as a portable JSON booster file.
6. For each model, predict probabilities on the held-out labeled rows. In full
   mode, also predict on every chrN feature-matrix row.
7. Average the 5 predictions; compute std as a per-row confidence estimate.

**Outputs per chromosome:**

| File | Written when | Description |
| --- | --- | --- |
| `models/chrN/seed{1..5}.json` | Always | 5 booster JSONs |
| `eval/chrN_holdout.parquet` | Always | Labeled chrN rows with `label`, `score_mean`, `score_std` |
| `scores/egNexus_DE.chrN.txt` | Full mode only | TSV with `chrm_gene_peak\tegNexus` for every chrN row |
| `scores/chrN_predictions.parquet` | Full mode only | `chrm_gene_peak`, `score_mean`, `score_std` for every chrN row |

**Submitted as a SLURM array job:** `submit_loco.sbatch`. 22 array tasks
(one per chromosome) launch in parallel. Per-task resources: 4 CPUs, 16 GB
RAM, 2-hour walltime. To switch between modes, edit the `python` invocation
inside the sbatch script — add or remove the `--eval-only` flag.

**Runtime per task:**
- Full mode: ~5-15 minutes (most of the time is loading the 9.2M-row feature
  matrix; training 5 XGBoost models on ~9K rows takes seconds each).
- Eval-only: ~30 seconds.

**Why a SLURM array:** each chromosome is independent — perfectly
parallelizable. Wall-clock for the whole step ≈ one task's runtime if the
cluster gives you all 22 slots at once.

---

### Step 4 — Aggregate & evaluate

**Script:** `aggregate_and_eval.py`

**What it does:**

1. Concatenates all 22 per-chromosome prediction parquets into a single
   `scores/egnexus_scores.parquet` (the genome-wide deliverable, ~9.2M rows).
2. Concatenates all 22 held-out parquets into `eval/holdout_predictions.parquet`
   (~9,840 labeled rows with LOCO predictions).
3. Computes per-chromosome AUROC and AUPRC on held-out rows.
4. Computes pooled LOCO AUROC, AUPRC, and Brier score across all held-out rows.
5. Loads all 110 saved boosters (22 chrs × 5 seeds) and averages their
   feature-importance scores (XGBoost's default "gain" importance).
6. Produces a calibration plot from the pooled held-out predictions.

**Outputs:**

| File | Description |
| --- | --- |
| `scores/egnexus_scores.parquet` | Genome-wide scores, all 9.2M rows. Columns: `chrm_gene_peak`, `score_mean`, `score_std`. **This is the main deliverable.** |
| `eval/holdout_predictions.parquet` | All labeled rows with LOCO predictions and labels. |
| `eval/per_chromosome_metrics.json` | AUROC + AUPRC per chromosome. |
| `eval/overall_metrics.json` | Pooled LOCO AUROC, AUPRC, Brier score, sample counts. |
| `eval/feature_importance.csv` | Features ranked by average XGBoost gain across all 110 trained boosters. |
| `eval/calibration.png` | Calibration curve on held-out predictions. |

**Runtime/memory:** ~5 minutes, <8 GB.

---

## What the model is

**Algorithm:** XGBoost binary classifier (`xgboost.XGBClassifier`), with
gradient-boosted decision trees built with the histogram method
(`tree_method="hist"`).

**Input:** 35 numerical features per (gene, peak) candidate.

**Output:** A probability `P(link is real) ∈ [0, 1]`. The reported
`score_mean` is the average of 5 such probabilities from 5 different random
seeds; `score_std` is the standard deviation across those 5 (smaller = more
confident).

**Training paradigm:** Leave-one-chromosome-out. We train 22 separate models
(one per held-out chromosome), each model being itself a 5-seed ensemble.
That's 110 boosters in total. The score for a given (gene, peak) candidate
on chromosome N comes from the ensemble that *did not see chromosome N* during
training — eliminating leakage.

**Why ensembling 5 seeds:** XGBoost's training is stochastic via the
`subsample` and `colsample_bytree` parameters. Different seeds produce
slightly different trees and slightly different predictions. Averaging them
gives a more stable score; the std across them gives a useful uncertainty
estimate.

---

## Output formats

### Genome-wide scores (`egnexus_scores.parquet`)

| Column | Type | Description |
| --- | --- | --- |
| `chrm_gene_peak` | string | Identifier, e.g. `chr1_SAMD11_941524_942848` |
| `score_mean` | float32 | Mean prediction across 5 seeds |
| `score_std` | float32 | Std across the 5 seeds (proxy for confidence) |

~9.2M rows. Use for downstream prioritization, comparison with other tools, etc.

### TSV per chromosome (`egNexus_DE.chrN.txt`)

Tab-separated, with header:

```
chrm_gene_peak	egNexus
chr1_ACAP3_35831_36331	0.0123
chr1_AGRN_35831_36331	0.0098
...
```

The `egNexus` column is just `score_mean`. Convenient for tools that prefer
per-chromosome flat files.

### Per-chromosome metrics (`per_chromosome_metrics.json`)

```json
{
  "chr1":  {"n": 800, "n_pos": 150, "AUROC": 0.78, "AUPRC": 0.55},
  "chr2":  {"n": 700, "n_pos": 130, "AUROC": 0.80, "AUPRC": 0.58},
  ...
}
```

### Overall metrics (`overall_metrics.json`)

```json
{
  "n_total": 9840,
  "n_pos":   1760,
  "n_neg":   8080,
  "AUROC":   0.79,
  "AUPRC":   0.57,
  "Brier":   0.12
}
```

### Feature importance (`feature_importance.csv`)

Two columns: `feature` and `importance_mean` (gain, averaged across all 110
models). Sorted descending.

---

## How to change things

### Running experiments with different label sets

The pipeline reads `training_set.parquet` from Step 1 in every downstream
step. To run an experiment with different label definitions, just rebuild
that parquet with different `--pos` / `--neg` inputs. Two common patterns:

**Pattern A — overwrite the same parquet for quick iteration.** Each experiment
overwrites `training_set.parquet`; results in `scores/` and `eval/` get
overwritten too. Move or rename those directories between runs if you want to
keep the outputs.

```bash
# First experiment
python prepare_training_data.py \
    --pos /data1/deyk/berk/egnexus/pos_v1.txt \
    --neg /data1/deyk/berk/egnexus/neg_v1.txt
python hpo.py
sbatch submit_loco.sbatch
# wait, then:
python aggregate_and_eval.py
mv /data1/deyk/berk/egnexus/scores /data1/deyk/berk/egnexus/scores_v1
mv /data1/deyk/berk/egnexus/eval   /data1/deyk/berk/egnexus/eval_v1

# Second experiment (different label definitions)
python prepare_training_data.py \
    --pos /data1/deyk/berk/egnexus/pos_v2.txt \
    --neg /data1/deyk/berk/egnexus/neg_v2.txt
python hpo.py
# ... etc
```

**Pattern B — keep multiple parquets side by side and pass them explicitly.**
More files to manage, but every experiment lives separately on disk.

```bash
python prepare_training_data.py \
    --pos pos_v1.txt --neg neg_v1.txt \
    --out training_v1.parquet

python hpo.py \
    --train training_v1.parquet \
    --out best_params_v1.json

# loco_train_predict.py is run per chromosome via SLURM; pass --train and
# --params explicitly via an edited submit script for this experiment.
```

**Overlapping label sets.** If you want a trio to appear in *both* POS and
NEG (e.g. to study how overlapping labels affect calibration), just include
it in both files. The training set will have two rows for that trio — one
with label=1, one with label=0, identical features. The pipeline does not
dedupe, warn, or assert.

### Use a different feature matrix

Change the `--feat` flag in `prepare_training_data.py` AND `loco_train_predict.py`.
(Both scripts load the matrix.) If the schema differs, also update the
features the pipeline expects in [Feature columns](#feature-columns).

### Change HPO trial count

```bash
python hpo.py --trials 200    # more thorough HPO
python hpo.py --trials 50     # faster, less thorough
```

### Change the HPO metric

```bash
python hpo.py --metric auroc  # AUROC instead of AUPRC
```

### Change the HPO search space

Edit `hpo.py`, the `make_objective` function. The `trial.suggest_*` calls
define each parameter's range.

### Change the ensemble size (number of seeds)

Edit `loco_train_predict.py`, the `N_SEEDS` constant at the top of the file.
Defaults to 5. Increasing this gives smoother std estimates at the cost of
linear runtime growth.

### Skip ensemble entirely

Set `N_SEEDS = 1` in `loco_train_predict.py`. You'll get a single-model
prediction per chromosome (faster, less stable).

### Switch from `tree_method="hist"` to something else

Edit the `fixed_params` block in `hpo.py` and the equivalent in
`loco_train_predict.py`. Options: `"hist"` (current), `"exact"` (slower but
deterministic splits), `"approx"`, or `"gpu_hist"` if you have GPUs.

### Change LOCO to a different cross-validation scheme

Edit `loco_train_predict.py`. The train/test split is just
`df["chr"] != chrm_str` and `df["chr"] == chrm_str`. Replace with any
boolean mask you want.

### Change the SLURM resources or partition

Edit `submit_loco.sbatch`. The `#SBATCH` directives at the top control
partition, CPUs, memory, walltime, and the array range.

---

## Troubleshooting

### Step 1 reports "label rows did not find a match in FEAT"
Some trios in your POS or NEG file aren't present as rows in the feature
matrix. The merge drops them silently with a warning. Check that the trio
format in your label files matches what's in the feature matrix's
`chrm_gene_peak` column: `chr{N}_GENE_START_END` with underscores. Any other
format (different delimiter, extra fields, wrong gene name) will silently
fail to join.

### Step 2 OOM
Unlikely (training set is small), but if it happens, reduce `--n-jobs` (each
parallel fold spawns XGBoost threads).

### Step 3 OOM
The feature matrix load is ~1.5 GB; pandas overhead doubles that. If the
node has <8 GB free, the load can OOM. Increase `--mem` in the SBATCH script
to 16 GB or 24 GB.

### Step 3 fails with "Single class present" on a chromosome
Means the labeled rows on that chromosome are all positive or all negative.
Training proceeds; only the held-out AUROC/AUPRC for that chromosome will be
N/A in `per_chromosome_metrics.json`. The pooled metric is unaffected.

### Some `chrN_holdout.parquet` files missing in Step 4
Step 4 logs them as `MISSING` and skips. Usually means a SLURM task failed —
check `logs/loco_chrN_*.err`. Re-submit just the failing tasks with
`sbatch --array=N submit_loco.sbatch`.

### Conda env path in SBATCH doesn't match
Edit the `source ~/miniconda3/etc/profile.d/conda.sh` line in
`submit_loco.sbatch` to point at the actual conda you have installed.
