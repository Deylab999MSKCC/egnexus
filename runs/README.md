# runs/

Each subdirectory here is one training run, populated by the pipeline.

A complete run directory looks like:

    runs/my_first_run/
    ├── manifest.json              # provenance log: every step, every input, timestamps
    ├── labels/                    # copies of the pos.txt / neg.txt used to train this run
    │   ├── pos.txt
    │   └── neg.txt
    ├── training_set.parquet       # labeled rows × features (Step 1 output)
    ├── best_params.json           # XGBoost hyperparameters from HPO (Step 2 output)
    ├── models/                    # trained boosters (Step 3 output)
    │   ├── chr1/seed1.json ... seed5.json
    │   ├── chr2/...
    │   └── chr22/...
    ├── scores/                    # genome-wide predictions (Step 3 + 4, full mode only)
    │   ├── chr1_predictions.parquet ...
    │   ├── egNexus_DE.chr1.txt ...
    │   └── egnexus_scores.parquet # consolidated, all 22 chromosomes
    └── eval/                      # evaluations against label sets
        ├── chr1_holdout.parquet ...     # per-chr LOCO held-out predictions
        ├── holdout_predictions.parquet  # all of the above, concatenated
        ├── feature_importance.csv       # averaged across all trained models
        ├── canonical/                   # eval vs this run's own training labels
        ├── against_OTHER/               # eval vs another label set (from evaluate.py)
        └── against_YET_ANOTHER/

Each `eval/<name>/` subdirectory has its own `manifest.json`, `labels/`
(copies of the pos/neg used for that eval), and metric files. So if you
want to know what an evaluation result was computed from, look at the
manifest in that eval dir.

Pick whatever name you like for runs. Common patterns: by label set name
(`runs/train_strict/`), by date (`runs/2026_05_28/`), or by experiment
(`runs/baseline_v3/`).
