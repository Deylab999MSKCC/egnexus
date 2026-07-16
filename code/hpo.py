#!/usr/bin/env python3
"""
Step 2: Hyperparameter optimization with Optuna.

Reads <run-dir>/training_set.parquet (where <run-dir> = runs/<config.run_name>/),
runs Optuna HPO, writes <run-dir>/best_params.json.

CV is grouped by chromosome (StratifiedGroupKFold) to match the LOCO regime
used in Step 3: no chromosome appears in both train and validation of a fold.

The scale_pos_weight upper bound is derived from the run's own neg/pos ratio,
so runs with different class balance get a comparable search space.

Config keys (all optional, with sensible defaults):

    hpo:
      trials:  100          # number of Optuna trials
      n_folds: 5            # K for stratified group K-fold CV
      metric:  auprc        # 'auprc' (default) or 'auroc'
      n_jobs:  4            # XGBoost threads per fit
      seed:    42           # sampler/fold/XGBoost seed during HPO

Usage:
    python code/hpo.py --config configs/train_strict.yaml
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

from _common import append_manifest, load_config, require_keys, resolve_run_dir


NON_FEATURE_COLS = {"chrm_gene_peak", "label", "chr"}


def parse_args():
    p = argparse.ArgumentParser(description="Optuna HPO for egNexus")
    p.add_argument("--config", required=True, help="Path to training config YAML")
    return p.parse_args()


def make_objective(X, y, folds, metric, n_jobs, seed, spw_max):
    def objective(trial):
        params = {
            "objective":         "binary:logistic",
            "eval_metric":       "aucpr",
            "tree_method":       "hist",
            "verbosity":         0,
            "n_jobs":            n_jobs,
            "random_state":      seed,
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 10),
            "n_estimators":      trial.suggest_int("n_estimators", 50, 500),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 15),
            "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            # upper bound scales with this run's own class imbalance
            "scale_pos_weight":  trial.suggest_float("scale_pos_weight", 1.0, spw_max, log=True),
        }
        scores = []
        for tr_idx, va_idx in folds:
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            model = xgb.XGBClassifier(**params)
            model.fit(X_tr, y_tr)
            preds = model.predict_proba(X_va)[:, 1]
            if metric == "auprc":
                scores.append(average_precision_score(y_va, preds))
            else:
                scores.append(roc_auc_score(y_va, preds))
        return float(np.mean(scores))

    return objective


def main():
    args = parse_args()
    t0 = time.time()

    config = load_config(args.config)
    require_keys(config, ["run_name"], args.config)
    run_dir = resolve_run_dir(config)
    hpo_cfg = config.get("hpo", {})

    trials  = hpo_cfg.get("trials",  100)
    n_folds = hpo_cfg.get("n_folds", 5)
    metric  = hpo_cfg.get("metric",  "auprc")
    n_jobs  = hpo_cfg.get("n_jobs",  4)
    seed    = hpo_cfg.get("seed",    42)

    if metric not in ("auprc", "auroc"):
        raise ValueError(f"metric must be 'auprc' or 'auroc', got {metric!r}")

    train_path = run_dir / "training_set.parquet"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run prepare_training_data.py first."
        )

    print(f"Run dir: {run_dir}")
    print(f"Loading training set from {train_path}")
    df = pd.read_parquet(train_path)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols]
    y = df["label"]

    if "chr" not in df.columns:
        raise KeyError("training_set.parquet has no 'chr' column; needed for grouped CV")
    groups = df["chr"]

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training set has only one class.")

    print(f"  rows: {len(df):,}, features: {len(feature_cols)}")
    print(f"  positives: {n_pos:,}, negatives: {n_neg:,}")

    # scale_pos_weight: the balance point is neg/pos. Give the search room to
    # reach it and overshoot, with a floor of 5.0 so balanced runs keep the old range.
    neg_pos = n_neg / n_pos
    spw_max = float(max(5.0, 2.0 * neg_pos))
    print(f"  neg/pos ratio: {neg_pos:.1f}")
    print(f"  scale_pos_weight search range: [1.0, {spw_max:.1f}] (log)")

    # Chromosome-grouped CV, matching the LOCO regime used at train time
    n_groups = groups.nunique()
    if n_folds > n_groups:
        raise ValueError(f"n_folds ({n_folds}) exceeds number of chromosomes ({n_groups})")
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(sgkf.split(X, y, groups=groups))

    print(f"\nCV folds (grouped by chromosome, {n_groups} chromosomes):")
    for i, (tr_idx, va_idx) in enumerate(folds, 1):
        y_va = y.iloc[va_idx]
        va_chrms = sorted(groups.iloc[va_idx].unique(),
                          key=lambda c: int(c.replace("chr", ""))
                          if c.replace("chr", "").isdigit() else 99)
        if y_va.sum() == 0 or y_va.sum() == len(y_va):
            raise ValueError(
                f"Fold {i} validation set has a single class "
                f"({int(y_va.sum())} pos / {len(y_va)} rows). "
                f"Lower hpo.n_folds or check the label set."
            )
        print(f"  fold {i}: val n={len(va_idx):,}  pos={int(y_va.sum()):,}  "
              f"chrms={','.join(va_chrms)}")

    print(f"\nRunning Optuna: {trials} trials, {n_folds}-fold grouped CV, "
          f"metric={metric}, seed={seed}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    obj = make_objective(X, y, folds, metric, n_jobs, seed, spw_max)

    last_print = [time.time()]
    def callback(study, trial):
        n = len(study.trials)
        if n % 10 == 0 or n == trials:
            now = time.time()
            print(f"  trial {n:3d}/{trials}: "
                  f"best so far = {study.best_value:.4f}  "
                  f"({now - last_print[0]:.1f}s since last print)")
            last_print[0] = now

    study.optimize(obj, n_trials=trials, callbacks=[callback])

    print(f"\nBest CV {metric}: {study.best_value:.4f}")
    print("Best params:")
    for k, v in sorted(study.best_params.items()):
        print(f"  {k} = {v}")

    # Warn if the optimum pinned to a boundary
    spw_best = study.best_params.get("scale_pos_weight")
    if spw_best is not None and spw_best > 0.98 * spw_max:
        print(f"\n  WARNING: scale_pos_weight pinned near its upper bound "
              f"({spw_best:.2f} vs max {spw_max:.2f}). Consider raising the bound.")

    out = {
        "best_params":   study.best_params,
        "best_score":    float(study.best_value),
        "metric":        metric,
        "n_trials":      trials,
        "n_folds":       n_folds,
        "seed":          seed,
        "feature_count": len(feature_cols),
        "cv_strategy":   "StratifiedGroupKFold(groups=chr, shuffle=True)",
        "class_balance": {
            "n_pos":         n_pos,
            "n_neg":         n_neg,
            "neg_pos_ratio": float(neg_pos),
        },
        "fixed_params": {
            "objective":   "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
        },
        "search_space": {
            "learning_rate":    "log-uniform [0.01, 0.3]",
            "max_depth":        "int [3, 10]",
            "n_estimators":     "int [50, 500]",
            "min_child_weight": "int [1, 15]",
            "gamma":            "float [0.0, 5.0]",
            "subsample":        "float [0.5, 1.0]",
            "colsample_bytree": "float [0.5, 1.0]",
            "reg_alpha":        "log-uniform [1e-8, 10]",
            "reg_lambda":       "log-uniform [1e-8, 10]",
            "scale_pos_weight": f"log-uniform [1.0, {spw_max:.4g}]  "
                                f"(max(5, 2 * neg/pos))",
        },
    }
    out_path = run_dir / "best_params.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")

    append_manifest(run_dir, {
        "step": "hpo",
        "config": {
            "trials":  trials,
            "n_folds": n_folds,
            "metric":  metric,
            "seed":    seed,
            "cv_strategy": "StratifiedGroupKFold(groups=chr)",
            "scale_pos_weight_max": spw_max,
        },
        "best_score":  float(study.best_value),
        "best_params": study.best_params,
        "outputs":     {"best_params": "best_params.json"},
        "wall_time_seconds": time.time() - t0,
    })
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()