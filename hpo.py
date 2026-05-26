#!/usr/bin/env python3
"""
Step 2: Hyperparameter optimization with Optuna.

Runs N Optuna trials with stratified K-fold CV on the labeled training set.
Each trial samples a set of XGBoost hyperparameters, trains K folds, and
returns the mean AUPRC (default) or AUROC across folds.

This is standard K-fold CV, NOT LOCO — that comes in Step 3. The chosen
parameters are used for all 22 LOCO folds.

Usage:
    python hpo.py                       # 100 trials, AUPRC, 5-fold CV
    python hpo.py --trials 200          # more trials
    python hpo.py --metric auroc        # use AUROC instead

Output:
    best_params.json
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb


NON_FEATURE_COLS = {"chrm_gene_peak", "label", "chr"}


def parse_args():
    p = argparse.ArgumentParser(description="Optuna HPO for egNexus")
    p.add_argument("--train",   default="/data1/deyk/berk/egnexus/training_set.parquet")
    p.add_argument("--out",     default="/data1/deyk/berk/egnexus/best_params.json")
    p.add_argument("--trials",  type=int, default=100,
                   help="number of Optuna trials")
    p.add_argument("--n-folds", type=int, default=5,
                   help="K for stratified K-fold CV")
    p.add_argument("--metric",  choices=["auprc", "auroc"], default="auprc",
                   help="objective to maximise (auprc recommended for imbalanced)")
    p.add_argument("--n-jobs",  type=int, default=4,
                   help="XGBoost threads per fit")
    p.add_argument("--seed",    type=int, default=42,
                   help="seed for sampler / fold split / xgboost during HPO")
    return p.parse_args()


def make_objective(X, y, n_folds, metric, n_jobs, seed):
    """Closure returning an Optuna objective function."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(X, y))

    def objective(trial):
        params = {
            "objective":         "binary:logistic",
            "eval_metric":       "aucpr",
            "tree_method":       "hist",
            "verbosity":         0,
            "n_jobs":            n_jobs,
            "random_state":      seed,
            # ---- Searched ----
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":         trial.suggest_int  ("max_depth", 3, 10),
            "n_estimators":      trial.suggest_int  ("n_estimators", 50, 500),
            "min_child_weight":  trial.suggest_int  ("min_child_weight", 1, 15),
            "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight":  trial.suggest_float("scale_pos_weight", 1.0, 5.0),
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

    print(f"Loading training set from {args.train}")
    df = pd.read_parquet(args.train)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols]
    y = df["label"]
    print(f"  rows: {len(df):,}, features: {len(feature_cols)}")
    print(f"  positives: {(y==1).sum():,}, negatives: {(y==0).sum():,}")
    print(f"  class ratio: 1 : {(y==0).sum() / max(1,(y==1).sum()):.2f}")

    print(f"\nRunning Optuna: {args.trials} trials, "
          f"{args.n_folds}-fold CV, metric={args.metric}")

    # Quieter logging so SLURM output stays readable
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    obj = make_objective(X, y, args.n_folds, args.metric, args.n_jobs, args.seed)

    # Print progress every 10 trials
    last_print = [time.time()]
    def callback(study, trial):
        n = len(study.trials)
        if n % 10 == 0 or n == args.trials:
            now = time.time()
            print(f"  trial {n:3d}/{args.trials}: "
                  f"best so far = {study.best_value:.4f}  "
                  f"({now - last_print[0]:.1f}s since last print)")
            last_print[0] = now

    study.optimize(obj, n_trials=args.trials, callbacks=[callback])

    print(f"\nBest CV {args.metric}: {study.best_value:.4f}")
    print("Best params:")
    for k, v in sorted(study.best_params.items()):
        print(f"  {k} = {v}")

    out = {
        "best_params":   study.best_params,
        "best_score":    float(study.best_value),
        "metric":        args.metric,
        "n_trials":      args.trials,
        "n_folds":       args.n_folds,
        "seed":          args.seed,
        "feature_count": len(feature_cols),
        "fixed_params":  {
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
            "scale_pos_weight": "float [1.0, 5.0]",
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.out}")
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
