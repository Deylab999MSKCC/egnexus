#!/usr/bin/env python3
"""
Step 2: Hyperparameter optimization with Optuna.

Reads <run-dir>/training_set.parquet (where <run-dir> = runs/<config.run_name>/),
runs Optuna HPO, writes <run-dir>/best_params.json.

CV is grouped by chromosome (StratifiedGroupKFold) to match the LOCO regime used
in Step 3: no chromosome appears in both train and validation of a fold.

Two design choices vs the earlier version:
  * The objective POOLS out-of-fold predictions and scores AUPRC once over all
    of them, instead of averaging per-fold scores. With rare positives on small
    chromosomes, the per-fold mean is noisy; pooling gives Optuna a stabler target.
  * Trees are chosen by EARLY STOPPING on an inner chr-grouped split carved from
    each fold's own training data (never the outer val fold). After HPO, the best
    params are refit across folds and the MEDIAN best iteration is written back as
    a concrete n_estimators, so Step 3 can consume best_params.json unchanged.

Config keys (all optional, with sensible defaults):

    hpo:
      trials:  100                 # number of Optuna trials
      n_folds: 5                   # K for stratified group K-fold CV
      metric:  auprc               # 'auprc' (default) or 'auroc'
      n_jobs:  4                   # XGBoost threads per fit
      seed:    42                  # sampler/fold/XGBoost seed during HPO
      early_stopping_rounds: 50    # 0 disables early stopping (searches n_estimators)
      es_cap:  3000                # max trees when early stopping is on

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
INNER_FOLDS = 4   # inner chr-grouped split for early stopping


def parse_args():
    p = argparse.ArgumentParser(description="Optuna HPO for egNexus")
    p.add_argument("--config", required=True, help="Path to training config YAML")
    return p.parse_args()


def base_params(trial, metric, n_jobs, seed, spw_max):
    """Search space shared by every fit (tree count handled separately)."""
    es_metric = "aucpr" if metric == "auprc" else "auc"
    return {
        "objective":        "binary:logistic",
        "eval_metric":      es_metric,
        "tree_method":      "hist",
        "verbosity":        0,
        "n_jobs":           n_jobs,
        "random_state":     seed,
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
        "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, spw_max, log=True),
    }


def fit_one_fold(params, X_tr, y_tr, g_tr, esr, es_cap, seed):
    """Fit on a fold's train data; use early stopping on an inner chr-grouped
    split if esr>0. Returns (fitted_model, best_iteration_or_None).

    Note: '_ne' (the searched n_estimators, only present when early stopping is
    off) must be popped BEFORE **params is unpacked, otherwise it would be
    passed to XGBClassifier as an unknown keyword."""
    if not esr:
        ne = params.pop("_ne", 500)
        model = xgb.XGBClassifier(**params, n_estimators=ne)
        model.fit(X_tr, y_tr)
        return model, None

    inner = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    in_tr, in_va = next(inner.split(X_tr, y_tr, groups=g_tr))
    y_in_va = y_tr.iloc[in_va]

    if y_in_va.nunique() < 2:   # degenerate inner val -> no early stop, use cap/6
        model = xgb.XGBClassifier(**params, n_estimators=max(100, es_cap // 6))
        model.fit(X_tr, y_tr)
        return model, None

    model = xgb.XGBClassifier(**params, n_estimators=es_cap,
                              early_stopping_rounds=esr)
    model.fit(X_tr.iloc[in_tr], y_tr.iloc[in_tr],
              eval_set=[(X_tr.iloc[in_va], y_in_va)], verbose=False)
    return model, model.best_iteration


def make_objective(X, y, folds, groups, metric, n_jobs, seed, spw_max, esr, es_cap):
    def objective(trial):
        params = base_params(trial, metric, n_jobs, seed, spw_max)
        if not esr:
            params["_ne"] = trial.suggest_int("n_estimators", 50, 500)

        oof_pred = np.full(len(y), np.nan)
        for tr_idx, va_idx in folds:
            model, _ = fit_one_fold(dict(params), X.iloc[tr_idx], y.iloc[tr_idx],
                                    groups.iloc[tr_idx], esr, es_cap, seed)
            oof_pred[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]

        # One pooled score over all out-of-fold predictions.
        if metric == "auprc":
            return float(average_precision_score(y.to_numpy(), oof_pred))
        return float(roc_auc_score(y.to_numpy(), oof_pred))

    return objective


def median_best_iteration(best_params, X, y, folds, groups, metric, n_jobs,
                          seed, esr, es_cap):
    """Refit best params across folds with early stopping; return the median
    best iteration so Step 3 gets a concrete n_estimators."""
    es_metric = "aucpr" if metric == "auprc" else "auc"
    fixed = {
        "objective": "binary:logistic", "eval_metric": es_metric,
        "tree_method": "hist", "verbosity": 0, "n_jobs": n_jobs,
        "random_state": seed, **best_params,
    }
    iters = []
    for tr_idx, va_idx in folds:
        _, bi = fit_one_fold(dict(fixed), X.iloc[tr_idx], y.iloc[tr_idx],
                             groups.iloc[tr_idx], esr, es_cap, seed)
        if bi is not None:
            iters.append(bi + 1)   # best_iteration is 0-indexed
    if not iters:
        return None
    return int(np.median(iters))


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
    esr     = hpo_cfg.get("early_stopping_rounds", 50)
    es_cap  = hpo_cfg.get("es_cap",  3000)

    if metric not in ("auprc", "auroc"):
        raise ValueError(f"metric must be 'auprc' or 'auroc', got {metric!r}")

    train_path = run_dir / "training_set.parquet"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run prepare_training_data.py first.")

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

    # scale_pos_weight upper bound scales with this run's imbalance (floor 5.0).
    neg_pos = n_neg / n_pos
    spw_max = float(max(5.0, 2.0 * neg_pos))
    print(f"  neg/pos ratio: {neg_pos:.1f}")
    print(f"  scale_pos_weight search range: [1.0, {spw_max:.1f}] (log)")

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
                f"Lower hpo.n_folds or check the label set.")
        print(f"  fold {i}: val n={len(va_idx):,}  pos={int(y_va.sum()):,}  "
              f"chrms={','.join(va_chrms)}")

    es_desc = f"early stopping (cap {es_cap}, patience {esr})" if esr else "search [50,500]"
    print(f"\nRunning Optuna: {trials} trials, {n_folds}-fold grouped CV, "
          f"metric={metric}, pooled OOF, n_estimators via {es_desc}, seed={seed}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    obj = make_objective(X, y, folds, groups, metric, n_jobs, seed, spw_max, esr, es_cap)

    last_print = [time.time()]
    def callback(study, trial):
        n = len(study.trials)
        if n % 10 == 0 or n == trials:
            now = time.time()
            print(f"  trial {n:3d}/{trials}: best so far = {study.best_value:.4f}  "
                  f"({now - last_print[0]:.1f}s since last print)")
            last_print[0] = now

    study.optimize(obj, n_trials=trials, callbacks=[callback])

    print(f"\nBest CV {metric} (pooled OOF): {study.best_value:.4f}")

    # Assemble final params; if early stopping was used, inject a concrete
    # n_estimators (median best iteration) so Step 3 needs no change.
    best_params = dict(study.best_params)
    if esr:
        print("Refitting best params to derive median n_estimators ...")
        n_est = median_best_iteration(best_params, X, y, folds, groups, metric,
                                      n_jobs, seed, esr, es_cap)
        if n_est is None:
            n_est = max(100, es_cap // 6)   # all folds degenerate (unlikely)
            print(f"  no early-stop iterations recorded; falling back to {n_est}")
        best_params["n_estimators"] = n_est
        print(f"  median best iteration across folds -> n_estimators = {n_est}")

    print("Best params:")
    for k, v in sorted(best_params.items()):
        print(f"  {k} = {v}")

    # Warn if scale_pos_weight pinned to its bound.
    spw_best = best_params.get("scale_pos_weight")
    if spw_best is not None and spw_best > 0.98 * spw_max:
        print(f"\n  WARNING: scale_pos_weight pinned near its upper bound "
              f"({spw_best:.2f} vs max {spw_max:.2f}). Consider raising the bound.")

    out = {
        "best_params":   best_params,
        "best_score":    float(study.best_value),
        "metric":        metric,
        "n_trials":      trials,
        "n_folds":       n_folds,
        "seed":          seed,
        "feature_count": len(feature_cols),
        "cv_strategy":   "StratifiedGroupKFold(groups=chr, shuffle=True)",
        "scoring":       "pooled out-of-fold",
        "n_estimators_source": (f"median best_iteration (early stop, patience {esr}, "
                                f"cap {es_cap})" if esr else "searched [50,500]"),
        "class_balance": {
            "n_pos":         n_pos,
            "n_neg":         n_neg,
            "neg_pos_ratio": float(neg_pos),
        },
        "fixed_params": {
            "objective":   "binary:logistic",
            "eval_metric": "aucpr" if metric == "auprc" else "auc",
            "tree_method": "hist",
        },
        "search_space": {
            "learning_rate":    "log-uniform [0.01, 0.3]",
            "max_depth":        "int [3, 10]",
            "n_estimators":     (f"early stopping (cap {es_cap}, patience {esr})"
                                 if esr else "int [50, 500]"),
            "min_child_weight": "int [1, 15]",
            "gamma":            "float [0.0, 5.0]",
            "subsample":        "float [0.5, 1.0]",
            "colsample_bytree": "float [0.5, 1.0]",
            "reg_alpha":        "log-uniform [1e-8, 10]",
            "reg_lambda":       "log-uniform [1e-8, 10]",
            "scale_pos_weight": f"log-uniform [1.0, {spw_max:.4g}]  (max(5, 2 * neg/pos))",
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
            "scoring": "pooled OOF",
            "early_stopping_rounds": esr,
            "es_cap": es_cap,
            "scale_pos_weight_max": spw_max,
        },
        "best_score":  float(study.best_value),
        "best_params": best_params,
        "outputs":     {"best_params": "best_params.json"},
        "wall_time_seconds": time.time() - t0,
    })
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()