#!/usr/bin/env python3
"""
Step 3: LOCO training + per-chromosome prediction for ONE chromosome.

For chromosome N:
  1. Train rows  = labeled rows where chr != chrN  (held out of training)
  2. Held-out    = labeled rows where chr == chrN  (used for honest evaluation)
  3. For each seed in [1..5]:
       train XGBoost with best params and random_state=seed
       save model to models/chrN/seed{seed}.json
       predict on held-out rows AND on ALL chrN rows in the feature matrix
  4. Average predictions across the 5 seeds (also compute std)
  5. Write:
       scores/egNexus_DE.chrN.txt       (legacy format: chrm_gene_peak \\t egNexus)
       scores/chrN_predictions.parquet  (all chrN rows, mean + std)
       eval/chrN_holdout.parquet        (labeled chrN rows: label + mean + std)

Designed for SLURM array execution: 22 jobs, one per chromosome.

Usage:
    python loco_train_predict.py --chrm 1
    python loco_train_predict.py --chrm $SLURM_ARRAY_TASK_ID
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb


NON_FEATURE_COLS = {"chrm_gene_peak", "label", "chr"}
N_SEEDS = 5


def parse_args():
    p = argparse.ArgumentParser(description="LOCO train + predict for one chromosome")
    p.add_argument("--chrm",   type=int, required=True, help="chromosome number 1..22")
    p.add_argument("--train",  default="/data1/deyk/berk/egnexus/training_set.parquet")
    p.add_argument("--params", default="/data1/deyk/berk/egnexus/best_params.json")
    p.add_argument("--feat",   default="/data1/deyk/fabiha/copied/20241009_renhe_multiome/DE48h_e2g_results/de/features/egNexus_cp_de_featureset.txt")
    p.add_argument("--outdir", default="/data1/deyk/berk/egnexus")
    p.add_argument("--n-jobs", type=int, default=4, help="XGBoost threads")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    chrm_str = f"chr{args.chrm}"
    print(f"=== LOCO training + prediction for {chrm_str} ===")

    outdir = Path(args.outdir)
    model_dir  = outdir / "models" / chrm_str
    scores_dir = outdir / "scores"
    eval_dir   = outdir / "eval"
    for d in (model_dir, scores_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---------- Load HPO best params ----------
    with open(args.params) as f:
        cfg = json.load(f)
    base_params = {**cfg["fixed_params"], **cfg["best_params"]}
    base_params["verbosity"] = 0
    base_params["n_jobs"] = args.n_jobs
    print(f"Loaded best params (CV {cfg['metric']}={cfg['best_score']:.4f})")

    # ---------- Load training set ----------
    print(f"\nLoading training set from {args.train}")
    df = pd.read_parquet(args.train)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    print(f"  {len(df):,} labeled rows × {len(feature_cols)} features")

    train_mask   = df["chr"] != chrm_str
    holdout_mask = df["chr"] == chrm_str
    df_train     = df[train_mask]
    df_holdout   = df[holdout_mask]
    print(f"  train (chr != {chrm_str}): {len(df_train):,}  "
          f"pos {(df_train['label']==1).sum():,}  neg {(df_train['label']==0).sum():,}")
    print(f"  hold-out (chr == {chrm_str}): {len(df_holdout):,}  "
          f"pos {(df_holdout['label']==1).sum():,}  neg {(df_holdout['label']==0).sum():,}")

    X_train   = df_train[feature_cols]
    y_train   = df_train["label"]
    X_holdout = df_holdout[feature_cols]
    y_holdout = df_holdout["label"]

    # ---------- Load full feature matrix, filter to this chromosome ----------
    print(f"\nLoading feature matrix from {args.feat}")
    feat = pd.read_csv(args.feat, sep="\t")
    print(f"  total: {len(feat):,} rows")

    feat_chr = feat[feat["chrm_gene_peak"].str.startswith(f"{chrm_str}_")].copy()
    print(f"  {chrm_str}: {len(feat_chr):,} rows")
    del feat  # release memory before training

    X_feat_chr = feat_chr[feature_cols]

    # ---------- Train 5 seeds, predict on held-out and full chromosome ----------
    holdout_preds = np.zeros((len(df_holdout), N_SEEDS), dtype=np.float32)
    full_preds    = np.zeros((len(feat_chr), N_SEEDS), dtype=np.float32)

    for i, seed in enumerate(range(1, N_SEEDS + 1)):
        ts = time.time()
        params = dict(base_params)
        params["random_state"] = seed
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)
        train_t = time.time() - ts

        model_path = model_dir / f"seed{seed}.json"
        model.save_model(str(model_path))

        if len(df_holdout) > 0:
            holdout_preds[:, i] = model.predict_proba(X_holdout)[:, 1]
        full_preds[:, i] = model.predict_proba(X_feat_chr)[:, 1]
        print(f"  seed {seed}/{N_SEEDS}: trained in {train_t:.1f}s, "
              f"predicted, saved -> {model_path.name}")

    # ---------- Aggregate predictions ----------
    full_mean = full_preds.mean(axis=1)
    full_std  = full_preds.std(axis=1)

    # Legacy-format output: chrm_gene_peak \t egNexus
    legacy_out = scores_dir / f"egNexus_DE.{chrm_str}.txt"
    pd.DataFrame({
        "chrm_gene_peak": feat_chr["chrm_gene_peak"].values,
        "egNexus":        full_mean,
    }).to_csv(legacy_out, sep="\t", index=False)
    print(f"\nWrote legacy-format scores: {legacy_out}  ({len(feat_chr):,} rows)")

    # Consolidated parquet with mean + std for downstream aggregation
    pq_out = scores_dir / f"{chrm_str}_predictions.parquet"
    pd.DataFrame({
        "chrm_gene_peak": feat_chr["chrm_gene_peak"].values,
        "score_mean":     full_mean,
        "score_std":      full_std,
    }).to_parquet(pq_out, index=False)
    print(f"Wrote predictions parquet: {pq_out}")

    # Held-out predictions for honest LOCO eval
    if len(df_holdout) > 0:
        holdout_mean = holdout_preds.mean(axis=1)
        holdout_std  = holdout_preds.std(axis=1)
        ho_out = eval_dir / f"{chrm_str}_holdout.parquet"
        pd.DataFrame({
            "chrm_gene_peak": df_holdout["chrm_gene_peak"].values,
            "label":          y_holdout.values,
            "score_mean":     holdout_mean,
            "score_std":      holdout_std,
        }).to_parquet(ho_out, index=False)
        print(f"Wrote held-out eval: {ho_out}  ({len(df_holdout)} labeled rows)")
    else:
        print(f"No labeled rows on {chrm_str} — skipping held-out eval file")

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
