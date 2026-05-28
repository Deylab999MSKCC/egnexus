#!/usr/bin/env python3
"""
Step 3: LOCO training + per-chromosome prediction for ONE chromosome.

For chromosome N (passed via --chrm):
    1. Train rows  = labeled rows where chr != N (held out of training)
    2. Held-out    = labeled rows where chr == N (used for evaluation)
    3. For each seed in [1..5]:
         train XGBoost with random_state=seed, save as JSON
         predict on held-out rows AND on all chrN rows in the feature matrix
    4. Average predictions across the 5 seeds (std reported as confidence)

Required arguments:
    --chrm     Chromosome number 1..22
    --run-dir  Run directory (must have training_set.parquet and best_params.json)
    --feat     Feature matrix TSV (only loaded in full mode)

Default mode is FULL: trains models, evaluates on held-out, and produces
genome-wide predictions for all chrN rows. This is what you want for
producing the deliverable and enabling cross-evaluation.

Use --eval-only to skip the feature-matrix read and the genome-wide
prediction step. Faster — useful when iterating on hyperparameters or
labels and you only care about LOCO metrics on the training labels.

Designed for SLURM array execution: 22 jobs, one per chromosome.

Usage:
    python loco_train_predict.py --chrm 1 --run-dir runs/A --feat data/feat.tsv
    python loco_train_predict.py --chrm 1 --run-dir runs/A --feat data/feat.tsv --eval-only
    # In a SLURM array:
    python loco_train_predict.py --chrm $SLURM_ARRAY_TASK_ID --run-dir $RUN_DIR --feat $FEAT
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

from _common import append_manifest, file_info


NON_FEATURE_COLS = {"chrm_gene_peak", "label", "chr"}
N_SEEDS = 5


def parse_args():
    p = argparse.ArgumentParser(description="LOCO train + predict for one chromosome")
    p.add_argument("--chrm",      type=int, required=True, help="Chromosome 1..22")
    p.add_argument("--run-dir",   required=True, help="Run directory")
    p.add_argument("--feat",      required=True, help="Feature matrix TSV")
    p.add_argument("--n-jobs",    type=int, default=4)
    p.add_argument("--eval-only", action="store_true",
                   help="Skip the feature-matrix load and the genome-wide "
                        "prediction. Faster — use for experimentation.")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    run_dir  = Path(args.run_dir)
    chrm_str = f"chr{args.chrm}"
    print(f"=== LOCO training + prediction for {chrm_str} ===")
    print(f"Run dir: {run_dir}")

    model_dir  = run_dir / "models" / chrm_str
    scores_dir = run_dir / "scores"
    eval_dir   = run_dir / "eval"
    for d in (model_dir, scores_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load HPO params
    params_path = run_dir / "best_params.json"
    if not params_path.exists():
        raise FileNotFoundError(f"{params_path} not found. Run hpo.py first.")
    with open(params_path) as f:
        cfg = json.load(f)
    base_params = {**cfg["fixed_params"], **cfg["best_params"]}
    base_params["verbosity"] = 0
    base_params["n_jobs"] = args.n_jobs
    print(f"Loaded best params (CV {cfg['metric']}={cfg['best_score']:.4f})")

    # Load training set
    train_path = run_dir / "training_set.parquet"
    if not train_path.exists():
        raise FileNotFoundError(f"{train_path} not found. Run prepare_training_data.py first.")
    df = pd.read_parquet(train_path)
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

    # Load feature matrix (skip in eval-only)
    if args.eval_only:
        print(f"\n--eval-only set: skipping feature-matrix read and genome-wide prediction")
        feat_chr = None
        X_feat_chr = None
    else:
        print(f"\nLoading feature matrix from {args.feat}")
        feat = pd.read_csv(args.feat, sep="\t")
        print(f"  total: {len(feat):,} rows")
        feat_chr = feat[feat["chrm_gene_peak"].str.startswith(f"{chrm_str}_")].copy()
        print(f"  {chrm_str}: {len(feat_chr):,} rows")
        del feat
        X_feat_chr = feat_chr[feature_cols]

    # Train 5 seeds
    holdout_preds = np.zeros((len(df_holdout), N_SEEDS), dtype=np.float32)
    if not args.eval_only:
        full_preds = np.zeros((len(feat_chr), N_SEEDS), dtype=np.float32)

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
        if not args.eval_only:
            full_preds[:, i] = model.predict_proba(X_feat_chr)[:, 1]

        msg = f"  seed {seed}/{N_SEEDS}: trained in {train_t:.1f}s, "
        msg += "predicted held-out + full chromosome" if not args.eval_only else "predicted held-out"
        msg += f", saved -> {model_path.name}"
        print(msg)

    # Write genome-wide predictions (full mode only)
    if not args.eval_only:
        full_mean = full_preds.mean(axis=1)
        full_std  = full_preds.std(axis=1)

        tsv_out = scores_dir / f"egNexus_DE.{chrm_str}.txt"
        pd.DataFrame({
            "chrm_gene_peak": feat_chr["chrm_gene_peak"].values,
            "egNexus":        full_mean,
        }).to_csv(tsv_out, sep="\t", index=False)
        print(f"\nWrote scores TSV: {tsv_out}  ({len(feat_chr):,} rows)")

        pq_out = scores_dir / f"{chrm_str}_predictions.parquet"
        pd.DataFrame({
            "chrm_gene_peak": feat_chr["chrm_gene_peak"].values,
            "score_mean":     full_mean,
            "score_std":      full_std,
        }).to_parquet(pq_out, index=False)
        print(f"Wrote predictions parquet: {pq_out}")
    else:
        print(f"\n(eval-only) skipping genome-wide score files")

    # Held-out eval (always)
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

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")

    append_manifest(run_dir, {
        "step":        "loco_train_predict",
        "chromosome":  args.chrm,
        "mode":        "eval_only" if args.eval_only else "full",
        "feat":        file_info(args.feat) if not args.eval_only else None,
        "n_seeds":     N_SEEDS,
        "n_train":     int(len(df_train)),
        "n_holdout":   int(len(df_holdout)),
        "n_feat_rows_predicted": int(len(feat_chr)) if not args.eval_only else 0,
        "wall_time_seconds":     elapsed,
    })


if __name__ == "__main__":
    main()
