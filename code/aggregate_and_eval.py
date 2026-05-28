#!/usr/bin/env python3
"""
Step 4: Aggregate per-chromosome outputs and run the canonical LOCO eval.

What this does:
  1. Concatenates per-chromosome prediction parquets (if Step 3 was run
     in full mode) into <run-dir>/scores/egnexus_scores.parquet —
     the genome-wide deliverable.
  2. Concatenates per-chromosome held-out parquets into
     <run-dir>/eval/holdout_predictions.parquet.
  3. Runs canonical evaluation (model vs the same labels used to train it)
     and writes results to <run-dir>/eval/canonical/.
  4. Computes feature importance averaged across all trained boosters.

For evaluation against OTHER (pos, neg) label sets, use evaluate.py.

Required arguments:
    --run-dir  The run directory

Usage:
    python aggregate_and_eval.py --run-dir runs/my_first_run
"""

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

from _common import append_manifest
from evaluate import evaluate_predictions


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate per-chromosome egNexus outputs and run canonical LOCO eval")
    p.add_argument("--run-dir", required=True, help="Run directory")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    run_dir    = Path(args.run_dir)
    scores_dir = run_dir / "scores"
    eval_dir   = run_dir / "eval"
    models_dir = run_dir / "models"
    eval_dir.mkdir(parents=True, exist_ok=True)

    chrms = [f"chr{i}" for i in range(1, 23)]

    # 1. Aggregate genome-wide scores (if present)
    print("=== Aggregating genome-wide scores ===")
    parts = []
    for chrm in chrms:
        pq = scores_dir / f"{chrm}_predictions.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        parts.append(df)
        print(f"  {chrm}: {len(df):,} rows")
    if parts:
        all_scores = pd.concat(parts, ignore_index=True)
        out = scores_dir / "egnexus_scores.parquet"
        all_scores.to_parquet(out, index=False)
        print(f"  -> {out}  ({len(all_scores):,} total rows)")
    else:
        print("  no per-chromosome genome-wide score files found — skipping")
        print("  (this is normal for eval-only runs)")

    # 2. Aggregate held-out predictions
    print("\n=== Aggregating held-out predictions ===")
    parts = []
    for chrm in chrms:
        pq = eval_dir / f"{chrm}_holdout.parquet"
        if not pq.exists():
            print(f"  MISSING: {pq}")
            continue
        df = pd.read_parquet(pq)
        parts.append(df)
    holdouts = None
    if parts:
        holdouts = pd.concat(parts, ignore_index=True)
        out = eval_dir / "holdout_predictions.parquet"
        holdouts.to_parquet(out, index=False)
        print(f"  -> {out}  ({len(holdouts):,} total labeled rows)")

    # 3. Canonical eval
    if holdouts is not None and len(holdouts) > 0:
        print("\n=== Canonical LOCO evaluation (held-out vs training labels) ===")
        labels = holdouts[["chrm_gene_peak", "label"]]
        canonical_dir = eval_dir / "canonical"
        try:
            evaluate_predictions(
                preds_df  = holdouts,
                labels_df = labels,
                outdir    = canonical_dir,
                score_col = "score_mean",
                title     = "Canonical LOCO eval (held-out vs training labels)",
            )
            print(f"  outputs in {canonical_dir}")
        except Exception as e:
            print(f"  canonical eval failed: {e}")

    # 4. Feature importance
    print("\n=== Feature importance ===")
    train_pq = run_dir / "training_set.parquet"
    if not train_pq.exists():
        print(f"  training set not found — skipping")
    else:
        train_df = pd.read_parquet(train_pq)
        feature_cols = [c for c in train_df.columns
                        if c not in ("chrm_gene_peak", "label", "chr")]

        imp_sum = np.zeros(len(feature_cols), dtype=np.float64)
        n_models = 0
        for chrm in chrms:
            for seed in range(1, 6):
                mp = models_dir / chrm / f"seed{seed}.json"
                if not mp.exists():
                    continue
                model = xgb.XGBClassifier()
                model.load_model(str(mp))
                imp_sum += model.feature_importances_
                n_models += 1

        if n_models > 0:
            imp_mean = imp_sum / n_models
            imp_df = pd.DataFrame({
                "feature": feature_cols,
                "importance_mean": imp_mean,
            }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
            imp_df.to_csv(eval_dir / "feature_importance.csv", index=False)
            print(f"  averaged across {n_models} models")
            print(f"  top 10 features:")
            for _, r in imp_df.head(10).iterrows():
                print(f"    {r['feature']:<35} {r['importance_mean']:.4f}")
        else:
            print(f"  no models found — skipping")

    append_manifest(run_dir, {
        "step": "aggregate_and_eval",
        "wall_time_seconds": time.time() - t0,
    })

    print("\nAggregation complete.")
    print(f"For cross-evaluation against other label sets, use evaluate.py.")
    print(f"  python evaluate.py --scores {scores_dir / 'egnexus_scores.parquet'} \\")
    print(f"                     --pos labels/OTHER_pos.txt --neg labels/OTHER_neg.txt \\")
    print(f"                     --out {eval_dir / 'against_OTHER'}")


if __name__ == "__main__":
    main()
