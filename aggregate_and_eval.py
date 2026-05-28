#!/usr/bin/env python3
"""
Step 4: Aggregate per-chromosome outputs and compute final evaluation metrics.

Reads:
    scores/chrN_predictions.parquet    for N in 1..22
    eval/chrN_holdout.parquet           for N in 1..22
    models/chrN/seed{1..5}.json         (for feature importance)

Writes:
    scores/egnexus_scores.parquet       (consolidated genome-wide scores)
    eval/holdout_predictions.parquet    (consolidated held-out predictions)
    eval/per_chromosome_metrics.json    (AUROC, AUPRC per chromosome)
    eval/overall_metrics.json           (pooled LOCO metrics)
    eval/feature_importance.csv         (gain importance averaged across 110 models)
    eval/calibration.png                (calibration curve)

Usage:
    python aggregate_and_eval.py
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
import xgboost as xgb


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate and evaluate egNexus results")
    p.add_argument("--basedir", default="/data1/deyk/berk/egnexus")
    return p.parse_args()


def main():
    args = parse_args()
    basedir    = Path(args.basedir)
    scores_dir = basedir / "scores"
    eval_dir   = basedir / "eval"
    models_dir = basedir / "models"
    eval_dir.mkdir(parents=True, exist_ok=True)

    chrms = [f"chr{i}" for i in range(1, 23)]

    # ---------- Aggregate genome-wide scores (if present) ----------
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
        print("  no genome-wide score files found — skipping "
              "(this is normal for eval-only runs)")

    # ---------- Aggregate held-out predictions ----------
    print("\n=== Aggregating held-out predictions ===")
    parts = []
    for chrm in chrms:
        pq = eval_dir / f"{chrm}_holdout.parquet"
        if not pq.exists():
            print(f"  MISSING: {pq}")
            continue
        df = pd.read_parquet(pq)
        df["chr"] = chrm
        parts.append(df)
    holdouts = pd.concat(parts, ignore_index=True)
    out = eval_dir / "holdout_predictions.parquet"
    holdouts.to_parquet(out, index=False)
    print(f"  -> {out}  ({len(holdouts):,} total labeled rows)")

    # ---------- Per-chromosome metrics on LOCO held-out ----------
    print("\n=== Per-chromosome held-out metrics ===")
    per_chr = {}
    print(f"  {'chrom':<7} {'n':>5} {'pos':>4} {'AUROC':>7} {'AUPRC':>7}")
    for chrm in chrms:
        sub = holdouts[holdouts["chr"] == chrm]
        if len(sub) == 0:
            continue
        y = sub["label"].values
        s = sub["score_mean"].values
        if y.sum() in (0, len(y)):
            per_chr[chrm] = {
                "n": int(len(sub)), "n_pos": int(y.sum()),
                "AUROC": None, "AUPRC": None,
                "note": "single class present",
            }
            print(f"  {chrm:<7} {len(sub):>5} {int(y.sum()):>4}   N/A     N/A")
        else:
            per_chr[chrm] = {
                "n":     int(len(sub)),
                "n_pos": int(y.sum()),
                "AUROC": float(roc_auc_score(y, s)),
                "AUPRC": float(average_precision_score(y, s)),
            }
            print(f"  {chrm:<7} {len(sub):>5} {int(y.sum()):>4}  "
                  f"{per_chr[chrm]['AUROC']:.4f}  {per_chr[chrm]['AUPRC']:.4f}")
    with open(eval_dir / "per_chromosome_metrics.json", "w") as f:
        json.dump(per_chr, f, indent=2)

    # ---------- Pooled LOCO metrics ----------
    print("\n=== Pooled LOCO metrics ===")
    y_all = holdouts["label"].values
    s_all = holdouts["score_mean"].values
    pooled = {
        "n_total": int(len(holdouts)),
        "n_pos":   int(y_all.sum()),
        "n_neg":   int(len(y_all) - y_all.sum()),
        "AUROC":   float(roc_auc_score(y_all, s_all)),
        "AUPRC":   float(average_precision_score(y_all, s_all)),
        "Brier":   float(brier_score_loss(y_all, s_all)),
    }
    print(f"  total: {pooled['n_total']:,}  "
          f"pos: {pooled['n_pos']:,}  neg: {pooled['n_neg']:,}")
    print(f"  AUROC: {pooled['AUROC']:.4f}")
    print(f"  AUPRC: {pooled['AUPRC']:.4f}")
    print(f"  Brier: {pooled['Brier']:.4f}")
    with open(eval_dir / "overall_metrics.json", "w") as f:
        json.dump(pooled, f, indent=2)

    # ---------- Feature importance averaged across all 110 models ----------
    print("\n=== Feature importance (averaged across all booster seeds) ===")
    # Need feature names — get them from the training parquet
    train_df = pd.read_parquet(basedir / "training_set.parquet")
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
    imp_mean = imp_sum / n_models if n_models > 0 else imp_sum

    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance_mean": imp_mean,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    imp_df.to_csv(eval_dir / "feature_importance.csv", index=False)
    print(f"  averaged across {n_models} models")
    print(f"  top 10 features:")
    for _, r in imp_df.head(10).iterrows():
        print(f"    {r['feature']:<35} {r['importance_mean']:.4f}")

    # ---------- Calibration plot ----------
    print("\n=== Calibration plot ===")
    prob_true, prob_pred = calibration_curve(y_all, s_all, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(prob_pred, prob_true, "o-", label="egNexus")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("egNexus calibration (LOCO held-out)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_out = eval_dir / "calibration.png"
    fig.savefig(plot_out, dpi=150)
    plt.close(fig)
    print(f"  -> {plot_out}")

    print("\nAggregation and evaluation complete.")
    print(f"\nKey outputs:")
    print(f"  scores: {scores_dir / 'egnexus_scores.parquet'}")
    print(f"  eval:   {eval_dir / 'overall_metrics.json'}")
    print(f"          {eval_dir / 'per_chromosome_metrics.json'}")
    print(f"          {eval_dir / 'feature_importance.csv'}")
    print(f"          {eval_dir / 'calibration.png'}")


if __name__ == "__main__":
    main()
