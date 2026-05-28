#!/usr/bin/env python3
"""
evaluate.py — Compute classification metrics for a predictions file
against an arbitrary (pos, neg) label set.

Required arguments:
    --scores  Predictions parquet (must have chrm_gene_peak + a score column)
    --pos     Positive trios file
    --neg     Negative trios file
    --out     Output directory

The script:
    1. Inner-joins predictions with labels on chrm_gene_peak.
    2. Computes overall and per-chromosome AUROC, AUPRC, Brier.
    3. Writes calibration plot.
    4. Copies pos/neg files into <out>/labels/ for reproducibility.
    5. Writes <out>/manifest.json with provenance.

Two common use cases:

1. Cross-evaluation: evaluate genome-wide predictions from one training run
   against a different label set than the one used to train.

       python evaluate.py \\
           --scores runs/train_A/scores/egnexus_scores.parquet \\
           --pos    labels/B_pos.txt \\
           --neg    labels/B_neg.txt \\
           --out    runs/train_A/eval/against_B

2. Subset evaluation: evaluate LOCO held-out predictions against a subset of
   the training labels (e.g. high-confidence subset).

       python evaluate.py \\
           --scores runs/train_A/eval/holdout_predictions.parquet \\
           --pos    labels/high_conf_pos.txt \\
           --neg    labels/A_neg.txt \\
           --out    runs/train_A/eval/high_conf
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

from _common import copy_label_files, file_info, now_iso


def evaluate_predictions(preds_df, labels_df, outdir, score_col="score_mean", title=None):
    """
    Compute metrics and save outputs to outdir.

    Args:
        preds_df: DataFrame with ['chrm_gene_peak', score_col].
        labels_df: DataFrame with ['chrm_gene_peak', 'label'].
        outdir: output directory (created if needed).
        score_col: name of score column in preds_df.
        title: calibration plot title.

    Writes:
        outdir/overall_metrics.json
        outdir/per_chromosome_metrics.json
        outdir/calibration.png
        outdir/evaluation_table.parquet

    Returns:
        dict of overall metrics.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cols_needed = ["chrm_gene_peak", score_col]
    if "score_std" in preds_df.columns:
        cols_needed.append("score_std")
    merged = labels_df.merge(preds_df[cols_needed], on="chrm_gene_peak", how="inner")

    n_label_rows = len(labels_df)
    n_matched    = len(merged)
    n_missing    = n_label_rows - n_matched

    if n_missing > 0:
        print(f"  WARNING: {n_missing:,} label rows not found in predictions; "
              f"evaluating on {n_matched:,} matched rows")

    if n_matched == 0:
        raise ValueError("No label rows matched the predictions. Check that "
                         "trio format matches between labels and predictions.")

    merged["chr"] = merged["chrm_gene_peak"].str.split("_", n=1, expand=True)[0]
    y = merged["label"].values
    s = merged[score_col].values

    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("Only one class present — cannot compute metrics.")

    overall = {
        "n_total": int(n_matched),
        "n_pos":   int(y.sum()),
        "n_neg":   int(len(y) - y.sum()),
        "n_label_rows_total":                    int(n_label_rows),
        "n_label_rows_missing_from_predictions": int(n_missing),
        "AUROC":   float(roc_auc_score(y, s)),
        "AUPRC":   float(average_precision_score(y, s)),
        "Brier":   float(brier_score_loss(y, s)),
        "score_column": score_col,
    }

    print(f"  matched: {n_matched:,} rows  ({overall['n_pos']:,} pos, {overall['n_neg']:,} neg)")
    print(f"  AUROC: {overall['AUROC']:.4f}")
    print(f"  AUPRC: {overall['AUPRC']:.4f}")
    print(f"  Brier: {overall['Brier']:.4f}")

    with open(outdir / "overall_metrics.json", "w") as f:
        json.dump(overall, f, indent=2)

    # Per-chromosome metrics
    per_chr = {}
    chrms = sorted(
        merged["chr"].unique(),
        key=lambda c: int(c.replace("chr", "")) if c.replace("chr", "").isdigit() else 99,
    )
    for chrm in chrms:
        sub = merged[merged["chr"] == chrm]
        if len(sub) == 0:
            continue
        y_c = sub["label"].values
        s_c = sub[score_col].values
        if y_c.sum() == 0 or y_c.sum() == len(y_c):
            per_chr[chrm] = {
                "n": int(len(sub)), "n_pos": int(y_c.sum()),
                "AUROC": None, "AUPRC": None,
                "note": "single class present"
            }
        else:
            per_chr[chrm] = {
                "n":     int(len(sub)),
                "n_pos": int(y_c.sum()),
                "AUROC": float(roc_auc_score(y_c, s_c)),
                "AUPRC": float(average_precision_score(y_c, s_c)),
            }
    with open(outdir / "per_chromosome_metrics.json", "w") as f:
        json.dump(per_chr, f, indent=2)

    # Calibration plot
    prob_true, prob_pred = calibration_curve(y, s, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(prob_pred, prob_true, "o-", label="egNexus")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title or "Calibration")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "calibration.png", dpi=150)
    plt.close(fig)

    merged.to_parquet(outdir / "evaluation_table.parquet", index=False)

    return overall


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate predictions against a (pos, neg) label set")
    p.add_argument("--scores",    required=True, help="Predictions parquet")
    p.add_argument("--pos",       required=True, help="Positive trios file")
    p.add_argument("--neg",       required=True, help="Negative trios file")
    p.add_argument("--out",       required=True, help="Output directory")
    p.add_argument("--score-col", default=None,
                   help="Score column name (auto-detect from "
                        "['score_mean', 'egNexus', 'score'] if not given)")
    p.add_argument("--title",     default=None, help="Calibration plot title")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Loading predictions from {args.scores}")
    preds = pd.read_parquet(args.scores)
    print(f"  {len(preds):,} prediction rows")

    score_col = args.score_col
    if score_col is None:
        for c in ("score_mean", "egNexus", "score"):
            if c in preds.columns:
                score_col = c
                break
        if score_col is None:
            raise ValueError(f"No score column in {args.scores}. Columns: {list(preds.columns)}")
    print(f"  using score column: {score_col}")

    print(f"Loading positives from {args.pos}")
    pos = pd.read_csv(args.pos, sep="\t", header=None, names=["chrm_gene_peak"])
    print(f"  {len(pos):,} positive trios")

    print(f"Loading negatives from {args.neg}")
    neg = pd.read_csv(args.neg, sep="\t", header=None, names=["chrm_gene_peak"])
    print(f"  {len(neg):,} negative trios")

    pos["label"] = 1
    neg["label"] = 0
    labels = pd.concat([pos, neg], ignore_index=True)

    out_dir = Path(args.out)
    print(f"\nEvaluating into {out_dir} ...")
    overall = evaluate_predictions(
        preds_df  = preds,
        labels_df = labels,
        outdir    = out_dir,
        score_col = score_col,
        title     = args.title or f"Eval: {Path(args.pos).name} / {Path(args.neg).name}",
    )

    # Copy label files into the eval directory for full reproducibility
    _, _, pos_info, neg_info = copy_label_files(args.pos, args.neg, out_dir)
    print(f"\nCopied label files into {out_dir / 'labels'}/")

    # Manifest for this evaluation
    manifest = {
        "evaluation_dir": str(out_dir.resolve()),
        "created_at":     now_iso(),
        "inputs": {
            "scores":       file_info(args.scores),
            "pos":          pos_info,
            "neg":          neg_info,
            "score_column": score_col,
        },
        "overall_metrics": overall,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote manifest: {out_dir / 'manifest.json'}")
    print(f"\nDone — outputs in {out_dir}")


if __name__ == "__main__":
    main()
