#!/usr/bin/env python3
"""
Step 5: Evaluate a training run's predictions against one or more (pos, neg)
label sets.

Two modes:

BATCH MODE (recommended) — drive multiple evaluations from one config:

    python code/evaluate.py --config configs/eval_compare.yaml

The eval config names a training run to evaluate, then lists multiple
label sets to compare against. Each label set produces its own
runs/<train_run>/eval/<name>/ directory with metrics + calibration plot,
and all label sets are drawn together on one PR/ROC figure.
Example config:

    # configs/eval_compare.yaml
    train_run: train_strict       # uses runs/train_strict/scores/egnexus_scores.parquet
    name: strict_vs_lenient       # optional; names the combined figure
    label_sets:
      - name: strict
        pos: labels/strict_pos.txt
        neg: labels/strict_neg.txt
      - name: lenient
        pos: labels/lenient_pos.txt
        neg: labels/lenient_neg.txt
      - name: other
        pos: labels/other_pos.txt
        neg: labels/other_neg.txt

ONE-OFF MODE — single eval via CLI, no config:

    python code/evaluate.py \\
        --scores runs/train_strict/scores/egnexus_scores.parquet \\
        --pos    labels/lenient_pos.txt \\
        --neg    labels/lenient_neg.txt \\
        --out    runs/train_strict/eval/against_lenient

Each evaluation writes:
    overall_metrics.json     AUROC, AUPRC, Brier, counts
    per_chromosome_metrics.json
    calibration.png
    evaluation_table.parquet
    manifest.json            inputs + outputs for that eval
    labels/{pos,neg}.txt     copies of the pos/neg used

Batch mode additionally writes, at runs/<train_run>/eval/:
    pr_roc_<name>.png/.pdf   all label sets on one PR panel and one ROC panel
    summary.json

OVERLAPPING LABEL SETS
    A trio may appear in BOTH the pos and neg file (this is an intended,
    supported label design). For metrics, each trio must be scored exactly
    ONCE, otherwise the label/score self-merge multiplies rows (2x2 for a
    trio duplicated on both sides) and forces guaranteed errors that deflate
    AUPRC and inflate the baseline. This module resolves overlaps with a
    POSITIVE-WINS rule: after merging labels with scores, duplicate trios are
    collapsed to a single row keeping the maximum label (1 over 0). A trio's
    duplicate rows carry identical scores (same features -> same prediction),
    so the retained row's score is correct. For non-overlapping label sets
    this is a no-op.

NOTE ON INTERPRETATION
    The combined figure is ONE MODEL scored against SEVERAL label sets. Those
    label sets generally have different baselines (positive rates), and AUPRC
    is not comparable across different baselines: a higher AUPRC on a higher
    baseline may only mean an easier label set. The figure and the summary
    table both print the baseline per label set, and a warning is emitted when
    they differ. To compare label DEFINITIONS against each other, hold the
    eval label set fixed and vary the training run instead, i.e. run this
    script once per train_run with an identical label_sets block and read the
    results per label set.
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

from _common import copy_label_files, file_info, now_iso, load_config
from plot_pr_roc import (
    compute_metrics,
    plot_pr_roc as draw_pr_roc,
    warn_if_baselines_differ,
)


def evaluate_predictions(preds_df, labels_df, outdir, score_col="score_mean", title=None):
    """
    Compute metrics, save outputs, return (overall metrics dict, merged table).

    Overlapping label sets are supported: if a trio appears in both pos and
    neg (and/or is duplicated in the predictions), it is collapsed to a single
    row after merging, POSITIVE label winning. A trio's duplicate rows share
    the same score (identical features -> identical prediction), so the
    retained row carries the correct score. For non-overlapping label sets no
    rows are collapsed.

    The merged table has ['chrm_gene_peak', 'label', score_col, 'chr'] with one
    row per trio and is returned so callers can draw combined figures without
    re-merging.

    Args:
        preds_df: DataFrame with ['chrm_gene_peak', score_col].
        labels_df: DataFrame with ['chrm_gene_peak', 'label'].
        outdir: output directory.
        score_col: name of score column in preds_df.
        title: calibration plot title.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cols_needed = ["chrm_gene_peak", score_col]
    if "score_std" in preds_df.columns:
        cols_needed.append("score_std")
    merged = labels_df.merge(preds_df[cols_needed], on="chrm_gene_peak", how="inner")

    # --- Collapse duplicate trios to one row each (POSITIVE wins) -------------
    # A trio in both pos and neg (intended overlap), or duplicated in the
    # predictions file, otherwise produces multiple merged rows for the same
    # trio. Sort label descending and keep the first occurrence per trio so a
    # trio that is positive anywhere is scored as positive exactly once.
    n_rows_before_dedup = len(merged)
    merged = (merged.sort_values("label", ascending=False)
                    .drop_duplicates("chrm_gene_peak", keep="first")
                    .reset_index(drop=True))
    n_collapsed = n_rows_before_dedup - len(merged)

    n_unique_label_trios = int(labels_df["chrm_gene_peak"].nunique())
    n_matched = len(merged)
    n_missing = n_unique_label_trios - n_matched

    if n_collapsed > 0:
        print(f"  collapsed {n_collapsed:,} duplicate row(s) to one per trio "
              f"(overlapping pos/neg intended; positive label wins)")
    if n_missing > 0:
        print(f"  WARNING: {n_missing:,} label trio(s) not found in predictions; "
              f"evaluating on {n_matched:,} matched trios")

    if n_matched == 0:
        raise ValueError("No label rows matched the predictions.")

    merged["chr"] = merged["chrm_gene_peak"].str.split("_", n=1, expand=True)[0]
    y = merged["label"].values
    s = merged[score_col].values

    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("Only one class present — cannot compute metrics.")

    overall = {
        "n_total": int(n_matched),
        "n_pos":   int(y.sum()),
        "n_neg":   int(len(y) - y.sum()),
        "baseline": float(y.sum()) / len(y),
        "n_unique_label_trios":                    n_unique_label_trios,
        "n_label_trios_missing_from_predictions":  int(n_missing),
        "n_duplicate_rows_collapsed":              int(n_collapsed),
        "AUROC":   float(roc_auc_score(y, s)),
        "AUPRC":   float(average_precision_score(y, s)),
        "Brier":   float(brier_score_loss(y, s)),
        "score_column": score_col,
    }

    print(f"  matched: {n_matched:,} trios  ({overall['n_pos']:,} pos, {overall['n_neg']:,} neg)")
    print(f"  baseline: {overall['baseline']:.4f}")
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

    return overall, merged


def run_single_eval(scores_path, pos_path, neg_path, out_dir, score_col=None, title=None):
    """
    One evaluation: load files, compute metrics, copy labels, write manifest.

    Returns (overall metrics dict, merged table).
    """
    print(f"\nLoading predictions from {scores_path}")
    preds = pd.read_parquet(scores_path)
    print(f"  {len(preds):,} prediction rows")

    if score_col is None:
        for c in ("score_mean", "egNexus", "score"):
            if c in preds.columns:
                score_col = c
                break
        if score_col is None:
            raise ValueError(f"No score column in {scores_path}. Columns: {list(preds.columns)}")
    print(f"  using score column: {score_col}")

    print(f"Loading positives from {pos_path}")
    pos = pd.read_csv(pos_path, sep="\t", header=None, names=["chrm_gene_peak"])
    print(f"  {len(pos):,} positive pairs")

    print(f"Loading negatives from {neg_path}")
    neg = pd.read_csv(neg_path, sep="\t", header=None, names=["chrm_gene_peak"])
    print(f"  {len(neg):,} negative pairs")

    pos["label"] = 1
    neg["label"] = 0
    labels = pd.concat([pos, neg], ignore_index=True)

    out_dir = Path(out_dir)
    print(f"\nEvaluating into {out_dir} ...")
    overall, merged = evaluate_predictions(
        preds_df  = preds,
        labels_df = labels,
        outdir    = out_dir,
        score_col = score_col,
        title     = title or f"Eval: {Path(pos_path).name} / {Path(neg_path).name}",
    )

    _, _, pos_info, neg_info = copy_label_files(pos_path, neg_path, out_dir)
    print(f"  copied labels into {out_dir / 'labels'}/")

    manifest = {
        "evaluation_dir": str(out_dir.resolve()),
        "created_at":     now_iso(),
        "inputs": {
            "scores":       file_info(scores_path),
            "pos":          pos_info,
            "neg":          neg_info,
            "score_column": score_col,
        },
        "overall_metrics": overall,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return overall, merged


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate predictions against (pos, neg) label sets")
    # Batch mode
    p.add_argument("--config", default=None, help="Eval config YAML (batch mode)")
    # One-off mode
    p.add_argument("--scores", default=None, help="Predictions parquet (one-off mode)")
    p.add_argument("--pos",    default=None, help="Positive pairs file (one-off mode)")
    p.add_argument("--neg",    default=None, help="Negative pairs file (one-off mode)")
    p.add_argument("--out",    default=None, help="Output directory (one-off mode)")
    p.add_argument("--score-col", default=None, help="Score column name (auto-detect if omitted)")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip the combined PR/ROC figure (batch mode)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.config:
        # Batch mode: drive multiple evals from a config
        config = load_config(args.config)
        if "train_run" not in config or "label_sets" not in config:
            raise KeyError("Eval config must have 'train_run' and 'label_sets' keys")

        train_run = config["train_run"]
        train_dir = Path("runs") / train_run
        scores_path = train_dir / "scores" / "egnexus_scores.parquet"

        # Distinguish "directory doesn't exist" from "scores not produced"
        if not train_dir.exists():
            available = sorted(p.name for p in Path("runs").iterdir() if p.is_dir()) \
                if Path("runs").exists() else []
            raise FileNotFoundError(
                f"Training run directory {train_dir} does not exist.\n"
                f"  The 'train_run' value in your eval config ({train_run!r}) "
                f"must match the run_name of a training run that has already "
                f"been trained.\n"
                f"  Available trained runs: {available if available else '(none)'}\n"
                f"  If this is the first time setting up, run Steps 1-4 "
                f"with a training config whose run_name is {train_run!r} first."
            )
        if not scores_path.exists():
            raise FileNotFoundError(
                f"{scores_path} not found.\n"
                f"  The run directory exists but no genome-wide scores were "
                f"produced. This usually means Step 3 was run in --eval-only "
                f"mode (which skips genome-wide prediction) or Step 4 "
                f"(aggregate_and_eval.py) hasn't been run yet.\n"
                f"  To fix: re-run Step 3 in FULL mode (no --eval-only), then "
                f"run Step 4 to aggregate, then re-try this evaluation."
            )

        # Figure name: config 'name' key, else the config filename stem.
        # Keeps figures from different eval configs on the same run distinct.
        fig_name = config.get("name", Path(args.config).stem)

        print(f"Eval config: {args.config}")
        print(f"Training run: {train_run}")
        print(f"Scores: {scores_path}")
        print(f"Label sets to evaluate against: {len(config['label_sets'])}")

        summary = []
        curves = {}
        for ls in config["label_sets"]:
            for k in ("name", "pos", "neg"):
                if k not in ls:
                    raise KeyError(f"Each label_sets entry must have 'name', 'pos', 'neg'; got {ls}")
            name = ls["name"]
            out_dir = train_dir / "eval" / name
            print(f"\n--- Eval '{name}' ---")
            try:
                overall, merged = run_single_eval(
                    scores_path = scores_path,
                    pos_path    = ls["pos"],
                    neg_path    = ls["neg"],
                    out_dir     = out_dir,
                    score_col   = args.score_col,
                    title       = f"{train_run} vs {name}",
                )
                summary.append({
                    "name":     name,
                    "AUROC":    overall["AUROC"],
                    "AUPRC":    overall["AUPRC"],
                    "Brier":    overall["Brier"],
                    "baseline": overall["baseline"],
                    "n":        overall["n_total"],
                    "out":      str(out_dir),
                })
                curves[name] = compute_metrics(
                    merged["label"].values,
                    merged[overall["score_column"]].values,
                )
            except Exception as e:
                print(f"  FAILED: {e}")
                summary.append({"name": name, "error": str(e)})

        # Summary table
        print(f"\n========= Summary: {train_run} vs {len(summary)} label sets =========")
        print(f"{'eval set':<20} {'AUROC':>7} {'AUPRC':>7} {'Brier':>7} "
              f"{'baseline':>9} {'n':>10}")
        for s in summary:
            if "error" in s:
                print(f"{s['name']:<20} ERROR: {s['error']}")
            else:
                print(f"{s['name']:<20} {s['AUROC']:>7.4f} {s['AUPRC']:>7.4f} "
                      f"{s['Brier']:>7.4f} {s['baseline']:>9.4f} {s['n']:>10,}")

        if curves:
            warn_if_baselines_differ(curves)

        # Combined PR/ROC figure across all label sets
        figs = []
        if curves and not args.no_plot:
            print(f"\n=== Combined PR/ROC across {len(curves)} label set(s) ===")
            figs = draw_pr_roc(
                curves,
                train_dir / "eval",
                title=f"{train_run} vs {len(curves)} label set"
                      f"{'s' if len(curves) != 1 else ''}",
                stem=f"pr_roc_{fig_name}",
            )
        elif not curves:
            print("\nNo successful evaluations — skipping combined figure.")

        # Write summary at the train run's eval/ dir
        summary_path = train_dir / "eval" / "summary.json"
        with open(summary_path, "w") as f:
            json.dump({
                "train_run": train_run,
                "scores":    str(scores_path),
                "config":    str(Path(args.config).resolve()),
                "created_at": now_iso(),
                "evaluations": summary,
                "figures":    [str(p) for p in figs],
            }, f, indent=2)
        print(f"\nWrote summary: {summary_path}")

    else:
        # One-off mode: --scores --pos --neg --out
        missing = [k for k in ("scores", "pos", "neg", "out") if getattr(args, k) is None]
        if missing:
            raise SystemExit(
                f"Either --config OR --scores/--pos/--neg/--out must be provided. "
                f"Missing: {', '.join('--' + m for m in missing)}"
            )
        run_single_eval(
            scores_path = args.scores,
            pos_path    = args.pos,
            neg_path    = args.neg,
            out_dir     = args.out,
            score_col   = args.score_col,
        )
        print(f"\nDone — outputs in {args.out}")


if __name__ == "__main__":
    main()