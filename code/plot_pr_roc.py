#!/usr/bin/env python3
"""
Step 6: Compare canonical LOCO performance across training runs.

Reads each run's held-out predictions from
    runs/<run>/eval/holdout_predictions.parquet
(produced by Step 4, aggregate_and_eval.py) and draws PR and ROC curves for
all runs on one figure.

The plotting helpers here are also imported by evaluate.py (Step 5), which
uses them to draw one figure per eval config across its label sets.

Two modes:

BATCH MODE (recommended) — drive from a config:

    python code/plot_pr_roc.py --config configs/plot_compare.yaml

Example config:

    # configs/plot_compare.yaml
    name: label_definitions        # used in the figure title
    out:  comparisons/label_defs   # output directory
    runs:
      - 5-closest-neg
      - 5-closest-neg_exclusive
      - z-score
      - z-score-v2

ONE-OFF MODE — via CLI, no config:

    python code/plot_pr_roc.py \\
        --runs 5-closest-neg z-score \\
        --out  comparisons/quick

Writes:
    pr_roc_comparison.png    600 DPI raster
    pr_roc_comparison.pdf    vector, Arial embedded
    metrics_summary.csv      AUROC / AUPRC / baseline / counts / operating point
    manifest.json            inputs + outputs

OPERATING POINT AT A TARGET RECALL
    metrics_summary.csv also reports, per run, the score threshold that first
    reaches RECALL_TARGET (default 0.70) and the precision there:
        score_at_recall70      the cutoff to call a pair "connected"
        precision_at_recall70  precision achieved at that cutoff
    The threshold reported is the HIGHEST score still achieving at least the
    target recall, i.e. the strictest cutoff that keeps 70% of true positives.
    Both are None if the model never reaches the target recall.

OVERLAPPING LABEL SETS
    A trio may appear in both the pos and neg file (an intended, supported
    label design). In that case the run's held-out predictions contain that
    trio as two rows — label 1 and label 0 — with identical scores. Scoring
    both rows would pit the same prediction against opposite truths, forcing
    guaranteed errors that deflate AUROC/AUPRC. load_holdout() therefore
    collapses duplicate trios to one row each, POSITIVE winning, matching the
    rule used in evaluate.py. For non-overlapping runs this is a no-op.

NOTE ON INTERPRETATION
    AUPRC is only comparable across curves whose baselines (positive rate)
    match. Curves that differ in negative sampling have different baselines,
    so a higher AUPRC there reflects an easier label set, not a better model.
    AUROC is insensitive to the baseline but still depends on which negatives
    were chosen. The baseline is printed for every curve so the comparison can
    be read honestly. The same caveat applies to precision_at_recall70.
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
    precision_recall_curve, roc_curve,
    average_precision_score, roc_auc_score,
)

from _common import file_info, now_iso, load_config


# ---------------------------------------------------------------- style
# Okabe-Ito, colourblind-safe
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
           "#F0E442", "#000000"]
C_REF = "#999999"
DPI = 600

RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "axes.linewidth": 0.7,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "legend.handlelength": 1.3,
    "legend.borderaxespad": 0.4,
    "legend.labelspacing": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

SCORE_COL_CANDIDATES = ("score_mean", "egNexus", "score")

# Recall at which the reported operating point (score cutoff + precision) is taken.
RECALL_TARGET = 0.70
_RT = int(round(RECALL_TARGET * 100))
KEY_SCORE_AT = f"score_at_recall{_RT}"
KEY_PREC_AT  = f"precision_at_recall{_RT}"


# Optional: pin specific curves to fixed colors. Leave empty for the default
# sorted-order assignment. Fill in {name: "#hex"} to force a color for a
# particular run/label set (e.g. keep one model the same color across papers).
COLOR_OVERRIDES = {}


def assign_colors(names, palette=PALETTE, overrides=None):
    """Map each curve name to a color, deterministically and order-independently.

    Names are sorted, then colors are taken from the palette in sequence. This
    guarantees (a) the same set of names always gets the same colors, in both
    this script and evaluate.py, regardless of the order curves are passed, and
    (b) adjacent curves get distinct palette entries rather than the near-
    duplicate or colliding colors a hash could produce. COLOR_OVERRIDES pins
    specific names to fixed colors; everything else fills from the palette.
    """
    overrides = overrides or COLOR_OVERRIDES
    out, idx = {}, 0
    for name in sorted(names):
        if name in overrides:
            out[name] = overrides[name]
        else:
            out[name] = palette[idx % len(palette)]
            idx += 1
    return out


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(alpha=0.18, lw=0.4)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")


def detect_score_col(df, path):
    """Pick the score column, matching evaluate.py's precedence."""
    for c in SCORE_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"No score column in {path}. Columns: {list(df.columns)}")


def load_holdout(run, runs_dir=Path("runs")):
    """
    Load one run's held-out LOCO predictions, one row per trio.

    Overlapping label sets put a trio in the file twice (label 1 and label 0,
    identical scores). Duplicate trios are collapsed here with a POSITIVE-wins
    rule so metrics score each trio exactly once, consistent with
    evaluate.py. For non-overlapping runs nothing is collapsed.

    Returns (DataFrame, score_col, path) or raises FileNotFoundError.
    """
    run_dir = Path(runs_dir) / run
    ho_path = run_dir / "eval" / "holdout_predictions.parquet"

    if not run_dir.exists():
        available = sorted(p.name for p in Path(runs_dir).iterdir() if p.is_dir()) \
            if Path(runs_dir).exists() else []
        raise FileNotFoundError(
            f"Run directory {run_dir} does not exist.\n"
            f"  Available runs: {available if available else '(none)'}"
        )
    if not ho_path.exists():
        raise FileNotFoundError(
            f"{ho_path} not found.\n"
            f"  The run directory exists but held-out predictions were not "
            f"aggregated. Run Step 4 (aggregate_and_eval.py) for this run first."
        )

    df = pd.read_parquet(ho_path)
    score_col = detect_score_col(df, ho_path)
    for c in ("label", "chrm_gene_peak"):
        if c not in df.columns:
            raise ValueError(f"{ho_path} is missing required column {c!r}")

    # Collapse duplicate trios (positive wins), matching evaluate.py. A trio's
    # duplicate rows carry identical scores, so the retained row is correct.
    n_before = len(df)
    df = (df.sort_values("label", ascending=False)
            .drop_duplicates("chrm_gene_peak", keep="first")
            .reset_index(drop=True))
    n_collapsed = n_before - len(df)
    if n_collapsed > 0:
        print(f"  collapsed {n_collapsed:,} duplicate trio row(s) "
              f"(overlapping pos/neg intended; positive label wins)")

    return df, score_col, ho_path


def operating_point_at_recall(prec, rec, thresholds, target=RECALL_TARGET):
    """Score cutoff and precision at the first point reaching `target` recall.

    sklearn's precision_recall_curve returns recall in DECREASING order, with
    thresholds increasing and one shorter than prec/rec (its final point,
    recall=0/precision=1, has no threshold). Among points that have a
    threshold, the last one with recall >= target is the strictest cutoff that
    still retains `target` of the positives.

    Returns (score, precision), or (None, None) if target recall is never met.
    """
    n_thr = len(thresholds)
    if n_thr == 0:
        return None, None
    rec_t = np.asarray(rec[:n_thr], dtype=float)
    prec_t = np.asarray(prec[:n_thr], dtype=float)
    ok = np.flatnonzero(rec_t >= target)
    if ok.size == 0:
        return None, None
    i = int(ok[-1])
    return float(thresholds[i]), float(prec_t[i])


def compute_metrics(y, s):
    """AUROC / AUPRC / baseline / counts / operating point, plus the curves."""
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Only one class present - cannot compute metrics.")

    prec, rec, thresholds = precision_recall_curve(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    score_at, prec_at = operating_point_at_recall(prec, rec, thresholds)

    return {
        "n_total":  int(len(y)),
        "n_pos":    n_pos,
        "n_neg":    n_neg,
        "baseline": n_pos / len(y),
        "AUROC":    float(roc_auc_score(y, s)),
        "AUPRC":    float(average_precision_score(y, s)),
        KEY_SCORE_AT: score_at,
        KEY_PREC_AT:  prec_at,
        "_pr":      (rec, prec),
        "_roc":     (fpr, tpr),
    }


def plot_pr_roc(results, outdir, title=None, stem="pr_roc_comparison"):
    """
    Draw the PR + ROC comparison figure.

    Args:
        results: dict of curve_name -> metrics dict from compute_metrics.
                 Curves are drawn in sorted-name order; colors are keyed by
                 name (see assign_colors) so they are stable across figures.
        outdir:  output directory.
        title:   figure suptitle.
        stem:    output filename stem, without extension.

    Returns list of output paths.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with matplotlib.rc_context(RCPARAMS):
        fig, (ax_pr, ax_roc) = plt.subplots(
            1, 2, figsize=(7.2, 3.4), constrained_layout=True
        )

        color_map = assign_colors(results.keys())
        for name in sorted(results.keys()):
            m = results[name]
            color = color_map[name]
            rec, prec = m["_pr"]
            fpr, tpr = m["_roc"]

            ax_pr.plot(rec, prec, lw=1.4, color=color,
                       label=f"{name}  {m['AUPRC']:.3f}")
            ax_pr.axhline(m["baseline"], color=color, ls=":", lw=0.7, alpha=0.8)
            ax_roc.plot(fpr, tpr, lw=1.4, color=color,
                        label=f"{name}  {m['AUROC']:.3f}")

        # mark the target recall the reported operating point is taken at
        ax_pr.axvline(RECALL_TARGET, color=C_REF, ls="--", lw=0.7, alpha=0.9)

        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title("Precision-recall", loc="left", fontweight="bold")
        ax_pr.legend(title="AUPRC", loc="lower left", alignment="left")
        _style_axis(ax_pr)

        ax_roc.plot([0, 1], [0, 1], ls="--", lw=0.7, color=C_REF)
        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.set_title("ROC", loc="left", fontweight="bold")
        ax_roc.legend(title="AUROC", loc="lower right", alignment="left")
        _style_axis(ax_roc)

        fig.suptitle(title or "Canonical LOCO evaluation",
                     x=0.01, ha="left", fontsize=10, fontweight="bold")

        png = outdir / f"{stem}.png"
        pdf = outdir / f"{stem}.pdf"
        fig.savefig(png, dpi=DPI)
        fig.savefig(pdf)
        plt.close(fig)

    print(f"  wrote {png}")
    print(f"  wrote {pdf}")
    return [png, pdf]


def warn_if_baselines_differ(results):
    """Print a note when AUPRC is not comparable across the plotted curves."""
    baselines = {round(m["baseline"], 4) for m in results.values()}
    if len(baselines) > 1:
        print("NOTE: baselines differ across curves, so AUPRC is not comparable "
              "between them.\n      A higher AUPRC on a higher baseline may only "
              "mean an easier label set.")
        return True
    return False


def _fmt(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def print_summary(results, label="run"):
    """Print the metrics table, with the baseline shown for every curve."""
    width = 100
    print("\n" + "-" * width)
    print(f"{label:<28}{'n':>10}{'pos':>8}{'baseline':>10}{'AUPRC':>10}{'AUROC':>10}"
          f"{f'score@r{_RT}':>13}{f'prec@r{_RT}':>11}")
    print("-" * width)
    for name in sorted(results.keys()):
        m = results[name]
        print(f"{name:<28}{m['n_total']:>10,}{m['n_pos']:>8,}"
              f"{m['baseline']:>10.3f}{m['AUPRC']:>10.3f}{m['AUROC']:>10.3f}"
              f"{_fmt(m[KEY_SCORE_AT], 4):>13}{_fmt(m[KEY_PREC_AT]):>11}")
    print("-" * width)
    print(f"score@r{_RT} = strictest score cutoff still retaining {_RT}% of positives; "
          f"prec@r{_RT} = precision there.")
    warn_if_baselines_differ(results)


def run_comparison(runs, out_dir, runs_dir="runs", title=None):
    """Load runs, compute metrics, plot, write summary + manifest."""
    out_dir = Path(out_dir)
    results = {}
    inputs = {}

    for run in runs:
        print(f"\n--- {run} ---")
        try:
            df, score_col, ho_path = load_holdout(run, runs_dir)
        except FileNotFoundError as e:
            print(f"  SKIPPED: {e}")
            continue

        print(f"  {len(df):,} held-out labeled trios  (score column: {score_col})")
        try:
            m = compute_metrics(df["label"].values, df[score_col].values)
        except ValueError as e:
            print(f"  SKIPPED: {e}")
            continue

        print(f"  pos {m['n_pos']:,}  neg {m['n_neg']:,}  baseline {m['baseline']:.3f}")
        print(f"  AUPRC {m['AUPRC']:.4f}   AUROC {m['AUROC']:.4f}")
        if m[KEY_SCORE_AT] is None:
            print(f"  never reaches {RECALL_TARGET:.0%} recall — operating point n/a")
        else:
            print(f"  at {RECALL_TARGET:.0%} recall: score >= {m[KEY_SCORE_AT]:.4f}, "
                  f"precision {m[KEY_PREC_AT]:.4f}")

        m["score_column"] = score_col
        results[run] = m
        inputs[run] = {**file_info(ho_path), "score_column": score_col}

    if not results:
        raise SystemExit("No usable runs found - nothing to plot.")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nPlotting {len(results)} run(s) into {out_dir} ...")
    figs = plot_pr_roc(results, out_dir, title=title)
    print_summary(results, label="run")

    # Metrics table
    summary_rows = [
        {"run": name, **{k: v for k, v in results[name].items() if not k.startswith("_")}}
        for name in sorted(results.keys())
    ]
    csv_path = out_dir / "metrics_summary.csv"
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")

    manifest = {
        "step": "plot_pr_roc",
        "comparison_dir": str(out_dir.resolve()),
        "created_at": now_iso(),
        "recall_target": RECALL_TARGET,
        "inputs": inputs,
        "outputs": {
            "figures": [str(p) for p in figs],
            "metrics_summary": str(csv_path),
        },
        "metrics": summary_rows,
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path}")

    return results


def parse_args():
    p = argparse.ArgumentParser(
        description="Compare canonical LOCO PR/ROC curves across training runs"
    )
    p.add_argument("--config", default=None, help="Plot config YAML (batch mode)")
    p.add_argument("--runs", nargs="+", default=None,
                   help="Run names to compare (one-off mode)")
    p.add_argument("--out", default=None, help="Output directory (one-off mode)")
    p.add_argument("--runs-dir", default="runs", help="Root of run directories")
    p.add_argument("--title", default=None, help="Figure title override")
    return p.parse_args()


def main():
    args = parse_args()

    if args.config:
        config = load_config(args.config)
        if "runs" not in config:
            raise KeyError("Plot config must have a 'runs' key listing run names")
        if not isinstance(config["runs"], list) or not config["runs"]:
            raise ValueError("'runs' must be a non-empty list of run names")

        name = config.get("name", "pr_roc")
        out_dir = config.get("out", f"comparisons/{name}")
        runs_dir = config.get("runs_dir", args.runs_dir)
        title = args.title or config.get(
            "title", f"Canonical LOCO evaluation: {name}"
        )

        print(f"Plot config: {args.config}")
        print(f"Runs to compare: {len(config['runs'])}")
        run_comparison(config["runs"], out_dir, runs_dir=runs_dir, title=title)

    else:
        missing = [k for k in ("runs", "out") if getattr(args, k) is None]
        if missing:
            raise SystemExit(
                f"Either --config OR --runs/--out must be provided. "
                f"Missing: {', '.join('--' + m.replace('_', '-') for m in missing)}"
            )
        run_comparison(args.runs, args.out, runs_dir=args.runs_dir,
                       title=args.title or "Canonical LOCO evaluation")

    print("\nDone.")


if __name__ == "__main__":
    main()