#!/usr/bin/env python3
"""
Score a NEW feature matrix with an already-trained egNexus run.

Scoring modes
-------------
loco (default)
    A peak on chrN is scored by the 5 seed models trained with chrN held out
    (runs/<run>/models/chrN/seed{1..5}.json), then averaged. ES and DE are
    different cells but the SAME genome, so many chrm_gene_peak trios are
    identical to rows the model trained on; chromosome-matching keeps those
    predictions leakage-free, exactly as the run's own genome-wide scores are.

all
    Every model in the run (22 chrs x 5 seeds = 110) predicts every row and
    all predictions are averaged. Larger ensemble, but a chrN row is then
    scored partly by models that trained on chrN. ~22x slower. Opt in only if
    you specifically want the full ensemble and accept that.

Features
--------
The feature list is taken from the trained run itself (its manifest's
feature_selection if present, else the columns of its training_set.parquet),
so an egnexus-lite run automatically scores using only its own features. The
script fails loudly if the new matrix is missing any of them.

Output
------
<out>.parquet   chrm_gene_peak, score_mean, score_std
<out>.txt       chrm_gene_peak, egNexus        (TSV, same layout as the
                pipeline's per-chromosome score files)

Usage
-----
    python code/predict_new_data.py \\
        --run  5-closest-neg-lite \\
        --feat /path/to/es/egNexus_featureset.txt \\
        --out  runs/5-closest-neg-lite/scores/es_predictions
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


ID_COLS = ("chrm_gene_peak", "label", "chr")
N_SEEDS = 5


def parse_args():
    p = argparse.ArgumentParser(
        description="Score a new feature matrix with a trained egNexus run")
    p.add_argument("--run", required=True,
                   help="Run name (under runs/) or a path to the run directory")
    p.add_argument("--feat", required=True, help="New feature matrix TSV")
    p.add_argument("--out", required=True,
                   help="Output path stem (.parquet and .txt are appended)")
    p.add_argument("--runs-dir", default="runs", help="Root of run directories")
    p.add_argument("--mode", choices=("loco", "all"), default="loco",
                   help="loco: chromosome-matched models (default). "
                        "all: average every model in the run (~22x slower)")
    p.add_argument("--n-jobs", type=int, default=4)
    return p.parse_args()


def resolve_run_dir(run, runs_dir):
    p = Path(run)
    if p.is_dir():
        return p
    p = Path(runs_dir) / run
    if not p.is_dir():
        available = sorted(x.name for x in Path(runs_dir).iterdir() if x.is_dir()) \
            if Path(runs_dir).is_dir() else []
        raise FileNotFoundError(
            f"Run directory not found for {run!r}.\n"
            f"  Looked at: {Path(run)} and {p}\n"
            f"  Available runs: {available if available else '(none)'}")
    return p


def get_feature_cols(run_dir):
    """Feature list the run was trained on: manifest first, parquet fallback."""
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        try:
            with open(manifest) as f:
                records = json.load(f)
            if isinstance(records, dict):
                records = [records]
            for rec in reversed(records):
                fs = rec.get("feature_selection")
                if fs and fs.get("features"):
                    print(f"  feature list from manifest "
                          f"(mode='{fs.get('mode', '?')}'): {len(fs['features'])} features")
                    return list(fs["features"])
        except (json.JSONDecodeError, AttributeError, TypeError):
            print("  manifest unreadable; falling back to training_set.parquet")

    train_path = run_dir / "training_set.parquet"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Cannot determine features: no usable manifest and {train_path} missing.")
    cols = pd.read_parquet(train_path).columns
    feats = [c for c in cols if c not in ID_COLS]
    print(f"  feature list from training_set.parquet: {len(feats)} features")
    return feats


def load_models(run_dir, chrms, n_jobs):
    """Load saved boosters. Returns {chrm_str: [model, ...]}."""
    models = {}
    for chrm in chrms:
        mdir = run_dir / "models" / chrm
        if not mdir.is_dir():
            continue
        seeds = []
        for s in range(1, N_SEEDS + 1):
            mpath = mdir / f"seed{s}.json"
            if not mpath.exists():
                continue
            m = xgb.XGBClassifier()
            m.load_model(str(mpath))
            m.set_params(n_jobs=n_jobs)
            seeds.append(m)
        if seeds:
            models[chrm] = seeds
    return models


def main():
    args = parse_args()
    t0 = time.time()

    run_dir = resolve_run_dir(args.run, args.runs_dir)
    print(f"Run dir: {run_dir}")
    print(f"Mode:    {args.mode}")

    print("\nResolving the run's feature list ...")
    feature_cols = get_feature_cols(run_dir)

    # ---- load the new feature matrix (only the columns we need) ----
    print(f"\nLoading new feature matrix from {args.feat}")
    header = pd.read_csv(args.feat, sep="\t", nrows=0).columns.tolist()
    missing = [c for c in ["chrm_gene_peak"] + feature_cols if c not in header]
    if missing:
        raise KeyError(
            f"New matrix is missing columns the model needs: {missing}\n"
            f"  matrix has: {header}")
    extra = [c for c in header if c not in ID_COLS and c not in feature_cols]
    if extra:
        print(f"  note: {len(extra)} column(s) in the new matrix are unused by "
              f"this model: {extra}")

    feat = pd.read_csv(args.feat, sep="\t",
                       usecols=["chrm_gene_peak"] + feature_cols)
    print(f"  {len(feat):,} rows x {len(feature_cols)} features")

    feat["chr"] = feat["chrm_gene_peak"].str.split("_", n=1, expand=True)[0]
    present = sorted(feat["chr"].unique(),
                     key=lambda c: int(c.replace("chr", ""))
                     if c.replace("chr", "").isdigit() else 99)
    print(f"  chromosomes present: {len(present)}")

    # ---- load models ----
    all_chrms = [f"chr{i}" for i in range(1, 23)]
    print(f"\nLoading models from {run_dir/'models'} ...")
    wanted = all_chrms if args.mode == "all" else [c for c in present if c in all_chrms]
    models = load_models(run_dir, wanted, args.n_jobs)
    n_models = sum(len(v) for v in models.values())
    if n_models == 0:
        raise FileNotFoundError(
            f"No models found under {run_dir/'models'}. Has Step 3 been run?")
    print(f"  loaded {n_models} model(s) across {len(models)} chromosome fold(s)")

    score_mean = np.full(len(feat), np.nan, dtype=np.float64)
    score_std = np.full(len(feat), np.nan, dtype=np.float64)

    if args.mode == "loco":
        unscored = [c for c in present if c not in models]
        if unscored:
            n_un = int(feat["chr"].isin(unscored).sum())
            print(f"  WARNING: no fold models for {unscored} "
                  f"({n_un:,} rows will be left unscored / NaN)")

        for chrm in present:
            if chrm not in models:
                continue
            mask = (feat["chr"] == chrm).to_numpy()
            X = feat.loc[mask, feature_cols]
            seeds = models[chrm]
            preds = np.column_stack(
                [m.predict_proba(X)[:, 1] for m in seeds]).astype(np.float64)
            score_mean[mask] = preds.mean(axis=1)
            score_std[mask] = preds.std(axis=1)
            print(f"  {chrm}: {mask.sum():,} rows scored by {len(seeds)} model(s)")
    else:  # all
        flat = [m for seeds in models.values() for m in seeds]
        print(f"  averaging {len(flat)} models over all {len(feat):,} rows "
              f"(this is the slow path) ...")
        X = feat[feature_cols]
        acc = np.zeros((len(feat), len(flat)), dtype=np.float32)
        for i, m in enumerate(flat):
            acc[:, i] = m.predict_proba(X)[:, 1]
            if (i + 1) % 10 == 0 or (i + 1) == len(flat):
                print(f"    {i+1}/{len(flat)} models ({time.time()-t0:.0f}s)")
        score_mean = acc.mean(axis=1).astype(np.float64)
        score_std = acc.std(axis=1).astype(np.float64)

    n_scored = int(np.isfinite(score_mean).sum())
    print(f"\nScored {n_scored:,} / {len(feat):,} rows")

    # ---- write outputs ----
    out_stem = Path(args.out)
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    out_df = pd.DataFrame({
        "chrm_gene_peak": feat["chrm_gene_peak"].values,
        "score_mean":     score_mean,
        "score_std":      score_std,
    })
    pq_out = out_stem.with_suffix(".parquet")
    out_df.to_parquet(pq_out, index=False)
    print(f"Wrote {pq_out}")

    tsv_out = out_stem.with_suffix(".txt")
    out_df[["chrm_gene_peak", "score_mean"]].rename(
        columns={"score_mean": "egNexus"}).to_csv(tsv_out, sep="\t", index=False)
    print(f"Wrote {tsv_out}")

    # ---- provenance ----
    meta = {
        "created_at":   pd.Timestamp.now(tz="UTC").isoformat(),
        "run_dir":      str(run_dir.resolve()),
        "mode":         args.mode,
        "new_feat":     str(Path(args.feat).resolve()),
        "n_rows":       int(len(feat)),
        "n_rows_scored": n_scored,
        "n_models_used": n_models,
        "feature_cols": feature_cols,
        "outputs":      {"parquet": str(pq_out), "tsv": str(tsv_out)},
    }
    meta_out = out_stem.parent / f"{out_stem.name}_manifest.json"
    with open(meta_out, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {meta_out}")

    print(f"\nSummary of score_mean:")
    s = pd.Series(score_mean).describe()
    for k in ("count", "mean", "std", "min", "25%", "50%", "75%", "max"):
        print(f"  {k:<6} {s[k]:.4f}" if k != "count" else f"  {k:<6} {int(s[k]):,}")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()