#!/usr/bin/env python3
"""
Step 1: Build the labeled training set from POS/NEG label files
+ the feature matrix.

Reads everything from a YAML config file. Expected config keys:

    run_name: train_strict             # run dir will be runs/<run_name>/
    feat: data/feature_matrix.txt      # path to feature matrix TSV
    pos:  labels/strict_pos.txt        # path to positives
    neg:  labels/strict_neg.txt        # path to negatives

Optional:

    features: lite                     # feature subset (see below). Omit to
                                       # use every feature in the matrix.

`features` selects which feature columns go into training_set.parquet, which
is how egnexus-lite models are built: because hpo.py and loco_train_predict.py
both derive their feature columns from whatever is in training_set.parquet,
subsetting here is the ONLY change needed — the rest of the pipeline follows
automatically. Accepts either:
    * the string "lite"  -> the multiome-only feature set (LITE_MULTIOME below)
    * an explicit YAML list of column names
Omit the key entirely to keep all features (the "all" model).

The script:
    1. Reads pos, neg, and the feature matrix paths from the config.
    2. Inner-joins labels with features on chrm_gene_peak.
    3. Optionally subsets to the requested feature columns.
    4. Writes <run-dir>/training_set.parquet.
    5. Copies pos and neg files into <run-dir>/labels/ for reproducibility.
    6. Copies the config itself into <run-dir>/config.yaml.
    7. Appends a record to <run-dir>/manifest.json.

Usage:
    python code/prepare_training_data.py --config configs/train_strict.yaml
"""

import argparse
import time
from pathlib import Path
import pandas as pd

from _common import (
    append_manifest, copy_label_files, copy_config_file,
    file_info, load_config, require_keys, resolve_run_dir,
)


# egnexus-lite: multiome-only feature subset (RNA + ATAC single-cell derived).
# Selected via `features: lite` in the config.
LITE_MULTIOME = [
    "distance", "normalized_atac_prom", "ABC.Score", "ABC.Score.Numerator",
    "numCandidateEnhGene", "sumNearbyEnhancers", "numTSSEnhGene",
    "numNearbyEnhancers", "Kendall", "is_ubiquitous_uniform",
    "powerlaw_contact", "powerlaw.Score.Numerator", "powerlaw.Score",
    "ARC.E2G.Score", "activity_base", "normalized_atac_enh",
    "TargetGenePromoterActivityQuantile", "sig_signac", "score_signac",
    "sig_archr", "Score_archr",
]

# Named subsets you can reference by string in the `features` config key.
NAMED_FEATURE_SETS = {
    "lite": LITE_MULTIOME,
}

ID_COLS = ["chrm_gene_peak", "label", "chr"]


def parse_args():
    p = argparse.ArgumentParser(description="Build labeled training set")
    p.add_argument("--config", required=True, help="Path to training config YAML")
    return p.parse_args()


def resolve_feature_selection(config):
    """Return (list_of_features_or_None, label_str). None means 'use all'."""
    sel = config.get("features", None)
    if sel is None:
        return None, "all"
    if isinstance(sel, str):
        if sel not in NAMED_FEATURE_SETS:
            raise ValueError(
                f"features: {sel!r} is not a known named set. "
                f"Known: {sorted(NAMED_FEATURE_SETS)}. "
                f"Or provide an explicit YAML list of column names."
            )
        return list(NAMED_FEATURE_SETS[sel]), sel
    if isinstance(sel, (list, tuple)):
        if not sel:
            raise ValueError("features: is an empty list; omit the key to use all features")
        return list(sel), "custom"
    raise ValueError(
        f"features: must be a string name or a list of column names, got {type(sel).__name__}"
    )


def main():
    args = parse_args()
    t0 = time.time()

    config = load_config(args.config)
    require_keys(config, ["run_name", "feat", "pos", "neg"], args.config)

    pos_path  = config["pos"]
    neg_path  = config["neg"]
    feat_path = config["feat"]
    run_dir   = resolve_run_dir(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run dir: {run_dir}")
    print(f"Config:  {args.config}")

    feat_select, feat_select_label = resolve_feature_selection(config)

    print(f"\nLoading positives from {pos_path}")
    pos = pd.read_csv(pos_path, sep="\t", header=None, names=["trio"])
    print(f"  {len(pos):,} positive trios  ({pos['trio'].nunique():,} unique)")

    print(f"Loading negatives from {neg_path}")
    neg = pd.read_csv(neg_path, sep="\t", header=None, names=["trio"])
    print(f"  {len(neg):,} negative trios  ({neg['trio'].nunique():,} unique)")

    overlap = set(pos["trio"]) & set(neg["trio"])
    if overlap:
        print(f"  note: {len(overlap):,} trios appear in both POS and NEG — "
              f"each will get one row with label=1 and one with label=0")

    pos["label"] = 1
    neg["label"] = 0
    labels = pd.concat([pos, neg], ignore_index=True)
    print(f"Total labeled rows (with overlaps/dupes kept): {len(labels):,}")

    print(f"\nLoading feature matrix from {feat_path}")
    feat = pd.read_csv(feat_path, sep="\t")
    print(f"  {len(feat):,} rows × {len(feat.columns)} columns")

    print("Joining labels with feature matrix ...")
    merged = labels.merge(feat, left_on="trio", right_on="chrm_gene_peak", how="inner")
    print(f"  joined: {len(merged):,} rows (expected: {len(labels):,})")

    n_missing = len(labels) - len(merged)
    if n_missing > 0:
        print(f"  WARNING: {n_missing} label rows did not find a match in FEAT")

    merged["chr"] = merged["chrm_gene_peak"].str.split("_", n=1, expand=True)[0]
    merged = merged.drop(columns=["trio"])

    # Apply the feature subset (egnexus-lite) if requested.
    if feat_select is not None:
        missing_feats = [c for c in feat_select if c not in merged.columns]
        if missing_feats:
            raise KeyError(
                f"features requested but not present in the matrix: {missing_feats}\n"
                f"  available feature columns: "
                f"{[c for c in merged.columns if c not in ID_COLS]}"
            )
        feature_cols = list(feat_select)
        print(f"\nFeature selection: '{feat_select_label}' "
              f"-> {len(feature_cols)} features (egnexus-lite)")
    else:
        feature_cols = [c for c in merged.columns if c not in ID_COLS]
        print(f"\nFeature selection: all -> {len(feature_cols)} features")

    merged = merged[ID_COLS + feature_cols]

    print(f"\nChromosome distribution:")
    print(f"  {'chrom':<7} {'total':>7} {'pos':>5} {'neg':>5}")
    for chrm in sorted(merged["chr"].unique(),
                       key=lambda c: int(c.replace("chr", "")) if c.replace("chr", "").isdigit() else 99):
        sub = merged[merged["chr"] == chrm]
        n_pos = (sub["label"] == 1).sum()
        n_neg = (sub["label"] == 0).sum()
        print(f"  {chrm:<7} {len(sub):>7,} {n_pos:>5,} {n_neg:>5,}")

    # Write training set
    out_path = run_dir / "training_set.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"\nWrote training set: {out_path}")

    # Copy labels and the config itself for provenance
    _, _, pos_info, neg_info = copy_label_files(pos_path, neg_path, run_dir)
    print(f"Copied labels into {run_dir/'labels'}/")
    copy_config_file(args.config, run_dir)
    print(f"Copied config to {run_dir/'config.yaml'}")

    append_manifest(run_dir, {
        "step": "prepare_training_data",
        "config_path": str(Path(args.config).resolve()),
        "inputs": {
            "pos":  pos_info,
            "neg":  neg_info,
            "feat": file_info(feat_path),
        },
        "outputs": {
            "training_set": "training_set.parquet",
            "labels_dir":   "labels/",
            "config":       "config.yaml",
        },
        "feature_selection": {
            "mode":     feat_select_label,   # 'all', 'lite', or 'custom'
            "features": feature_cols,         # the exact columns written
        },
        "stats": {
            "n_pos":           int((merged["label"] == 1).sum()),
            "n_neg":           int((merged["label"] == 0).sum()),
            "n_total":         int(len(merged)),
            "n_features":      int(len(feature_cols)),
            "n_label_rows_missing_in_feat": int(n_missing),
            "n_overlap_trios": int(len(overlap)),
        },
    })

    print(f"\nDone in {time.time()-t0:.1f}s — manifest: {run_dir/'manifest.json'}")


if __name__ == "__main__":
    main()