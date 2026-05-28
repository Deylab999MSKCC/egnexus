#!/usr/bin/env python3
"""
Step 1: Build the labeled training set from POS/NEG label files
+ the feature matrix.

Reads everything from a YAML config file. Expected config keys:

    run_name: train_strict             # run dir will be runs/<run_name>/
    feat: data/feature_matrix.txt      # path to feature matrix TSV
    pos:  labels/strict_pos.txt        # path to positives
    neg:  labels/strict_neg.txt        # path to negatives

The script:
    1. Reads pos, neg, and the feature matrix paths from the config.
    2. Inner-joins labels with features on chrm_gene_peak.
    3. Writes <run-dir>/training_set.parquet.
    4. Copies pos and neg files into <run-dir>/labels/ for reproducibility.
    5. Copies the config itself into <run-dir>/config.yaml.
    6. Appends a record to <run-dir>/manifest.json.

POS/NEG overlap is allowed and not removed.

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


def parse_args():
    p = argparse.ArgumentParser(description="Build labeled training set")
    p.add_argument("--config", required=True, help="Path to training config YAML")
    return p.parse_args()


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

    feature_cols = [c for c in merged.columns
                    if c not in ("chrm_gene_peak", "label", "chr")]
    merged = merged[["chrm_gene_peak", "label", "chr"] + feature_cols]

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
