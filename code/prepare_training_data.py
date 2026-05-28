#!/usr/bin/env python3
"""
Step 1: Build the labeled training set from POS/NEG label files
+ the feature matrix.

Required arguments:
    --pos      Path to positive label trios (one trio per line, no header)
    --neg     Path to negative label trios (same format)
    --feat    Path to feature matrix TSV (the full ~9.2M-row file)
    --run-dir Output directory for this training run (will be created)

The script:
    1. Reads pos, neg, and feature matrix.
    2. Inner-joins labels with features on chrm_gene_peak.
    3. Writes <run-dir>/training_set.parquet.
    4. Copies pos and neg files into <run-dir>/labels/ for reproducibility.
    5. Appends a record to <run-dir>/manifest.json with timestamps and
       file provenance.

Overlapping POS/NEG is allowed and not removed: if a trio appears in both
files, the training set will have two rows (label=1 and label=0) with
identical features.

Usage:
    python prepare_training_data.py \\
        --pos    labels/my_pos.txt \\
        --neg    labels/my_neg.txt \\
        --feat   data/egNexus_cp_de_featureset.txt \\
        --run-dir runs/my_first_run
"""

import argparse
import time
from pathlib import Path
import pandas as pd

from _common import append_manifest, copy_label_files, file_info


def parse_args():
    p = argparse.ArgumentParser(description="Build labeled training set")
    p.add_argument("--pos",     required=True, help="Positive trios file")
    p.add_argument("--neg",     required=True, help="Negative trios file")
    p.add_argument("--feat",    required=True, help="Feature matrix TSV")
    p.add_argument("--run-dir", required=True, help="Output run directory")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading positives from {args.pos}")
    pos = pd.read_csv(args.pos, sep="\t", header=None, names=["trio"])
    print(f"  {len(pos):,} positive trios  ({pos['trio'].nunique():,} unique)")

    print(f"Loading negatives from {args.neg}")
    neg = pd.read_csv(args.neg, sep="\t", header=None, names=["trio"])
    print(f"  {len(neg):,} negative trios  ({neg['trio'].nunique():,} unique)")

    overlap = set(pos["trio"]) & set(neg["trio"])
    if overlap:
        print(f"  note: {len(overlap):,} trios appear in both POS and NEG — "
              f"each will get one row with label=1 and one with label=0")

    pos["label"] = 1
    neg["label"] = 0
    labels = pd.concat([pos, neg], ignore_index=True)
    print(f"Total labeled rows (with overlaps/dupes kept): {len(labels):,}")

    print(f"\nLoading feature matrix from {args.feat}")
    feat = pd.read_csv(args.feat, sep="\t")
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

    # Output training set
    out_path = run_dir / "training_set.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"\nWrote training set: {out_path}")

    # Copy label files for provenance
    _, _, pos_info, neg_info = copy_label_files(args.pos, args.neg, run_dir)
    print(f"Copied labels into {run_dir / 'labels'}/")

    # Manifest entry
    append_manifest(run_dir, {
        "step": "prepare_training_data",
        "inputs": {
            "pos":  pos_info,
            "neg":  neg_info,
            "feat": file_info(args.feat),
        },
        "outputs": {
            "training_set": "training_set.parquet",
            "labels_dir":   "labels/",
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
