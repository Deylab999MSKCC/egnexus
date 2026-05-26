#!/usr/bin/env python3
"""
Step 1: Build the labeled training set from POS/NEG label files
+ the feature matrix.

This script is intentionally agnostic about which label definitions you use.
Just point --pos at any file of positive trios and --neg at any file of
negative trios, one trio per line.

Important: this script does NOT check whether the same trio appears in both
POS and NEG. If a trio is in both files, the resulting training set will have
TWO rows for it — one labeled 1, one labeled 0, both with identical features.
This is by design, so you can experiment with overlapping label definitions
without the pipeline second-guessing you.

It also does not deduplicate within a single file. If pos.txt lists the same
trio twice, you'll get two label=1 rows for it. Whatever your label files
contain is what the training set reflects.

Usage:
    # default file names
    python prepare_training_data.py --pos pos.txt --neg neg.txt

    # different label sets — give each run its own output parquet
    python prepare_training_data.py \\
        --pos pos_ands.txt --neg neg_ands.txt \\
        --out training_set_ands.parquet
"""

import argparse
import time
from pathlib import Path
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Build labeled training set")
    p.add_argument("--pos",  default="/data1/deyk/berk/egnexus/pos.txt",
                   help="Positive trios file (one trio per line, no header)")
    p.add_argument("--neg",  default="/data1/deyk/berk/egnexus/neg.txt",
                   help="Negative trios file (one trio per line, no header)")
    p.add_argument("--feat", default="/data1/deyk/fabiha/copied/20241009_renhe_multiome/DE48h_e2g_results/de/features/egNexus_cp_de_featureset.txt",
                   help="Feature matrix TSV")
    p.add_argument("--out",  default="/data1/deyk/berk/egnexus/training_set.parquet",
                   help="Output parquet file")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    print(f"Loading positives from {args.pos}")
    pos = pd.read_csv(args.pos, sep="\t", header=None, names=["trio"])
    print(f"  {len(pos):,} positive trios  ({pos['trio'].nunique():,} unique)")
    if len(pos) != pos["trio"].nunique():
        n_dup = len(pos) - pos["trio"].nunique()
        print(f"  note: {n_dup} duplicate lines within POS file — kept as-is")

    print(f"Loading negatives from {args.neg}")
    neg = pd.read_csv(args.neg, sep="\t", header=None, names=["trio"])
    print(f"  {len(neg):,} negative trios  ({neg['trio'].nunique():,} unique)")
    if len(neg) != neg["trio"].nunique():
        n_dup = len(neg) - neg["trio"].nunique()
        print(f"  note: {n_dup} duplicate lines within NEG file — kept as-is")

    # Informational only — overlap is allowed and intentionally not removed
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

    if len(merged) < len(labels):
        missing = len(labels) - len(merged)
        print(f"  WARNING: {missing} label rows did not find a match in FEAT")

    # Extract chromosome from the trio identifier
    merged["chr"] = merged["chrm_gene_peak"].str.split("_", n=1, expand=True)[0]

    # Drop the duplicate identifier column from the label-side join
    merged = merged.drop(columns=["trio"])

    # Reorder: identifier, label, chr, then features in their original order
    feature_cols = [c for c in merged.columns
                    if c not in ("chrm_gene_peak", "label", "chr")]
    merged = merged[["chrm_gene_peak", "label", "chr"] + feature_cols]

    print(f"\nChromosome distribution:")
    print(f"  {'chrom':<7} {'total':>7} {'pos':>5} {'neg':>5}")
    for chrm in sorted(merged["chr"].unique(),
                       key=lambda c: int(c.replace("chr", ""))):
        sub = merged[merged["chr"] == chrm]
        n_pos = (sub["label"] == 1).sum()
        n_neg = (sub["label"] == 0).sum()
        print(f"  {chrm:<7} {len(sub):>7,} {n_pos:>5,} {n_neg:>5,}")

    print(f"\nWriting to {args.out}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.out, index=False)

    print(f"\nDone in {time.time()-t0:.1f}s")
    print(f"  rows: {len(merged):,}")
    print(f"  positives: {(merged['label']==1).sum():,}")
    print(f"  negatives: {(merged['label']==0).sum():,}")
    print(f"  features: {len(feature_cols)}")
    print(f"  output: {args.out}")


if __name__ == "__main__":
    main()
