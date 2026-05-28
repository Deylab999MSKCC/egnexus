# data/

Place your feature matrix here.

Expected format: tab-separated text file with a header. The first column must
be named `chrm_gene_peak` with values like `chr1_GENE_START_END`. The
remaining columns are feature values (numerical).

Example file (the one used during pipeline development):
    egNexus_cp_de_featureset.txt

This directory is intentionally empty in the repo. You can either:
  - Copy your feature matrix here, or
  - Symlink it: `ln -s /absolute/path/to/feature_matrix.txt data/feature_matrix.txt`
  - Or point at any path on disk via the `--feat` CLI argument.
