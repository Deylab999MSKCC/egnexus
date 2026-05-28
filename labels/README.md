# labels/

Place your positive and negative trio files here.

Expected format: a single column of trios, one per line, no header. Trio
format is `chr{N}_GENE_START_END` (e.g. `chr1_SAMD11_941524_942848`). Each
trio must match a row in the feature matrix's `chrm_gene_peak` column.

A convention to keep things tidy is one pair of files per label set:
    my_strict_pos.txt    my_strict_neg.txt
    my_lenient_pos.txt   my_lenient_neg.txt
    other_pos.txt        other_neg.txt

Each call to `prepare_training_data.py` and `evaluate.py` copies the pos/neg
files into the corresponding run/eval directory, so even if you move or
delete files from here, prior runs and evaluations stay self-contained.
