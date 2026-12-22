<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/atac/PeakVI.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/atac/PeakVI.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/atac/PeakVI.md; prose and outputs removed -->

# PeakVI: Analyzing scATACseq data

# download preprocessed dataset

# compute the k-nearest-neighbor graph that is used in both clustering and umap algorithms

# compute the umap

# cluster the space (we use a lower resolution to get fewer clusters than the default)

# (1.1) using a known factor to compare two clusters

# (1.2) using a known factor to compare a cluster against all other clusters

## if we only provide group1, group2 is all other cells by default

# (2.1) using indices to compare two clusters

## we can use boolean masks or integer indices for the `idx1` and `idx2` arguments

# (2.2) using indices to compare a cluster against all other clusters

## if we don't provide idx2, it uses all other cells as the contrast
