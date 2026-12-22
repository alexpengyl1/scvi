# scvi.data.synthetic_iid

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.data.synthetic_iid(batch_size: 'int' = 200, n_genes: 'int' = 100, n_proteins: 'int' = 100, n_regions: 'int' = 100, n_batches: 'int' = 2, n_labels: 'int' = 3, dropout_ratio: 'float' = 0.7, sparse_format: 'str | None' = None, generate_coordinates: 'bool' = False, return_mudata: 'bool' = False, **kwargs) -> 'AnnOrMuData'
```

```text
Synthetic multimodal dataset.

RNA and accessibility data are generated from a zero-inflated negative binomial,
while protein data is generated from a negative binomial distribution. This dataset
is just for testing purposes and not meant for modeling or research. Each value is
independently and identically distributed.

Parameters
----------
batch_size
    The number of cells per batch such that the total number of cells in the data is
    `batch_size * n_batches`.
n_genes
    The number of genes to generate.
n_proteins
    The number of proteins to generate.
n_regions
    The number of accessibility regions to generate.
n_batches
    The number of batches to generate.
n_labels
    The number of cell type labels, distributed uniformly across batches.
dropout_ratio
    The expected percentage of zeros artificially added into the data for RNA
    and accessibility data.
sparse_format
    Whether to store RNA, accessibility, and protein data as sparse arrays. One of
    the following:

    * `None`: Store as a dense :class:`numpy.ndarray`.
    * `"csr_matrix"`: Store as a :class:`scipy.sparse.csr_matrix`.
    * `"csc_matrix"`: Store as a :class:`scipy.sparse.csc_matrix`.
generate_coordinates
    Whether to generate spatial coordinates for the cells.
return_mudata
    Returns a :class:`~mudata.MuData` if `True`, else :class:`~anndata.AnnData`.

Returns
-------
:class:`~anndata.AnnData` (if `return_mudata=False`) with the following fields:

* `.obs["batch"]`: Categorical batch labels in the format `batch_{i}`.
* `.obs["labels"]`: Categorical cell type labels in the format `label_{i}`.
* `.obsm["protein_expression"]`: Protein expression matrix.
* `.uns["protein_names"]`: Array of protein names.
* `.obsm["accessibility"]`: Accessibility expression matrix.
* `.obsm["coordinates"]`: Spatial coordinates for the cells if ``generate_coordinates`` is
  ``True``.

:class:`~mudata.MuData` (if `return_mudata=True`) with the following fields:

* `.obs["batch"]`: Categorical batch labels in the format `batch_{i}`.
* `.obs["labels"]`: Categorical cell type labels in the format `label_{i}`.
* `.mod["rna"]`: RNA expression data.
* `.mod["protein_expression"]`: Protein expression data.
* `.mod["accessibility"]`: Accessibility expression data.
* `.obsm["coordinates"]`: Spatial coordinates for the cells if ``generate_coordinates`` is
  ``True``.

Examples
--------
>>> import scvi
>>> adata = scvi.data.synthetic_iid()
```
