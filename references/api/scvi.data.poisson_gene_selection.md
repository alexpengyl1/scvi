# scvi.data.poisson_gene_selection

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.data.poisson_gene_selection(adata, layer: 'str | None' = None, n_top_genes: 'int' = 4000, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', subset: 'bool' = False, inplace: 'bool' = True, n_samples: 'int' = 10000, batch_key: 'str' = None, silent: 'bool' = False, minibatch_size: 'int' = 5000) -> 'pd.DataFrame | None'
```

```text
Rank and select genes based on the enrichment of zero counts.

Enrichment is considered by comparing data to a Poisson count model.
This is based on M3Drop: https://github.com/tallulandrews/M3Drop
The method accounts for library size internally, a raw count matrix should be provided.

Instead of Z-test, enrichment of zeros is quantified by posterior
probabilities from a binomial model, computed through sampling.


Parameters
----------
adata
    AnnData object (with sparse X matrix).
layer
    If provided, use `adata.layers[layer]` for expression values instead of `adata.X`.
n_top_genes
    How many variable genes to select.
accelerator
    Supports passing different accelerator types `("cpu", "gpu", "tpu", "ipu", "hpu",
    "mps, "auto")` as well as custom accelerator instances.
device
    The device to use. Can be set to a non-negative index (`int` or `str`) or `"auto"`
    for automatic selection based on the chosen accelerator. If set to `"auto"` and
    `accelerator` is not determined to be `"cpu"`, then `device` will be set to the
    first available device.
subset
    Inplace subset to highly-variable genes if `True` otherwise merely indicates
    highly variable genes.
inplace
    Whether to place calculated metrics in `.var` or return them.
n_samples
    The number of Binomial samples to use to estimate the posterior probability
    of enrichment of zeros for each gene.
batch_key
    key in adata.obs that contains batch info. If None, do not use batch info.
    Default: ``None``.
silent
    If ``True``, disables the progress bar.
minibatch_size
    Size of temporary matrix for incremental calculation. Larger is faster but
    requires more RAM or GPU memory. (The default should be fine unless
    there are hundreds of millions cells or millions of genes.)

Returns
-------
Depending on `inplace` returns calculated metrics (:class:`~pandas.DataFrame`) or
updates `.var` with the following fields

highly_variable : bool
    boolean indicator of highly-variable genes
**observed_fraction_zeros**
    fraction of observed zeros per gene
**expected_fraction_zeros**
    expected fraction of observed zeros per gene
prob_zero_enrichment : float
    Probability of zero enrichment, median across batches in the case of multiple batches
prob_zero_enrichment_rank : float
    Rank of the gene according to probability of zero enrichment, median rank in the case of
    multiple batches
prob_zero_enriched_nbatches : int
    If batch_key is given, this denotes in how many batches genes are detected as zero enriched
```
