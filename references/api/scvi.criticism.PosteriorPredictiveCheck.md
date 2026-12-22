# scvi.criticism.PosteriorPredictiveCheck

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.criticism.PosteriorPredictiveCheck(adata: 'AnnOrMuData', models_dict: 'dict[str, BaseModelClass]', count_layer_key: 'str | None' = None, n_samples: 'int' = 10, indices: 'list | None' = None, modality: 'str | None' = None)
```

```text
Posterior predictive checks for comparing scRNA-seq generative models.

Parameters
----------
adata
    :class:`~anndata.AnnData` or :class:`~mudata.MuData` object with raw counts in either ``adata.X`` or ``adata.layers``.
models_dict
    Dictionary of models to compare.
count_layer_key
    Key in ``adata.layers`` to use as raw counts. If ``None``, defaults to ``adata.X``.
n_samples
    Number of posterior predictive samples to generate.
indices
    Indices of observations in ``adata`` to subset to before generating posterior predictive
    samples and computing metrics. If ``None``, defaults to all observations in ``adata``.
modality
    Modality to use for posterior predictive samples. Needs to be defined if using MuData
```

## Main methods

### differential_expression

```python
PosteriorPredictiveCheck.differential_expression(self, de_groupby: 'str | None' = None, de_method: 'str' = 't-test', n_samples: 'int' = 1, cell_scale_factor: 'float' = 10000.0, p_val_thresh: 'float' = 0.001, n_top_genes_fallback: 'int' = 100)
```

```text
Compute differential expression (DE) metrics.

If n_samples > 1, all metrics are averaged over a posterior predictive dataset.

Parameters
----------
de_groupby
    The column name in `adata_obs_raw` that contains the groupby information.
de_method
    The DE method to use. See :func:`~scanpy.tl.rank_genes_groups` for more details.
n_samples
    The number of posterior predictive samples to use for the DE analysis.
cell_scale_factor
    The cell scale factor to use for normalization before DE.
p_val_thresh
    The p-value threshold to use for the DE analysis.
n_top_genes_fallback
    The number of top genes to use for the DE analysis if the number of genes
    with a p-value < p_val_thresh is zero.
```

## Other methods

- `calibration_error(self, confidence_intervals: 'list[float] | float' = None) -> 'None'`: Calibration error for each observed count.
- `coefficient_of_variation(self, dim: 'Dims' = 'cells') -> 'None'`: Calculate the coefficient of variation (CV) for each model and the raw counts.
- `zero_fraction(self) -> 'None'`: Fraction of zeros in raw counts for a specific gene
