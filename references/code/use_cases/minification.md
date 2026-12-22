<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/use_cases/minification.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/use_cases/minification.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/use_cases/minification.md; prose and outputs removed -->

# Minification

```python
import os
import tempfile

import scanpy as sc
import scvi
import seaborn as sns
import torch

sc.settings.n_jobs = -1
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

```python
save_dir = tempfile.TemporaryDirectory()
```

## Get the data and model

```python
adata = scvi.data.heart_cell_atlas_subsampled(save_path=save_dir.name)
```

```python
sc.pp.filter_genes(adata, min_counts=3)
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata
sc.pp.highly_variable_genes(
    adata,
    n_top_genes=1200,
    subset=True,
    layer="counts",
    flavor="seurat_v3",
    batch_key="cell_source",
)
```

```python
scvi.model.SCVI.setup_anndata(
    adata,
    layer="counts",
    categorical_covariate_keys=["cell_source", "donor"],
    continuous_covariate_keys=["percent_mito", "percent_ribo"],
)
model = scvi.model.SCVI(adata)
```

```python
model.train(max_epochs=20)
```

```python
model_path = os.path.join(save_dir.name, "scvi_hca")
model.save(model_path, save_anndata=True, overwrite=True)
```

```python
model = scvi.model.SCVI.load(model_path)
model
```

```python
model.adata
```

```python
model.adata.raw
```

```python
bdata = model.adata
bdata is model.adata  # this should be True because we didn't copy the anndata object
```

## Minify

```python
qzm, qzv = model.get_latent_representation(give_mean=False, return_dist=True)
model.adata.obsm["X_latent_qzm"] = qzm
model.adata.obsm["X_latent_qzv"] = qzv

model.minify_adata()
```

```python
model
```

```python
model.minified_data_type
```

```python
model.adata
```

```python
model.adata is bdata
```

```python
model.adata.X
```

```python
model.adata.layers["counts"]
```

```python
model.adata.raw is None
```

```python
bdata
```

```python
minified_model_path = os.path.join(save_dir.name, "scvi_hca_minified")
model.save(minified_model_path, save_anndata=True, overwrite=True)
```

```python
before = os.path.getsize(os.path.join(model_path, "adata.h5ad")) // (1024 * 1024)
after = os.path.getsize(os.path.join(minified_model_path, "adata.h5ad")) // (1024 * 1024)

print(f"AnnData size before minification: {before} MB")
print(f"AnnData size after minification: {after} MB")
```

```python
model.adata.uns["_scvi_adata_minify_type"]
```

```python
scvi.data._utils._is_minified(model.adata)
```

```python
model_orig = scvi.model.SCVI.load(model_path)

print("Running `get_likelihood_parameters` without minified data...")
%timeit model_orig.get_likelihood_parameters(n_samples=3, give_mean=True)
```

```python
print("Running `get_likelihood_parameters` with minified data...")
%timeit model.get_likelihood_parameters(n_samples=3, give_mean=True)
```

## Save and load

```python
model.save(minified_model_path, overwrite=True, save_anndata=True)

# load saved model with saved (minified) adata
loaded_model = scvi.model.SCVI.load(minified_model_path)
loaded_model
```

```python
loaded_model = scvi.model.SCVI.load(model_path, adata=bdata)
loaded_model
```

```python
scvi.data._utils._is_minified(model.adata)
```

## Support
