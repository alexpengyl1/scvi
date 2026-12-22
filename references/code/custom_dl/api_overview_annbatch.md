<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/custom_dl/api_overview_annbatch.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/custom_dl/api_overview_annbatch.ipynb -->
<!-- last run with scvi-tools: 1.4.3; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/custom_dl/api_overview_annbatch.md; prose and outputs removed -->

# Introduction to scvi-tools with Annbatch and Rapids-singlecell

```python
import gc
import os
import tempfile

import scanpy as sc
import scvi
import seaborn as sns
import torch

sc.settings.n_jobs = -1

torch.cuda.empty_cache()
gc.collect()
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

```python
save_dir = tempfile.TemporaryDirectory()
```

## Loading and preparing data

```python
adata = scvi.data.heart_cell_atlas_subsampled(save_path=save_dir.name)
adata
```

```python
sc.pp.filter_genes(adata, min_counts=3)
```

```python
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # freeze the state in `.raw`
```

```python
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
adata.write_h5ad("hca_subsampled_20k_filtered.h5ad")
```

```python
dm = scvi.model.SCVI.setup_annbatch(
    paths=["hca_subsampled_20k_filtered.h5ad"],
    layer="counts",
    labels_key="cell_type",
    categorical_covariate_keys=["cell_source", "donor"],
    continuous_covariate_keys=["percent_mito", "percent_ribo"],
)
```

## Creating and training a model

```python
model = scvi.model.SCVI(registry=dm.registry)
```

```python
model
```

```python
model.train(
    datamodule=dm,
)
```

### Saving and loading

```python
model_dir = os.path.join(save_dir.name, "scvi_model")
model.save(model_dir, overwrite=True, datamodule=dm)
```

```python
model = scvi.model.SCVI.load(model_dir, adata=False)
```

## Obtaining model outputs

```python
inference_dl = dm.inference_dataloader()
```

```python
SCVI_LATENT_KEY = "X_scVI"

latent = model.get_latent_representation(dataloader=inference_dl)
adata.obsm[SCVI_LATENT_KEY] = latent
latent.shape
```

```python
denoised = model.get_normalized_expression(dataloader=inference_dl, library_size=1e4)
denoised
```

```python
SCVI_NORMALIZED_KEY = "scvi_normalized"
adata.layers[SCVI_NORMALIZED_KEY] = denoised
```

## Interoperability with Scanpy

### Visualization without batch correction

```python
import rapids_singlecell as rsc
import scanpy as sc
```

```python
# run PCA then generate UMAP plots
rsc.tl.pca(adata)
rsc.pp.neighbors(adata, n_pcs=30, n_neighbors=20)
rsc.tl.umap(adata, min_dist=0.3)
```

```python
sc.pl.umap(
    adata,
    color=["cell_type"],
    frameon=False,
)
sc.pl.umap(
    adata,
    color=["donor", "cell_source"],
    ncols=2,
    frameon=False,
)
```

### Visualization with batch correction (scVI)

```python
# use scVI latent space for UMAP generation
rsc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
rsc.tl.umap(adata, min_dist=0.3)
```

```python
sc.pl.umap(
    adata,
    color=["cell_type"],
    frameon=False,
)
sc.pl.umap(
    adata,
    color=["donor", "cell_source"],
    ncols=2,
    frameon=False,
)
```

### Clustering on the scVI latent space

```python
# neighbors were already computed using scVI
SCVI_CLUSTERS_KEY = "leiden_scVI"
rsc.tl.leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
```

```python
sc.pl.umap(
    adata,
    color=[SCVI_CLUSTERS_KEY],
    frameon=False,
)
```

## Differential expression

```python
adata.obs.cell_type.head()
```

```python
adata
```

```python
de_df = model.differential_expression(
    groupby="cell_type",
    group1="Endothelial",
    group2="Fibroblast",
    dataloader=dm.inference_dataloader(),
)
de_df.head()
```

```python
de_df = model.differential_expression(
    groupby="cell_type", mode="change", dataloader=dm.inference_dataloader()
)
de_df.head()
```

```python
markers = {}
cats = adata.obs.cell_type.cat.categories
for c in cats:
    cid = f"{c} vs Rest"
    cell_type_df = de_df.loc[de_df.comparison == cid]

    cell_type_df = cell_type_df[cell_type_df.lfc_mean > 0]

    cell_type_df = cell_type_df[cell_type_df["bayes_factor"] > 3]
    cell_type_df = cell_type_df[cell_type_df["non_zeros_proportion1"] > 0.1]

    markers[c] = cell_type_df.index.tolist()[:3]
```

```python
sc.tl.dendrogram(adata, groupby="cell_type", use_rep="X_scVI")
```

```python
sc.pl.dotplot(
    adata,
    markers,
    groupby="cell_type",
    dendrogram=True,
    color_map="Blues",
    swap_axes=True,
    use_raw=True,
    standard_scale="var",
)
```

```python
sc.pl.heatmap(
    adata,
    markers,
    groupby="cell_type",
    layer="scvi_normalized",
    standard_scale="var",
    dendrogram=True,
    figsize=(8, 12),
)
```

## Logging information
