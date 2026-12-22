<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/DRVI_pipeline.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/DRVI_pipeline.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/scrna/DRVI_pipeline.md; prose and outputs removed -->

# Disentangled representation learning with DRVI

## Imports

```python
import os
import tempfile
import warnings

warnings.filterwarnings("ignore")


import anndata as ad

# Helper functions from drvi-py package
import drvi
import scanpy as sc
import scvi
from matplotlib import pyplot as plt
from scvi.external import DRVI

sc.settings.n_jobs = -1

scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
print("Last run with drvi version:", drvi.__version__)
```

```python
save_dir = tempfile.TemporaryDirectory()
plt.rcParams["figure.dpi"] = 100
```

## Download and load data

```python
adata_path = os.path.join(save_dir.name, "immune_hvg.h5ad")
adata = sc.read(
    adata_path, backup_url="https://exampledata.scverse.org/scvi-tools/Immune_HVG_human.h5ad"
)
adata
```

## Train DRVI

```python
DRVI.setup_anndata(
    adata,
    layer="counts",
    batch_key="batch",
)

model = DRVI(
    adata,
    n_latent=128,
    n_hidden=128,
    n_layers=2,
    # depending on the variability of gene dispersions use 'gene' (default) or 'gene-batch'
    # dispersion='gene-batch',
)
model
```

```python
n_epochs = 400
model.train(
    max_epochs=n_epochs,
    plan_kwargs={"n_epochs_kl_warmup": n_epochs},
)
```

```python
model_path = os.path.join(save_dir.name, "drvi_model")
model.save(model_path, overwrite=True)
# model = DRVI.load(model_path, adata)
```

## Latent space and interpretability scores

```python
embed = ad.AnnData(model.get_latent_representation(), obs=adata.obs.copy())

model.set_latent_dimension_stats(embed, vanished_threshold=0.5)
model.calculate_interpretability_scores(embed, "OOD")
model.calculate_interpretability_scores(embed, "IND")
```

```python
sc.pp.neighbors(embed, n_neighbors=10, use_rep="X", n_pcs=embed.X.shape[1])
sc.tl.umap(embed, spread=1.0, min_dist=0.5, random_state=123)
embed
```

```python
sc.pl.umap(embed, color=["batch", "final_annotation"], ncols=1, frameon=False)
```

### Latent dimension stats

```python
embed.var.sort_values("reconstruction_effect", ascending=False)[:5]
```

```python
drvi.utils.pl.plot_latent_dimension_stats(embed, ncols=2)
```

```python
drvi.utils.pl.plot_latent_dimension_stats(embed, ncols=2, remove_vanished=True)
```

### Plot latent dimensions

#### On the latent UMAP

```python
drvi.utils.pl.plot_latent_dims_in_umap(embed)
```

#### As a heatmap

```python
drvi.utils.pl.plot_latent_dims_in_heatmap(embed, "final_annotation")
```

```python
drvi.utils.pl.plot_latent_dims_in_heatmap(embed, "final_annotation", sort_by_categorical=True)
```

## Interpretability

```python
embed.varm
```

### Out-of-distribution (OOD) scores

```python
gene_scores_df = model.get_interpretability_scores(embed, adata)
gene_scores_df.iloc[:10, :10]
```

```python
drvi.utils.pl.plot_interpretability_scores(gene_scores_df, score_threshold=0.1)
```

```python
# copy the latent UMAP onto the original (gene-level) AnnData
adata.obsm["X_drvi_umap"] = embed[adata.obs.index].obsm["X_umap"]

# We only show a few interpretable dimensions
for dim_title in gene_scores_df.columns[:4]:
    if gene_scores_df[dim_title].max() < 0.1:
        continue
    top_genes = gene_scores_df[dim_title].sort_values(ascending=False).index.to_list()[:4]
    print(dim_title)
    drvi.utils.pl.plot_latent_dims_in_umap(embed, dim_subset=[dim_title], directional=True)
    sc.pl.embedding(adata, "X_drvi_umap", color=top_genes, frameon=False)
```

### In-distribution (IND) scores

```python
gene_scores_df_ind = model.get_interpretability_scores(
    embed, adata, key="IND_linear_weighted_mean"
)
gene_scores_df_ind.iloc[:10, :10]
```

```python
drvi.utils.pl.plot_interpretability_scores(gene_scores_df_ind)
```

## Identification of programs

## More resources
