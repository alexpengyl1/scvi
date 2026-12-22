<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/atac/scbasset_batch.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/atac/scbasset_batch.ipynb -->
<!-- last run with scvi-tools: 1.4.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/atac/scbasset_batch.md; prose and outputs removed -->

# scBasset: Batch correction of scATACseq data

```python
import tempfile

import matplotlib.pyplot as plt
import scanpy as sc
import scvi
import seaborn as sns
import torch
from scib_metrics.benchmark import Benchmarker

sc.settings.n_jobs = -1

scvi.settings.seed = 0
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

```python
save_dir = tempfile.TemporaryDirectory()
```

## Loading the dataset

```python
adata = sc.read(
    "data/buen_ad_sc.h5ad",
    backup_url="https://storage.googleapis.com/scbasset_tutorial_data/buen_ad_sc.h5ad",
)
adata
```

```python
BATCH_KEY = "batch"
adata.obs[BATCH_KEY].value_counts()
```

```python
LABEL_KEY = "label"
adata.obs[LABEL_KEY].value_counts()
```

## Preprocessing the dataset

```python
print("before filtering:", adata.shape)
min_cells = int(adata.n_obs * 0.05)  # threshold: 5% of cells
sc.pp.filter_genes(adata, min_cells=min_cells)  # in-place filtering of regions
print("after filtering:", adata.shape)
```

```python
adata.var.sample(10)
```

```python
scvi.data.add_dna_sequence(
    adata,
    chr_var_key="chr",
    start_var_key="start",
    end_var_key="end",
    genome_name="hg19",
    genome_dir="data",
)
adata
```

```python
adata.varm["dna_sequence"]
```

## Setting up and training the model

```python
# alternatively load the local preprocessed data
# import os
# temp_dir_obj = tempfile.TemporaryDirectory()

# adata_path = os.path.join(temp_dir_obj.name, "adata_scbasset_batch.h5ad")
# adata = sc.read(adata_path, backup_url="https://exampledata.scverse.org/scvi-tools/adata_scbasset_batch.h5ad")
# adata
```

```python
bdata = adata.transpose()
bdata.layers["binary"] = (bdata.X.copy() > 0).astype(float)
scvi.external.SCBASSET.setup_anndata(
    bdata, layer="binary", dna_code_key="dna_code", batch_key=BATCH_KEY
)
```

```python
model = scvi.external.SCBASSET(bdata, l2_reg_cell_embedding=1e-8)
model.view_anndata_setup()
```

```python
model.train(
    max_epochs=150,
)
```

```python
fig, ax = plt.subplots()
model.history_["auroc_train"].plot(ax=ax)
model.history_["auroc_validation"].plot(ax=ax)
```

## Visualizing the batch-corrected latent space

```python
LATENT_KEY = "X_scbasset"
adata.obsm[LATENT_KEY] = model.get_latent_representation()
adata.obsm[LATENT_KEY].shape
```

```python
sc.pp.neighbors(adata, use_rep=LATENT_KEY)
sc.tl.umap(adata, min_dist=1.0)
```

```python
sc.pl.umap(adata, color=LABEL_KEY)
```

```python
sc.pl.umap(adata, color=BATCH_KEY)
```

## Quantifying integration performance

```python
bm = Benchmarker(
    adata,
    batch_key=BATCH_KEY,
    label_key=LABEL_KEY,
    embedding_obsm_keys=[LATENT_KEY],
    n_jobs=-1,
)
bm.benchmark()
```

```python
df = bm.get_results(min_max_scale=False)
```

```python
bm.plot_results_table(min_max_scale=False)
```
