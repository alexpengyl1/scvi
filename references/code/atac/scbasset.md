<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/atac/scbasset.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/atac/scbasset.ipynb -->
<!-- last run with scvi-tools: 1.4.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/atac/scbasset.md; prose and outputs removed -->

# ScBasset: Analyzing scATACseq data

```python
import tempfile

import matplotlib.pyplot as plt
import muon
import numpy as np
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

## Loading data and preprocessing

```python
url = "https://cf.10xgenomics.com/samples/cell-arc/2.0.0/10k_PBMC_Multiome_nextgem_Chromium_X/10k_PBMC_Multiome_nextgem_Chromium_X_filtered_feature_bc_matrix.h5"
mdata = muon.read_10x_h5("data/multiome10k.h5mu", backup_url=url)
```

```python
mdata
```

```python
adata = mdata.mod["atac"]
```

```python
print(adata.shape)
# compute the threshold: 5% of the cells
min_cells = int(adata.shape[0] * 0.05)
# in-place filtering of regions
sc.pp.filter_genes(adata, min_cells=min_cells)
print(adata.shape)
```

```python
adata.var
```

```python
split_interval = adata.var["gene_ids"].str.split(":", expand=True)
adata.var["chr"] = split_interval[0]
split_start_end = split_interval[1].str.split("-", expand=True)
adata.var["start"] = split_start_end[0].astype(int)
adata.var["end"] = split_start_end[1].astype(int)
adata.var
```

```python
# Filter out non-chromosomal regions
mask = adata.var["chr"].str.startswith("chr")
adata = adata[:, mask].copy()
```

```python
scvi.data.add_dna_sequence(
    adata,
    genome_name="GRCh38",
    genome_dir="data",
    chr_var_key="chr",
    start_var_key="start",
    end_var_key="end",
)
adata
```

```python
adata.varm["dna_sequence"]
```

## Creating and training the model

```python
# alternatively load the local preprocessed data
# import os
# temp_dir_obj = tempfile.TemporaryDirectory()

# adata_path = os.path.join(temp_dir_obj.name, "adata_scbasset.h5ad")
# adata = sc.read(adata_path, backup_url="https://exampledata.scverse.org/scvi-tools/adata_scbasset.h5ad")
# adata
```

```python
bdata = adata.transpose()
bdata.layers["binary"] = (bdata.X.copy() > 0).astype(float)
scvi.external.SCBASSET.setup_anndata(bdata, layer="binary", dna_code_key="dna_code")
```

```python
bas = scvi.external.SCBASSET(bdata)
bas.train(max_epochs=150, precision=16)
```

```python
fig, ax = plt.subplots()
bas.history_["train_loss"].plot(ax=ax)
bas.history_["validation_loss"].plot(ax=ax)
```

```python
fig, ax = plt.subplots()
bas.history_["auroc_train"].plot(ax=ax)
bas.history_["auroc_validation"].plot(ax=ax)
```

## Visualizing and analyzing the latent space

```python
latent = bas.get_latent_representation()
adata.obsm["X_scbasset"] = latent

print(latent.shape)
```

```python
sns.scatterplot(
    x=bas.get_cell_bias(),
    y=np.log10(np.asarray(adata.X.sum(1))).ravel(),
    s=3,
)
plt.xlabel("Cell bias")
plt.ylabel("log10(UMI count)")
```

```python
# compute the k-nearest-neighbor graph that is used in both clustering and umap algorithms
sc.pp.neighbors(adata, use_rep="X_scbasset")
# compute the umap
sc.tl.umap(adata)
sc.tl.leiden(adata, key_added="leiden_scbasset")
```

```python
sc.pl.umap(adata, color="leiden_scbasset")
```

## Score TF activity

```python
tfs = ["PAX5", "TCF7", "RXRA"]

for tf in tfs:
    adata.obs[f"bas_{tf}"] = bas.get_tf_activity(
        tf=tf,
        motif_dir="data/motifs",
    )
```

```python
sc.pl.umap(
    adata,
    color=[f"bas_{tf}" for tf in tfs],
    cmap="PRGn_r",
    vmin=-2,
    vmax=2,
)
```
