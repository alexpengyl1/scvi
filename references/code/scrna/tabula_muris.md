<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/tabula_muris.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/tabula_muris.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/scrna/tabula_muris.md; prose and outputs removed -->

# Integration and label transfer with Tabula Muris

```python
import os
import tempfile

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

```python
tm_droplet_path = os.path.join(save_dir.name, "TM_droplet.h5ad")
tm_facs_path = os.path.join(save_dir.name, "TM_facs.h5ad")

tm_droplet = sc.read(
    tm_droplet_path,
    backup_url="https://exampledata.scverse.org/scvi-tools/tabula-muris-senis-droplet-official-raw-obj.h5ad",
)
tm_facs = sc.read(
    tm_facs_path,
    backup_url="https://exampledata.scverse.org/scvi-tools/tabula-muris-senis-facs-official-raw-obj.h5ad",
)
```

```python
tm_droplet = tm_droplet[
    (tm_droplet.obs.tissue == "Marrow")
    & (~tm_droplet.obs.cell_ontology_class.isna())
    & (tm_droplet.obs.sex == "female")
].copy()
tm_facs = tm_facs[
    (tm_facs.obs.tissue == "Marrow")
    & (~tm_facs.obs.cell_ontology_class.isna())
    & (tm_facs.obs.sex == "female")
].copy()

tm_droplet.obs["tech"] = "10x"
tm_facs.obs["tech"] = "SS2"
```

```python
tm_droplet.shape, tm_facs.shape
```

## Dataset preprocessing

### Normalize Smartseq2 matrix by gene length

```python
gene_len = pd.read_csv(
    "https://raw.githubusercontent.com/chenlingantelope/HarmonizationSCANVI/master/data/gene_len.txt",
    delimiter=" ",
    header=None,
    index_col=0,
)
gene_len.head()
```

```python
# Match gene lengths to tm_facs genes by name; drop genes with no known length
gene_len = gene_len.reindex(tm_facs.var_names).dropna()
tm_facs = tm_facs[:, gene_len.index].copy()

scale = gene_len.iloc[:, 0].to_numpy()
med = np.median(scale)
tm_facs.X = tm_facs.X.multiply(med / scale).tocsr()
tm_facs.X.data = np.rint(tm_facs.X.data)
```

### Dataset concatenation and gene selection

```python
adata = anndata.concat([tm_droplet, tm_facs])
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # keep full dimension safe
sc.pp.highly_variable_genes(
    adata,
    flavor="seurat_v3",
    n_top_genes=2000,
    layer="counts",
    batch_key="tech",
    subset=True,
)
```

## Integration with scVI

```python
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="tech")
```

```python
scvi_model = scvi.model.SCVI(adata, n_layers=2, n_latent=30)
```

```python
scvi_model.train()
```

```python
SCVI_LATENT_KEY = "X_scVI"
adata.obsm[SCVI_LATENT_KEY] = scvi_model.get_latent_representation()
```

```python
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.3)
```

```python
sc.pl.umap(
    adata,
    color=["tech"],
    frameon=False,
    ncols=1,
)
sc.pl.umap(
    adata,
    color=["cell_ontology_class"],
    frameon=False,
    ncols=1,
)
```

## Transfer of annotations with scANVI

### scANVI labels

```python
SCANVI_CELLTYPE_KEY = "celltype_scanvi"

adata.obs[SCANVI_CELLTYPE_KEY] = "Unknown"
ss2_mask = adata.obs["tech"] == "SS2"
adata.obs.loc[ss2_mask, SCANVI_CELLTYPE_KEY] = adata.obs.loc[
    ss2_mask, "cell_ontology_class"
].astype(str)
```

```python
np.unique(adata.obs[SCANVI_CELLTYPE_KEY], return_counts=True)
```

```python
scanvi_model = scvi.model.SCANVI.from_scvi_model(
    scvi_model,
    adata=adata,
    unlabeled_category="Unknown",
    labels_key=SCANVI_CELLTYPE_KEY,
)
```

```python
scanvi_model.train(max_epochs=20, n_samples_per_label=100)
```

```python
SCANVI_LATENT_KEY = "X_scANVI"
SCANVI_PREDICTION_KEY = "C_scANVI"

adata.obsm[SCANVI_LATENT_KEY] = scanvi_model.get_latent_representation(adata)
adata.obs[SCANVI_PREDICTION_KEY] = scanvi_model.predict(adata)
```

```python
sc.pp.neighbors(adata, use_rep=SCANVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.3)
```

```python
# in order to make colors matchup
adata.obs.C_scANVI = pd.Categorical(
    adata.obs.C_scANVI.values, categories=adata.obs.cell_ontology_class.cat.categories
)
```

```python
sc.pl.umap(
    adata,
    color=["cell_ontology_class", SCANVI_PREDICTION_KEY],
    frameon=False,
    ncols=1,
    palette=adata.uns["cell_ontology_class_colors"],
)
```

```python
df = (
    adata.obs.groupby(["cell_ontology_class", SCANVI_PREDICTION_KEY], observed=False)
    .size()
    .unstack(fill_value=0)
)
```

```python
conf_mat = df / df.sum(axis=1).values[:, np.newaxis]
```

```python
plt.figure(figsize=(8, 8))
_ = plt.pcolor(conf_mat)
_ = plt.xticks(np.arange(0.5, len(df.columns), 1), df.columns, rotation=90)
_ = plt.yticks(np.arange(0.5, len(df.index), 1), df.index)
plt.xlabel("Predicted")
plt.ylabel("Observed")
```
