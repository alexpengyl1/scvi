<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/cellassign_tutorial.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/cellassign_tutorial.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/scrna/cellassign_tutorial.md; prose and outputs removed -->

# Annotation with CellAssign

## Assigning single-cell RNA-seq data to known cell types

```python
import os
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import scvi
import seaborn as sns
import torch
from scvi.external import CellAssign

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
sce_follicular_path = os.path.join(save_dir.name, "sce_follicular.h5ad")
sce_hgsc_path = os.path.join(save_dir.name, "sce_hgsc.h5ad")
fl_celltype_path = os.path.join(save_dir.name, "fl_celltype.csv")
hgsc_celltype_path = os.path.join(save_dir.name, "hgsc_celltype.csv")
```

```python
os.system("wget -q https://ndownloader.figshare.com/files/27458798 -O " + sce_follicular_path)
os.system("wget -q https://ndownloader.figshare.com/files/27458822 -O " + sce_hgsc_path)
os.system("wget -q https://ndownloader.figshare.com/files/27458828 -O " + hgsc_celltype_path)
os.system("wget -q https://ndownloader.figshare.com/files/27458831 -O " + fl_celltype_path)
```

## Follicular Lymphoma Data

```python
follicular_adata = sc.read(sce_follicular_path)
fl_celltype_markers = pd.read_csv(fl_celltype_path, index_col=0)

follicular_adata.obs.index = follicular_adata.obs.index.astype("str")
follicular_adata.var.index = follicular_adata.var.index.astype("str")
follicular_adata.var_names_make_unique()
follicular_adata.obs_names_make_unique()

follicular_adata
```

### Create and fit CellAssign model

```python
follicular_bdata = follicular_adata[:, fl_celltype_markers.index].copy()
```

```python
lib_size = adata.X.sum(1)
adata.obs["size_factor"] = lib_size / np.mean(lib_size)
```

```python
scvi.external.CellAssign.setup_anndata(follicular_bdata, size_factor_key="size_factor")
```

```python
follicular_model = CellAssign(follicular_bdata, fl_celltype_markers)
follicular_model.train()
```

```python
follicular_model.history["elbo_validation"].plot()
```

### Predict and plot assigned cell types

```python
predictions = follicular_model.predict()
predictions.head()
```

```python
sns.clustermap(predictions, cmap="viridis")
```

```python
follicular_bdata.obs["cellassign_predictions"] = predictions.idxmax(axis=1).values
```

```python
# celltype is the original CellAssign prediction
sc.pl.umap(
    follicular_bdata,
    color=["celltype", "cellassign_predictions"],
    frameon=False,
    ncols=1,
)
```

### Model reproducibility

```python
df = follicular_bdata.obs
confusion_matrix = pd.crosstab(
    df["cellassign_predictions"],
    df["celltype"],
    rownames=["cellassign_predictions"],
    colnames=["Original predictions"],
)
confusion_matrix = confusion_matrix.div(confusion_matrix.sum(1), axis=0)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    confusion_matrix,
    cmap=sns.diverging_palette(245, 320, s=60, as_cmap=True),
    ax=ax,
    square=True,
    cbar_kws={"shrink": 0.4, "aspect": 12},
)
```

## HGSC Data

```python
hgsc_adata = scvi.data.read_h5ad(sce_hgsc_path)
hgsc_celltype_markers = pd.read_csv(hgsc_celltype_path, index_col=0)

hgsc_adata.var_names_make_unique()
hgsc_adata.obs_names_make_unique()

hgsc_adata
```

### Create and fit CellAssign model

```python
hgsc_bdata = hgsc_adata[:, hgsc_celltype_markers.index].copy()
```

```python
scvi.external.CellAssign.setup_anndata(hgsc_bdata, "size_factor")
```

```python
hgsc_model = CellAssign(hgsc_bdata, hgsc_celltype_markers)
hgsc_model.train()
```

```python
hgsc_model.history["elbo_validation"].plot()
```

### Predict and plot assigned cell types

```python
predictions_hgsc = hgsc_model.predict()
```

```python
predictions.head()
```

```python
import sys

# scipy builds the dendrogram recursively; with thousands of near one-hot rows the tree is
# deeper than Python's default recursion limit
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10 * len(predictions_hgsc)))
sns.clustermap(predictions_hgsc, cmap="viridis")
```

```python
hgsc_bdata.obs["cellassign_predictions"] = predictions_hgsc.idxmax(axis=1).values
```

```python
sc.pl.umap(
    hgsc_bdata,
    color=["celltype", "cellassign_predictions"],
    ncols=1,
    frameon=False,
)
```

### Model reproducibility

```python
df = hgsc_bdata.obs
confusion_matrix = pd.crosstab(
    df["cellassign_predictions"],
    df["celltype"],
    rownames=["cellassign_predictions"],
    colnames=["Original predictions"],
)
confusion_matrix = confusion_matrix.div(confusion_matrix.sum(1), axis=0)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    confusion_matrix,
    cmap=sns.diverging_palette(245, 320, s=60, as_cmap=True),
    ax=ax,
    square=True,
    cbar_kws={"shrink": 0.4, "aspect": 12},
)
```
