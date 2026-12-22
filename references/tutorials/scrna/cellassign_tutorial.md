<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/cellassign_tutorial.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/cellassign_tutorial.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Annotation with CellAssign

## Assigning single-cell RNA-seq data to known cell types

CellAssign is a probabilistic model that uses prior knowledge of cell-type marker genes to annotate scRNA data into predefined cell types. Unlike other methods for assigning cell types, CellAssign does not require labeled single cell data and only needs to know whether or not each given gene is a marker of each cell type. The original paper and R code are linked below.

Paper: [Probabilistic cell-type assignment of single-cell RNA-seq for tumor microenvironment profiling, *Nature Methods 2019*](https://www.nature.com/articles/s41592-019-0529-1)

Code: https://github.com/Irrationone/cellassign

This notebook will demonstrate how to use CellAssign on follicular lymphoma and HGSC scRNA data.

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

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

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.5.2
```

```{note}
You can modify `save_dir` below to change where the data files for this tutorial are saved.
```

```python
sc.set_figure_params(figsize=(6, 6), frameon=False)
sns.set_theme()
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()

%config InlineBackend.print_figure_kwargs={"facecolor": "w"}
%config InlineBackend.figure_format="retina"
```

To demonstrate CellAssign, we use the data from the original publication, which we converted into h5ad format. The data are originally available from here:

https://zenodo.org/record/3372746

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

Output:

```text
0
```

## Follicular Lymphoma Data

Load follicular lymphoma data and marker gene matrix (see Supplementary Table 2 from the original paper).

```python
follicular_adata = sc.read(sce_follicular_path)
fl_celltype_markers = pd.read_csv(fl_celltype_path, index_col=0)

follicular_adata.obs.index = follicular_adata.obs.index.astype("str")
follicular_adata.var.index = follicular_adata.var.index.astype("str")
follicular_adata.var_names_make_unique()
follicular_adata.obs_names_make_unique()

follicular_adata
```

Output:

```text
/tmp/ipykernel_384/3701865310.py:1: FutureWarning: Import from `scanpy.io` instead
  follicular_adata = sc.read(sce_follicular_path)

/usr/local/lib/python3.13/site-packages/scanpy/io/_read.py:691: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
  return read_h5ad(filename, backed=backed)
/usr/local/lib/python3.13/site-packages/scanpy/io/_read.py:691: UserWarning: Variable names are not unique. To make them unique, call `.var_names_make_unique`.
  return read_h5ad(filename, backed=backed)

AnnData object with n_obs × n_vars = 9156 × 33694
    obs: 'Sample', 'dataset', 'patient', 'timepoint', 'progression_status', 'patient_progression', 'sample_barcode', 'is_cell_control', 'total_features_by_counts', 'log10_total_features_by_counts', 'total_counts', 'log10_total_counts', 'pct_counts_in_top_50_features', 'pct_counts_in_top_100_features', 'pct_counts_in_top_200_features', 'pct_counts_in_top_500_features', 'total_features_by_counts_endogenous', 'log10_total_features_by_counts_endogenous', 'total_counts_endogenous', 'log10_total_counts_endogenous', 'pct_counts_endogenous', 'pct_counts_in_top_50_features_endogenous', 'pct_counts_in_top_100_features_endogenous', 'pct_counts_in_top_200_features_endogenous', 'pct_counts_in_top_500_features_endogenous', 'total_features_by_counts_feature_control', 'log10_total_features_by_counts_feature_control', 'total_counts_feature_control', 'log10_total_counts_feature_control', 'pct_counts_feature_control', 'pct_counts_in_top_50_features_feature_control', 'pct_counts_in_top_100_features_feature_control', 'pct_counts_in_top_200_features_feature_control', 'pct_counts_in_top_500_features_feature_control', 'total_features_by_counts_mitochondrial', 'log10_total_features_by_counts_mitochondrial', 'total_counts_mitochondrial', 'log10_total_counts_mitochondrial', 'pct_counts_mitochondrial', 'pct_counts_in_top_50_features_mitochondrial', 'pct_counts_in_top_100_features_mitochondrial', 'pct_counts_in_top_200_features_mitochondrial', 'pct_counts_in_top_500_features_mitochondrial', 'total_features_by_counts_ribosomal', 'log10_total_features_by_counts_ribosomal', 'total_counts_ribosomal', 'log10_total_counts_ribosomal', 'pct_counts_ribosomal', 'pct_counts_in_top_50_features_ribosomal', 'pct_counts_in_top_100_features_ribosomal', 'pct_counts_in_top_200_features_ribosomal', 'pct_counts_in_top_500_features_ribosomal', 'size_factor', 'cellassign_cluster_broad', 'cellassign_cluster_specific', 'B.c
[output shortened]
```

### Create and fit CellAssign model

The anndata object and cell type marker matrix should contain the same genes, so we index into `adata` to include only the genes from `marker_gene_mat`.

```python
follicular_bdata = follicular_adata[:, fl_celltype_markers.index].copy()
```

Then we setup anndata and initialize a `CellAssign` model. Here we set the `size_factor_key` to "size_factor", which is a column in `bdata.obs`.

```{note}
A size factor may be defined manually as scaled library size (total UMI count) and should not be placed on the log scale, as the model will do this manually. The library size should be computed before any gene subsetting (in this case, technically, a few notebook cells up).
```

This can be acheived as follows:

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

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/loops/fit_loop.py:321: The number of training batches (9) is smaller than the logging interval Trainer(log_every_n_steps=10). Set a lower value for log_every_n_steps if you want to see logs for the training epoch.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/400 [00:00<?, ?it/s]
Monitored metric elbo_validation did not improve in the last 15 records. Best score: 20.184. Signaling Trainer to stop.
```

Inspecting the convergence:

```python
follicular_model.history["elbo_validation"].plot()
```

Output:

```text
<Axes: xlabel='epoch'>
[figure]
```

### Predict and plot assigned cell types

Predict the soft cell type assignment probability for each cell.

```python
predictions = follicular_model.predict()
predictions.head()
```

Output:

```text
        B cells  Cytotoxic T cells   CD4 T cells           Tfh         other
0  1.000000e+00       1.971748e-16  2.332270e-11  4.605720e-13  1.090810e-10
1  1.000000e+00       1.126312e-18  7.889925e-14  9.161510e-16  5.378063e-13
2  1.000000e+00       1.445608e-23  1.004257e-18  8.941515e-21  9.393584e-18
3  1.000000e+00       2.512022e-39  1.676729e-32  2.820817e-35  4.558889e-29
4  2.223959e-17       2.720681e-13  9.994089e-01  5.918650e-04  9.924132e-19
```

We can visualize the probabilities of assignment with a heatmap that returns the probability matrix for each cell and cell type.

```python
sns.clustermap(predictions, cmap="viridis")
```

Output:

```text
<seaborn.matrix.ClusterGrid at 0x787b9293d2b0>
[figure]
```

We then create a UMAP plot labeled by maximum probability assignments from the CellAssign model. The left plot contains the true cell types and the right plot contains our model's predictions.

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

Output:

```text
[figure]
```

### Model reproducibility

We see that the scvi-tools implementation highly reproduces the original implementation's predictions.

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

Output:

```text
/tmp/ipykernel_384/1367569054.py:8: Pandas4Warning: Starting with pandas version 4.0 all arguments of sum will be keyword-only.
  confusion_matrix = confusion_matrix.div(confusion_matrix.sum(1), axis=0)

<Axes: xlabel='Original predictions', ylabel='cellassign_predictions'>
[figure]
```

## HGSC Data

We can repeat the same process for HGSC data.

```python
hgsc_adata = scvi.data.read_h5ad(sce_hgsc_path)
hgsc_celltype_markers = pd.read_csv(hgsc_celltype_path, index_col=0)

hgsc_adata.var_names_make_unique()
hgsc_adata.obs_names_make_unique()

hgsc_adata
```

Output:

```text
/tmp/ipykernel_384/199198750.py:1: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
  hgsc_adata = scvi.data.read_h5ad(sce_hgsc_path)
/tmp/ipykernel_384/199198750.py:1: UserWarning: Variable names are not unique. To make them unique, call `.var_names_make_unique`.
  hgsc_adata = scvi.data.read_h5ad(sce_hgsc_path)

AnnData object with n_obs × n_vars = 4848 × 33694
    obs: 'Sample', 'dataset', 'patient', 'timepoint', 'site', 'sample_barcode', 'is_cell_control', 'total_features_by_counts', 'log10_total_features_by_counts', 'total_counts', 'log10_total_counts', 'pct_counts_in_top_50_features', 'pct_counts_in_top_100_features', 'pct_counts_in_top_200_features', 'pct_counts_in_top_500_features', 'total_features_by_counts_endogenous', 'log10_total_features_by_counts_endogenous', 'total_counts_endogenous', 'log10_total_counts_endogenous', 'pct_counts_endogenous', 'pct_counts_in_top_50_features_endogenous', 'pct_counts_in_top_100_features_endogenous', 'pct_counts_in_top_200_features_endogenous', 'pct_counts_in_top_500_features_endogenous', 'total_features_by_counts_feature_control', 'log10_total_features_by_counts_feature_control', 'total_counts_feature_control', 'log10_total_counts_feature_control', 'pct_counts_feature_control', 'pct_counts_in_top_50_features_feature_control', 'pct_counts_in_top_100_features_feature_control', 'pct_counts_in_top_200_features_feature_control', 'pct_counts_in_top_500_features_feature_control', 'total_features_by_counts_mitochondrial', 'log10_total_features_by_counts_mitochondrial', 'total_counts_mitochondrial', 'log10_total_counts_mitochondrial', 'pct_counts_mitochondrial', 'pct_counts_in_top_50_features_mitochondrial', 'pct_counts_in_top_100_features_mitochondrial', 'pct_counts_in_top_200_features_mitochondrial', 'pct_counts_in_top_500_features_mitochondrial', 'total_features_by_counts_ribosomal', 'log10_total_features_by_counts_ribosomal', 'total_counts_ribosomal', 'log10_total_counts_ribosomal', 'pct_counts_ribosomal', 'pct_counts_in_top_50_features_ribosomal', 'pct_counts_in_top_100_features_ribosomal', 'pct_counts_in_top_200_features_ribosomal', 'pct_counts_in_top_500_features_ribosomal', 'size_factor', 'cellassign_cluster_broad', 'cellassign_cluster_specific', 'B.cells..broad.', 'T.cells..broad.', 'Monocyte.Macrophage..broad.', 'Epithelial.cells..broad.', 'Ovarian.stromal.cells..broad.', 'Ovarian.myofibroblast..broad.', 'Vascular.smooth.muscle.cells..broad.', 'Endothelial.cells
[output shortened]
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

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/loops/fit_loop.py:321: The number of training batches (5) is smaller than the logging interval Trainer(log_every_n_steps=10). Set a lower value for log_every_n_steps if you want to see logs for the training epoch.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/400 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=400` reached.
```

```python
hgsc_model.history["elbo_validation"].plot()
```

Output:

```text
<Axes: xlabel='epoch'>
[figure]
```

### Predict and plot assigned cell types

```python
predictions_hgsc = hgsc_model.predict()
```

```python
predictions.head()
```

Output:

```text
        B cells  Cytotoxic T cells   CD4 T cells           Tfh         other
0  1.000000e+00       1.971748e-16  2.332270e-11  4.605720e-13  1.090810e-10
1  1.000000e+00       1.126312e-18  7.889925e-14  9.161510e-16  5.378063e-13
2  1.000000e+00       1.445608e-23  1.004257e-18  8.941515e-21  9.393584e-18
3  1.000000e+00       2.512022e-39  1.676729e-32  2.820817e-35  4.558889e-29
4  2.223959e-17       2.720681e-13  9.994089e-01  5.918650e-04  9.924132e-19
```

```python
import sys

# scipy builds the dendrogram recursively; with thousands of near one-hot rows the tree is
# deeper than Python's default recursion limit
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10 * len(predictions_hgsc)))
sns.clustermap(predictions_hgsc, cmap="viridis")
```

Output:

```text
<seaborn.matrix.ClusterGrid at 0x787b12c5de50>
[figure]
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

Output:

```text
[figure]
```

### Model reproducibility

```
```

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

Output:

```text
/tmp/ipykernel_384/549557664.py:8: Pandas4Warning: Starting with pandas version 4.0 all arguments of sum will be keyword-only.
  confusion_matrix = confusion_matrix.div(confusion_matrix.sum(1), axis=0)

<Axes: xlabel='Original predictions', ylabel='cellassign_predictions'>
[figure]
```
