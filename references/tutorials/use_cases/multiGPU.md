<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/use_cases/multiGPU.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/use_cases/multiGPU.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Train a scVI model using multiGPU

In this simple tutorial, we will show hot to train an scvi-tools model using multiGPU.

SCVI-Tools v1.3.0 now support training on a multi GPU system, which can significantly speed up training and allow you to handle larger datasets. It is supported only on Nvidia GPUs and DDP with CUDA backend.

We will start by downloading sample dataset and perform the standrad preprocessing

```python
import tempfile

import scanpy as sc
import scvi
import seaborn as sns
import torch
from scvi.model import SCVI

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

```python
sc.set_figure_params(figsize=(6, 6), frameon=False)
sns.set_theme()
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()

%config InlineBackend.print_figure_kwargs={"facecolor": "w"}
%config InlineBackend.figure_format="retina"
```

```python
adata = scvi.data.heart_cell_atlas_subsampled(save_path=".")
```

Output:

```text
INFO     Downloading file at ./hca_subsampled_20k.h5ad

Downloading...:   0%|          | 0/65714.0 [00:00<?, ?it/s]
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

Output:

```text
/tmp/ipykernel_382/1663890796.py:1: FutureWarning: The argument layer is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.highly_variable_genes(
/tmp/ipykernel_382/1663890796.py:1: FutureWarning: The argument batch_key is deprecated and will be removed in the future. Use `batch` instead, e.g. `batch=A.obs['b']` for `batch_key='b'`.
  sc.pp.highly_variable_genes(
```

```python
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 18641 × 1200
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender', 'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region', 'sample', 'scrublet_score', 'source', 'type', 'version', 'cell_states', 'Used'
    var: 'gene_ids-Harvard-Nuclei', 'feature_types-Harvard-Nuclei', 'gene_ids-Sanger-Nuclei', 'feature_types-Sanger-Nuclei', 'gene_ids-Sanger-Cells', 'feature_types-Sanger-Cells', 'gene_ids-Sanger-CD45', 'feature_types-Sanger-CD45', 'n_counts', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'highly_variable_nbatches', 'variances_norm'
    uns: 'cell_type_colors', 'log1p', 'hvg'
    layers: None (.X), 'counts'
```

```python
scvi.model.SCVI.setup_anndata(
    adata,
    layer="counts",
    categorical_covariate_keys=["cell_source", "donor"],
    continuous_covariate_keys=["percent_mito", "percent_ribo"],
)
```

Lets compare the runtime of a single vs multigpu (X2) train for this small dataset (2 sessions of ddp cant be run in same session so we present the result of running single GPU here)

```python
# model_no_multigpu = SCVI(adata)
```

```python
# import time
# print("Single GPU SCVI train")
# start = time.time()
# model_no_multigpu.train(
#    max_epochs=100,
#    check_val_every_n_epoch=1,
# )
# print("done")
# end = time.time()
# print(f"Elapsed time: {end - start:.2f} seconds")
# Elapsed time: 62.12 seconds
```

```python
model = SCVI(adata)
```

Here we will set specific parameters (accelerator, devices and strategy) to be able to run this tutorial in an interactive environment such as jupyter or colab notebooks

```python
datasplitter_kwargs = {}
datasplitter_kwargs["drop_dataset_tail"] = True
datasplitter_kwargs["drop_last"] = False
```

```python
import time

print("multi GPU SCVI train")
start2 = time.time()
model.train(
    max_epochs=100,
    check_val_every_n_epoch=1,
    accelerator="gpu",
    devices=-1,
    datasplitter_kwargs=datasplitter_kwargs,
    strategy="ddp_notebook_find_unused_parameters_true",
)
print("done")
end2 = time.time()
print(f"Elapsed time: {end2 - start2:.2f} seconds")
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/train/_trainrunner.py:116: UserWarning: early_stopping was automatically disabled due to the use of DDP
  self.trainer = self._trainer_cls(
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

multi GPU SCVI train

Initializing distributed: GLOBAL_RANK: 0, MEMBER: 1/1

----------------------------------------------------------------------------------------------------
distributed_backend=nccl
All distributed processes registered. Starting with 1 processes
----------------------------------------------------------------------------------------------------


LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.

/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/100 [00:00<?, ?it/s]
/usr/local/lib/python3.13/site-packages/torch/autograd/graph.py:1113: UserWarning: The AccumulateGrad node's stream does not match the stream of the node that produced the incoming gradient. This may incur unnecessary synchronization and break CUDA graph capture if the AccumulateGrad node's stream is the default stream. This mismatch is caused by an AccumulateGrad node created prior to the current iteration being kept alive. This can happen if the autograd graph is still being kept alive by tensors such as the loss, or if you are using DDP, which will stash a reference to the node. To resolve the mismatch, delete all references to the autograd graph or ensure that DDP initialization is performed under the same stream as subs
[output shortened]
```

```python
model
```

Output:

```text
SCVI model with the following parameters:
n_hidden: 128, n_latent: 10, n_layers: 1, dropout_rate: 0.1, dispersion: gene, gene_likelihood: zinb,
latent_distribution: normal.
Training status: Trained
Model's adata is minified?: False
```

```python
assert model.is_trained
```

Model was trained and as can be seen faster than the single GPU version. If the data was larger we would have seen this gap increase.
We will continue the down stream analysis in the same manner as was previously done in other tutorials (get the latent representation, save and load the model and plot umaps of the embeddings.

```python
SCVI_LATENT_KEY = "X_scVI"
latent = model.get_latent_representation()
adata.obsm[SCVI_LATENT_KEY] = latent
latent.shape
```

Output:

```text
(18641, 10)
```

```python
model.save("scvi_model", overwrite=True)
```

```python
model = scvi.model.SCVI.load("scvi_model", adata=adata)
```

Output:

```text
INFO     File scvi_model/model.pt already downloaded
```

```python
model
```

Output:

```text
SCVI model with the following parameters:
n_hidden: 128, n_latent: 10, n_layers: 1, dropout_rate: 0.1, dispersion: gene, gene_likelihood: zinb,
latent_distribution: normal.
Training status: Trained
Model's adata is minified?: False
```

```python
# run PCA then generate UMAP plots
sc.tl.pca(adata)
sc.pp.neighbors(adata, n_pcs=30, n_neighbors=20)
sc.tl.umap(adata, min_dist=0.3)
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

Output:

```text
[figure]
[figure]
```

```python
# use scVI latent space for UMAP generation
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.3)
```

Output:

```text
/tmp/ipykernel_382/3314997607.py:2: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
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

Output:

```text
[figure]
[figure]
```

```python
# neighbors were already computed using scVI
SCVI_CLUSTERS_KEY = "leiden_scVI"
sc.tl.leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
```

Output:

```text
/tmp/ipykernel_382/3580189653.py:3: FutureWarning: The argument key_added is deprecated and will be removed in the future. Use `out` instead.
  sc.tl.leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
/usr/local/lib/python3.13/site-packages/scverse_misc/_deprecated/__init__.py:117: FutureWarning: The `igraph` and `networkit` implementations of leiden clustering are *orders of magnitude faster*. Set the flavor argument to (and install if needed) 'igraph' or 'networkit' to use them.
In the future, the default backend for leiden will be igraph instead of leidenalg. To achieve the future defaults please pass: `flavor='igraph'` and `n_iterations=2`.
  return func(*args, **kwargs)
```

```python
sc.pl.umap(
    adata,
    color=[SCVI_CLUSTERS_KEY],
    frameon=False,
)
```

Output:

```text
[figure]
```
