<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/custom_dl/ann_collection.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/custom_dl/ann_collection.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Train a scVI model using Anncollection dataloader wrapper

In this tutorial we will show how to apply the annCollection wrapper in scvi-tools to load and train SCANVI model on several adata's that are stored on disk

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import tempfile
from pathlib import Path

import anndata
import gdown
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import seaborn as sns
import torch
from anndata.experimental import AnnCollection
from scipy import sparse as sp
from scvi.dataloaders import CollectionAdapter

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

We will use 2 types of datasets : PBMC and Covid data, both from SCVI datasets repo

```python
# the data is from this scvi reproducibility notebook
# https://yoseflab.github.io/scvi-tools-reproducibility/scarches_totalvi_seurat_data/
if Path("./pbmc_seurat_v4.h5ad").exists() and Path("./covid_cite.h5ad").exists():
    print("Data already downloaded")
else:
    gdown.download(
        url="https://drive.google.com/uc?id=1X5N9rOaIqiGxZRyr1fyZ6NpDPeATXoaC",
        output="pbmc_seurat_v4.h5ad",
        quiet=False,
    )
    gdown.download(
        url="https://drive.google.com/uc?id=1JgaXNwNeoEqX7zJL-jJD3cfXDGurMrq9",
        output="covid_cite.h5ad",
        quiet=False,
    )
```

Output:

```text
Downloading...
From (original): https://drive.google.com/uc?id=1X5N9rOaIqiGxZRyr1fyZ6NpDPeATXoaC
From (redirected): https://drive.google.com/uc?id=1X5N9rOaIqiGxZRyr1fyZ6NpDPeATXoaC&confirm=t&uuid=30ed1c35-cc26-4b4a-be49-40df3b40ad5f
To: /__w/scvi-tutorials/scvi-tutorials/custom_dl/pbmc_seurat_v4.h5ad

  0%|          | 0.00/1.00G [00:00<?, ?B/s]
  0%|          | 524k/1.00G [00:00<07:08, 2.34MB/s]
  0%|          | 2.62M/1.00G [00:00<01:48, 9.26MB/s]
  1%|          | 10.5M/1.00G [00:00<00:34, 29.1MB/s]
  1%|▏         | 14.7M/1.00G [00:00<00:30, 32.6MB/s]
  2%|▏         | 18.4M/1.00G [00:00<00:29, 32.8MB/s]
  2%|▏         | 22.0M/1.00G [00:00<00:30, 32.4MB/s]
  3%|▎         | 27.8M/1.00G [00:00<00:28, 34.2MB/s]
  3%|▎         | 31.5M/1.00G [00:01<00:33, 28.6MB/s]
  4%|▎         | 36.2M/1.00G [00:01<00:32, 29.6MB/s]
  4%|▍         | 41.9M/1.00G [00:01<00:26, 35.9MB/s]
  5%|▍         | 46.1M/1.00G [00:01<00:31, 30.4MB/s]
  5%|▌         | 52.4M/1.00G [00:01<00:25, 37.2MB/s]
  6%|▌         | 56.6M/1.00G [00:01<00:29, 31.7MB/s]
  6%|▋         | 64.0M/1.00G [00:01<00:23, 40.5MB/s]
  7%|▋         | 68.7M/1.00G [00:02<00:24, 37.9MB/s]
  7%|▋         | 72.9M/1.00G [00:02<00:25, 36.5MB/s]
  8%|▊         | 77.1M/1.00G [00:02<00:27, 34.0MB/s]
  8%|▊         | 80.7M/1.00G [00:02<00:28, 32.8MB/s]
  8%|▊         | 84.9M/1.00G [00:02<00:26, 34.6MB/s]
  9%|▉         | 90.7M/1.00G [00:02<00:24, 37.6MB/s]
  9%|▉         | 94.9M/1.00G [00:02<00:25, 35.7MB/s]
 10%|█         | 101M/1.00G [00:03<00:49, 18.4MB/s]
 11%|█         | 108M/1.00G [00:03<00:36, 24.3MB/s]
 11%|█▏        | 114M/1.00G [00:03<00:30, 29.0MB/s]
[output shortened]
```

## Preprocessing of the data

```python
covid = sc.read("covid_cite.h5ad")
pbmc = sc.read("pbmc_seurat_v4.h5ad")
```

Output:

```text
/tmp/ipykernel_383/1796675867.py:1: FutureWarning: Import from `scanpy.io` instead
  covid = sc.read("covid_cite.h5ad")

/tmp/ipykernel_383/1796675867.py:2: FutureWarning: Import from `scanpy.io` instead
  pbmc = sc.read("pbmc_seurat_v4.h5ad")
```

```python
pbmc.obs["dataset"] = "pbmc"
```

```python
covid.obs["dataset"] = "covid"
```

```python
# take annotations from the `pbmc` dataset and leave annotations in `covid` as an Unknown (test)
covid.obs["celltype.l1"] = "Unknown"
```

Note covid datasets has more genes than the pbmc. We manualy inersect the correct genes.

```python
covid = covid[:, list(pbmc.var.index)]
```

```python
# create a fake counts layer to test training
covid.layers["test"] = covid.X.copy()
pbmc.layers["test"] = pbmc.X.copy()
covid.raw = covid
pbmc.raw = pbmc
```

Output:

```text
/tmp/ipykernel_383/3302453168.py:2: ImplicitModificationWarning: Setting element `.layers['test']` of view, initializing view as actual.
  covid.layers["test"] = covid.X.copy()
```

```python
covid
```

Output:

```text
AnnData object with n_obs × n_vars = 57669 × 20729
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'RNA_snn_res.0.4', 'seurat_clusters', 'set', 'Resp', 'disease', 'subj_code', 'covidpt_orhealth', 'mito', 'ncount', 'nfeat', 'bust_21', 'og_clust', 'severmod_other', 'og_clusts', 'nCount_ADT', 'nFeature_ADT', 'UMAP1', 'UMAP2', 'final_clust', 'final_clust_v2', 'new_pt_id', 'Resp_og', 'final_clust_withnum', 'final_clust_review', 'Age', 'Gender', 'Gender_num', 'dataset', 'celltype.l1'
    obsm: 'pro_exp'
    layers: None (.X), 'test'
```

```python
pbmc
```

Output:

```text
AnnData object with n_obs × n_vars = 161764 × 20729
    obs: 'nCount_ADT', 'nFeature_ADT', 'nCount_RNA', 'nFeature_RNA', 'orig.ident', 'lane', 'donor', 'time', 'celltype.l1', 'celltype.l2', 'celltype.l3', 'Phase', 'nCount_SCT', 'nFeature_SCT', 'X_index', 'dataset'
    obsm: 'protein_counts'
    layers: None (.X), 'test'
```

```python
# create an AnnCollection on a subset of the data
# we're subsetting purely for speed
adata = AnnCollection(
    [covid, pbmc],
    join_vars="inner",
    join_obs="inner",
    label="dataset",
)
adata
```

Output:

```text
AnnCollection object with n_obs × n_vars = 219433 × 20729
  constructed from 2 AnnData objects
    view of layers: None (.X), 'test'
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'nCount_ADT', 'nFeature_ADT', 'dataset', 'celltype.l1'
```

```python
collection_adapter = CollectionAdapter(adata)
collection_adapter
```

Output:

```text
Adapter for:
AnnCollection object with n_obs × n_vars = 219433 × 20729
  constructed from 2 AnnData objects
    view of layers: None (.X), 'test'
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'nCount_ADT', 'nFeature_ADT', 'dataset', 'celltype.l1'
```

```python
collection_adapter.adatas[0].X
```

Output:

```text
<Compressed Sparse Row sparse matrix of dtype 'float32'
	with 119919378 stored elements and shape (57669, 20729)>
```

But in this case we will run HVG selection first for both adatas together

```python
# have an object of 2 adatas from the collection concatenated together
adatas = anndata.concat([collection_adapter.adatas[0], collection_adapter.adatas[1]])
```

we will do the usuall HVG selection and count transformation on the data

```python
sc.pp.filter_genes(adatas, min_counts=3)
```

```python
sc.pp.normalize_total(adatas, target_sum=1e4)
sc.pp.log1p(adatas)
```

```python
sc.pp.highly_variable_genes(
    adatas,
    n_top_genes=1000,
    subset=True,
    layer="test",
    flavor="seurat_v3",
    batch_key="dataset",
)
```

Output:

```text
/tmp/ipykernel_383/1191391600.py:1: FutureWarning: The argument layer is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.highly_variable_genes(
/tmp/ipykernel_383/1191391600.py:1: FutureWarning: The argument batch_key is deprecated and will be removed in the future. Use `batch` instead, e.g. `batch=A.obs['b']` for `batch_key='b'`.
  sc.pp.highly_variable_genes(
```

```python
adatas
```

Output:

```text
AnnData object with n_obs × n_vars = 219433 × 1000
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'nCount_ADT', 'nFeature_ADT', 'dataset', 'celltype.l1'
    var: 'n_counts', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'highly_variable_nbatches', 'variances_norm'
    uns: 'log1p', 'hvg'
    layers: None (.X), 'test'
```

We can now save the adatas to disk to be used in anncollection

```python
adatas[adatas.obs.dataset == "covid"]
```

Output:

```text
View of AnnData object with n_obs × n_vars = 57669 × 1000
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'nCount_ADT', 'nFeature_ADT', 'dataset', 'celltype.l1'
    var: 'n_counts', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'highly_variable_nbatches', 'variances_norm'
    uns: 'log1p', 'hvg'
    layers: None (.X), 'test'
```

```python
adatas[adatas.obs.dataset == "pbmc"].write("pbmc_subset.h5ad")
```

Output:

```text
/tmp/ipykernel_383/3370582421.py:1: ImplicitModificationWarning: Trying to modify attribute `.obs` of view, initializing view as actual.
  adatas[adatas.obs.dataset == "pbmc"].write("pbmc_subset.h5ad")

/tmp/ipykernel_383/3370582421.py:1: ImplicitModificationWarning: Trying to modify attribute `.obs` of view, initializing view as actual.
  adatas[adatas.obs.dataset == "pbmc"].write("pbmc_subset.h5ad")
```

```python
adatas[adatas.obs.dataset == "covid"].write("covid_subset.h5ad")
```

Output:

```text
/tmp/ipykernel_383/2413057920.py:1: ImplicitModificationWarning: Trying to modify attribute `.obs` of view, initializing view as actual.
  adatas[adatas.obs.dataset == "covid"].write("covid_subset.h5ad")

/tmp/ipykernel_383/2413057920.py:1: ImplicitModificationWarning: Trying to modify attribute `.obs` of view, initializing view as actual.
  adatas[adatas.obs.dataset == "covid"].write("covid_subset.h5ad")
```

## Reload data after preprocessing into an AnndataCollection

```python
# we load the adataq in backed disk mode
covid_subset = sc.read("covid_subset.h5ad", backed="r")
pbmc_subset = sc.read("pbmc_subset.h5ad", backed="r")
```

Output:

```text
/tmp/ipykernel_383/1830621219.py:2: FutureWarning: Import from `scanpy.io` instead
  covid_subset = sc.read("covid_subset.h5ad", backed="r")
/tmp/ipykernel_383/1830621219.py:3: FutureWarning: Import from `scanpy.io` instead
  pbmc_subset = sc.read("pbmc_subset.h5ad", backed="r")
```

Note that our count data is in a sparse form, which is the only one supported currently when using the AnnCollection Wrapper in SCVI-Tools

```python
# create an AnnCollection on a subset of the adata's
adata = AnnCollection(
    [covid_subset, pbmc_subset],
    join_vars="inner",
    join_obs="inner",
    label="dataset",
)
print(adata)
```

Output:

```text
AnnCollection object with n_obs × n_vars = 219433 × 1000
  constructed from 2 AnnData objects
    view of layers: None (.X), 'test'
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'nCount_ADT', 'nFeature_ADT', 'dataset', 'celltype.l1'
```

### Build a wrapper AnnData around the collection

```python
collection_adapter = CollectionAdapter(adata)
collection_adapter
```

Output:

```text
Adapter for:
AnnCollection object with n_obs × n_vars = 219433 × 1000
  constructed from 2 AnnData objects
    view of layers: None (.X), 'test'
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'nCount_ADT', 'nFeature_ADT', 'dataset', 'celltype.l1'
```

```python
sp.issparse(collection_adapter.layers["test"])
```

Output:

```text
True
```

```python
scvi.model.SCANVI.setup_anndata(
    collection_adapter,
    layer="test",
    batch_key="dataset",
    labels_key="celltype.l1",
    unlabeled_category="Unknown",
)
```

```python
model = scvi.model.SCANVI(collection_adapter, n_latent=10)
```

```python
# we're only training for a few epochs to show it works
model.train(max_epochs=25, early_stopping=True)
```

Output:

```text
INFO     Training for 25 epochs.

GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/25 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=25` reached.
```

```python
SCANVI_LATENT_KEY = "X_scanVI"
latent = model.get_latent_representation()
latent.shape
```

Output:

```text
(219433, 10)
```

```python
adatas.obsm[SCANVI_LATENT_KEY] = latent
```

Generate predictions that will include the covid unknown cells types

```python
predictions = model.predict(collection_adapter)
```

```python
adatas.obs["predictions_scanvi"] = predictions
```

```python
adata.obs["predictions_scanvi"] = predictions
```

```python
collection_adapter.obs["predictions_scanvi"] = predictions
```

Lets compare the PCA vs SCANVI Integrations UMAP results.
In order to show the UMAP's we will save the generated embeddings in the adatas object.

```python
# run PCA then generate UMAP plots
sc.tl.pca(adatas)
sc.pp.neighbors(adatas, n_pcs=30, n_neighbors=20)
sc.tl.umap(adatas, min_dist=0.3)
```

```python
sc.pl.umap(
    adatas,
    color=["predictions_scanvi", "dataset"],
    frameon=False,
)
```

Output:

```text
[figure]
```

And for SCANVI Intgeration

```python
# use scVI latent space for UMAP generation
sc.pp.neighbors(adatas, use_rep=SCANVI_LATENT_KEY)
sc.tl.umap(adatas, min_dist=0.3)
```

Output:

```text
/tmp/ipykernel_383/77381613.py:2: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adatas, use_rep=SCANVI_LATENT_KEY)
```

```python
sc.pl.umap(
    adatas,
    color=["predictions_scanvi", "dataset"],
    frameon=False,
)
```

Output:

```text
[figure]
```

```python
# neighbors were already computed using scVI
SCVI_CLUSTERS_KEY = "leiden_scVI"
sc.tl.leiden(adatas, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
```

Output:

```text
/tmp/ipykernel_383/3118168013.py:3: FutureWarning: The argument key_added is deprecated and will be removed in the future. Use `out` instead.
  sc.tl.leiden(adatas, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
/usr/local/lib/python3.13/site-packages/scverse_misc/_deprecated/__init__.py:117: FutureWarning: The `igraph` and `networkit` implementations of leiden clustering are *orders of magnitude faster*. Set the flavor argument to (and install if needed) 'igraph' or 'networkit' to use them.
In the future, the default backend for leiden will be igraph instead of leidenalg. To achieve the future defaults please pass: `flavor='igraph'` and `n_iterations=2`.
  return func(*args, **kwargs)
```

```python
sc.pl.umap(
    adatas,
    color=[SCVI_CLUSTERS_KEY],
    frameon=False,
)
```

Output:

```text
[figure]
```

Confusion Matrix

```python
df = adatas.obs.groupby(["celltype.l1", "predictions_scanvi"]).size().unstack(fill_value=0)
norm_df = df / df.sum(axis=0)
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 8))
_ = plt.pcolor(norm_df)
_ = plt.xticks(np.arange(0.5, len(df.columns), 1), df.columns, rotation=90)
_ = plt.yticks(np.arange(0.5, len(df.index), 1), df.index)
plt.xlabel("Predicted")
plt.ylabel("Observed")
```

Output:

```text
Text(0, 0.5, 'Observed')
[figure]
```

```python
pd.crosstab(adatas.obs["celltype.l1"], adatas.obs["predictions_scanvi"])
```

Output:

```text
predictions_scanvi      B  CD4 T  CD8 T    DC   Mono     NK  other  other T
celltype.l1
B                   13798      0      1     0      1      0      0        0
CD4 T                   2  40910     56     0      0      3      5       25
CD8 T                   0    444  24953     0      2     31      1       38
DC                      0      0      0  3445    143      0      1        0
Mono                    0      2      1     2  49001      0      3        1
NK                      0      9      5     0      1  18647      0        2
Unknown              5679  11411   4911  5832  14132   7656   7227      821
other                   2     76     17     0    318     12   3013        4
other T                 0    136     94     0      2     30      0     6527
```

## Compare results

```python
from scib_metrics.benchmark import Benchmarker

bm = Benchmarker(
    adatas[list(np.random.choice(np.arange(adatas.n_obs), size=10000, replace=False)), :],
    batch_key="dataset",
    label_key="predictions_scanvi",
    embedding_obsm_keys=["X_pca", "X_scanVI"],
    n_jobs=-1,
)
bm.benchmark()
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scib_metrics/benchmark/_core.py:197: FutureWarning: The argument mask_var is deprecated and will be removed in the future. Use `mask` instead.
  sc.tl.pca(self._adata, svd_solver=self._solver, mask_var=None)

/usr/local/lib/python3.13/site-packages/scanpy/preprocessing/_pca/__init__.py:445: ImplicitModificationWarning: Trying to modify attribute `._uns` of view, initializing view as actual.
  adata.uns[keys.uns] = dict(

Computing neighbors:   0%|          | 0/2 [00:00<?, ?it/s]
Computing neighbors:  50%|█████     | 1/2 [00:01<00:01,  1.24s/it]
Computing neighbors: 100%|██████████| 2/2 [00:01<00:00,  1.35it/s]
Computing neighbors: 100%|██████████| 2/2 [00:01<00:00,  1.23it/s]
Embeddings:   0%|          | 0/2 [00:00<?, ?it/s]
Metrics:   0%|          | 0/11 [00:00<?, ?it/s]

Metrics:   0%|          | 0/11 [00:00<?, ?it/s, Bio conservation: isolated_labels]

WARNING:jax._src.xla_bridge:An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.

Metrics:   9%|▉         | 1/11 [00:00<00:09,  1.07it/s, Bio conservation: isolated_labels]

Metrics:   9%|▉         | 1/11 [00:01<00:09,  1.07it/s, Bio conservation: nmi_ari_cluster_labels_kmeans]

Metrics:  18%|█▊        | 2/11 [00:03<00:16,  1.87s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]

Metrics:  18%|█▊        | 2/11 [00:03<00:16,  1.87s/it, Bio conservation: silhouette_label]

Metrics:  27%|██▋       | 3/11 [00:03<00:10,  1.26s/it, Bio conservation: silhouette_label]

Metrics:  27%|██▋       | 3/11 [00:04<00:10,  1.26s/it, Bio conservation: clisi_knn]

Metrics:  36%|███▋      | 4/11 [00:04<00:07,  1.08s/it, Bio conservation: clisi_knn]
[output shortened]
```

```python
bm.plot_results_table(min_max_scale=False)
```

Output:

```text
[figure]
<plottable.table.Table at 0x78c89839f620>
```

Save and load model

```python
model.save("model_scanvi_anncollection", save_anndata=False, overwrite=True)

# Load model again
loaded_model = scvi.model.SCANVI.load("model_scanvi_anncollection", adata=collection_adapter)
loaded_model
```

Output:

```text
INFO     File model_scanvi_anncollection/model.pt already downloaded

ScanVI Model with the following params:
unlabeled_category: Unknown, n_hidden: 128, n_latent: 10, n_layers: 1, dropout_rate: 0.1, dispersion: gene,
gene_likelihood: zinb
Training status: Trained
Model's adata is minified?: False
```

```python
# We can continue training the loaded model
loaded_model.train(max_epochs=1)
```

Output:

```text
INFO     Training for 1 epochs.

GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/loops/fit_loop.py:538: Found 62 module(s) in eval mode at the start of training. This may lead to unexpected behavior during training. If this is intentional, you can ignore this warning.

Training:   0%|          | 0/1 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=1` reached.
```

```python
# loaded_model.registry
```
