<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/Tahoe100_mrVI.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/Tahoe100_mrVI.ipynb -->
<!-- last run with scvi-tools: 1.5.0; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# MrVI analysis over Tahoe100M cells dataset

MrVI (Multi-resolution Variational Inference) is a model for analyzing multi-sample single-cell RNA-seq data. 
This tutorial show how to do run MrVI in PyTorch version over the [Tahoe100M](https://doi.org/10.1101/2025.02.20.639398) cells dataset and perform basic analysis.

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rapids_singlecell as rsc
import scanpy as sc
import scvi
import scvi.hub
import seaborn as sns
import torch
from scvi.external import MRVI

sc.settings.n_jobs = -1

run_autotune = False
```

```python
# import inspect
# print(inspect.getsource(MRVI))
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.5.0
```

```python
sc.set_figure_params(figsize=(6, 6), frameon=False)
sns.set_theme()
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()
tahoe_data_dir = os.environ.get("TAHOE_DATA_DIR", "Tahoe100M")

%config InlineBackend.print_figure_kwargs={"facecolor": "w"}
%config InlineBackend.figure_format="retina"
```

```python
pd.set_option("display.max_rows", 50)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 1000)
```

## Get the data

We start by downloading the model from its hub in order to use its metadata
Note that the model is very large therefore it will take time to being download.

```python
# get the hub data
tahoe_hubmodel = scvi.hub.HubModel.pull_from_huggingface_hub(
    repo_name="vevotx/Tahoe-100M-SCVI-v1", cache_dir="."
)
```

Output:

```text
/tmp/ipykernel_1656166/472539365.py:2: UserWarning: No revision was passed, so the default (latest) revision will be used.
  tahoe_hubmodel = scvi.hub.HubModel.pull_from_huggingface_hub(

Downloading (incomplete total...): 0.00B [00:00, ?B/s]
Fetching 3 files:   0%|          | 0/3 [00:00<?, ?it/s]
```

```python
tahoe_hubmodel.model.adata.obs.head()
```

Output:

```text
INFO     Loading model...
INFO     File ./models--vevotx--Tahoe-100M-SCVI-v1/snapshots/b5283a73fbbed812a95264ace360da538b20af89/model.pt
         already downloaded

                       sample species  gene_count  tscp_count  mread_count  bc1_wind  bc2_wind  bc3_wind bc1_well bc2_well bc3_well                 id                     drugname_drugconc                drug  INT_ID  NUM.SNPS  NUM.READS demuxlet_call  BEST.LLK  NEXT.LLK  DIFF.LLK.BEST.NEXT  BEST.POSTERIOR  SNG.POSTERIOR  SNG.BEST.LLK  SNG.NEXT.LLK  SNG.ONLY.POSTERIOR  DBL.BEST.LLK  DIFF.LLK.SNG.DBL sublibrary     BARCODE  pcnt_mito   S_score  G2M_score phase pass_filter dataset  _scvi_batch  _scvi_labels  _scvi_observed_lib_size plate Cell_Name_Vevo Cell_ID_Cellosaur  observed_lib_size
BARCODE_SUB_LIB_ID
01_001_052-lib_1105  smp_1783    hg38        1878        2893         3284         1         1        52       A1       A1       E4  recgIHRi9MiCIr4CO  [('8-Hydroxyquinoline', 0.05, 'uM')]  8-Hydroxyquinoline     1.0     199.0      215.0       singlet    -50.74    -59.04                8.30           -55.0            1.0        -50.74        -87.96                 0.0        -59.04              8.30   lib_1105  01_001_052   0.019357  0.174603   0.179670   G2M        full       0            0             0                     2893     4         PANC-1         CVCL_0480               2893
01_001_105-lib_1105  smp_1783    hg38        1765        2434         2764         1         1       105       A1       A1    p2.A9  recgIHRi9MiCIr4CO  [('8-Hydroxyquinoline', 0.05, 'uM')]  8-Hydroxyquinoline     3.0     137.0      140.0       singlet    -37.97    -42.41                4.44           -43.0            1.0        -37.97        -64.52                 0.0        -42.41              4.44   lib_1105  01_001_105   0.029581  0.297619   0.342857   G2M        full       0            0             0                     2434     4          SW480         CVCL_0546               2434
01_001_165-lib_1105  smp_1783    hg38        3174        5691         6454         1         1       165       A1       A1    p2.F9  recgIHRi9MiCIr4CO  [('8-Hydroxyquinoline', 0.05, 'uM')]  8-Hydroxyquinoline     4.0     379.0      396.0       singlet   -129.66   -130.65                0.99          -130.0            1.0       -129.66       -186.89                 0.0       -130.65              0.99   lib_1105  01_001_165   0.031629  0.031746   0.099084   G2M        full       0            0             0                     56
[output shortened]
```

```python
# Load Cell Line Metadata
cell_lines = pd.read_csv(os.path.join(tahoe_data_dir, "cell_line_metadata.h5ad"))
cell_lines.head()
```

```python
# Load the .h5ad file
adata = sc.read_h5ad(os.path.join(tahoe_data_dir, "tahoe100m_sample_100000_rand.h5ad"))
adata.obs.head()
```

We use a subset of data, show the plates stratification and perform HVG filtering following by merging the metadata and split to train and test

```python
adata.obs.plate.value_counts()
```

Output:

```text
plate
plate4    28225
plate8    28225
plate3    28224
plate7    15326
Name: count, dtype: int64
```

```python
# HVG filtering
sc.pp.highly_variable_genes(
    adata, n_top_genes=15000, inplace=True, subset=True, flavor="seurat_v3", batch_key="plate"
)
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 100000 × 15000
    obs: 'drug', 'sample', 'BARCODE_SUB_LIB_ID', 'cell_line_id', 'moa-fine', 'canonical_smiles', 'pubchem_cid', 'plate', 'mean_gene_count', 'mean_tscp_count', 'mean_mread_count', 'mean_pcnt_mito', 'drugname_drugconc', 'targets', 'moa-broad', 'human-approved', 'clinical-trials', 'gpt-notes-approval'
    var: 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm', 'highly_variable_nbatches'
    uns: 'hvg'
    layers: None
```

```python
# merge metadata
adata.obs = adata.obs.merge(
    tahoe_hubmodel.model.adata.obs[
        [
            "Cell_Name_Vevo",
            "dataset",
            "phase",
            "observed_lib_size",
            "S_score",
            "G2M_score",
            "sublibrary",
        ]
    ],
    how="left",
    left_on="BARCODE_SUB_LIB_ID",
    right_index=True,
)
```

```python
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # freeze the state in `.raw`
```

```python
from sklearn.model_selection import train_test_split

train_ind, valid_ind = train_test_split(
    adata.obs.plate.index.astype(int), test_size=0.9, stratify=adata.obs.plate
)
```

### Init the model

```python
sample_key = "sample"  # target covariate sample/cell_line_id
batch_key = "plate"  # nuisance variable identifier
MRVI.setup_anndata(
    adata,
    sample_key=sample_key,
    batch_key=batch_key,
    layer="counts",
)
```

## Train mrVI

```python
import gc
import time

gc.collect()
start = time.time()
model = MRVI(adata)
model.train(
    max_epochs=400,
    early_stopping=True,
    plan_kwargs={"lr": 1e-3, "n_epochs_kl_warmup": 40},
    batch_size=512,
    early_stopping_patience=5,
    check_val_every_n_epoch=1,
    datasplitter_kwargs={"external_indexing": [np.array(train_ind), np.array(valid_ind)]},
)
end = time.time()
print(f"Elapsed time: {end - start:.2f} seconds")
```

Output:

```text
/tmp/ipykernel_1656166/3637733129.py:6: DeprecationWarning: You are using the Torch Version of MrVI, starting v1.4.3, This will become the default version of MrVI instead of the Jax backend version, which will be removed in v1.5
  model = MRVI(adata)
GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/loops/fit_loop.py:534: Found 1 module(s) in eval mode at the start of training. This may lead to unexpected behavior during training. If this is intentional, you can ignore this warning.

Training:   0%|          | 0/400 [00:00<?, ?it/s]
Monitored metric elbo_validation did not improve in the last 5 records. Best score: 1306.211. Signaling Trainer to stop.
Elapsed time: 322.68 seconds
```

```python
plt.plot(model.history["elbo_validation"])
plt.xlabel("Epoch")
plt.ylabel("Validation ELBO")
plt.show()
```

Output:

```text
[figure]
```

```python
plt.plot(model.history["reconstruction_loss_validation"])
plt.xlabel("Epoch")
plt.ylabel("Validation reconstruction_loss")
plt.show()
```

Output:

```text
[figure]
```

```python
plt.plot(model.history["kl_local_validation"])
plt.xlabel("Epoch")
plt.ylabel("Validation KL")
plt.show()
```

Output:

```text
[figure]
```

```python
plt.plot(model.history["elbo_train"])
plt.xlabel("Epoch")
plt.ylabel("Training ELBO")
plt.show()
```

Output:

```text
[figure]
```

```python
plt.plot(model.history["kl_local_train"])
plt.xlabel("Epoch")
plt.ylabel("Training KL")
plt.show()
```

Output:

```text
[figure]
```

## Visualize cell embeddings and sample distances

The latent representations of the cells can also be accessed and visualized using the get_latent_representation method. MrVI learns two latent representations: u and z. u is designed to capture broad cell states invariant to sample and nuisance covariates, while z augments u with sample-specific effects but remains corrected for nuisance covariate effects.

```python
# run PCA then generate UMAP plots
rsc.tl.pca(adata)
rsc.pp.neighbors(adata, n_pcs=50, n_neighbors=50)
rsc.tl.umap(adata, min_dist=0.1)
```

```python
sc.pl.umap(
    adata,
    color=["plate", "cell_line_id"],
    ncols=2,
    frameon=False,
)
```

Output:

```text
[figure]
```

```python
u = model.get_latent_representation()
adata.obsm["X_mrVI_Torch"] = u
rsc.pp.neighbors(adata, use_rep="X_mrVI_Torch")
rsc.tl.umap(adata, min_dist=0.3)
```

```python
u.shape
```

Output:

```text
(100000, 10)
```

```python
sc.pl.umap(
    adata,
    color=["plate", "cell_line_id"],
    frameon=False,
    ncols=2,
)
```

Output:

```text
[figure]
```

```python
sc.pl.umap(
    adata,
    color=["moa-broad", "phase"],
    frameon=False,
    ncols=2,
)
```

Output:

```text
[figure]
```

```python
sc.pl.umap(
    adata,
    color=["observed_lib_size", "S_score", "G2M_score"],
    frameon=False,
    ncols=3,
)
```

Output:

```text
[figure]
```

## Train regular SCVI model for comparison

```python
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=batch_key)
```

```python
model_scvi = scvi.model.SCVI(adata)
```

```python
model_scvi.train(
    max_epochs=100,
    early_stopping=True,
    check_val_every_n_epoch=1,
    datasplitter_kwargs={"external_indexing": [np.array(train_ind), np.array(valid_ind)]},
)
```

Output:

```text
GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/100 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=100` reached.
```

```python
plt.plot(model_scvi.history["elbo_validation"])
plt.xlabel("Epoch")
plt.ylabel("Validation ELBO")
plt.show()
```

Output:

```text
[figure]
```

```python
SCVI_LATENT_KEY = "X_scVI"
latent = model_scvi.get_latent_representation()
adata.obsm[SCVI_LATENT_KEY] = latent
latent.shape
```

Output:

```text
(100000, 10)
```

```python
# use scVI latent space for UMAP generation
rsc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
rsc.tl.umap(adata, min_dist=0.3)
```

```python
sc.pl.umap(
    adata,
    color=["plate", "cell_line_id"],
    title=["Plate ID SCVI", "Cell Line ID SCVI"],
    ncols=2,
    frameon=False,
)
```

Output:

```text
[figure]
```

```python
sc.pl.umap(
    adata,
    color=["moa-broad", "phase"],
    frameon=False,
    ncols=2,
)
```

Output:

```text
[figure]
```

```python
sc.pl.umap(
    adata,
    color=["observed_lib_size", "S_score", "G2M_score"],
    frameon=False,
    ncols=3,
)
```

Output:

```text
[figure]
```

## Compare results

```python
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
```

```python
bm = Benchmarker(
    adata[list(np.random.choice(np.arange(adata.n_obs), size=1000, replace=False)), :],
    batch_key="plate",
    bio_conservation_metrics=BioConservation(
        isolated_labels=True,
        nmi_ari_cluster_labels_leiden=True,
        silhouette_label=True,
        clisi_knn=True,
        nmi_ari_cluster_labels_kmeans=True,
    ),
    batch_correction_metrics=BatchCorrection(
        bras=True,
        pcr_comparison=True,
        kbet_per_label=True,
        graph_connectivity=False,
        ilisi_knn=True,
    ),
    label_key="cell_line_id",
    embedding_obsm_keys=["X_pca", "X_scVI", "X_mrVI_Torch"],
    n_jobs=-1,
)
bm.benchmark()
```

Output:

```text
/home/access/PycharmProjects/scib-metrics/src/scib_metrics/benchmark/_core.py:193: FutureWarning: Argument `use_highly_variable` is deprecated, consider using the mask argument. Use_highly_variable=True can be called through mask_var="highly_variable". Use_highly_variable=False can be called through mask_var=None
  sc.tl.pca(self._adata, svd_solver=self._solver, use_highly_variable=False)
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/scanpy/preprocessing/_pca/__init__.py:359: ImplicitModificationWarning: Setting element `.obsm['X_pca']` of view, initializing view as actual.
  adata.obsm[key_obsm] = x_pca
Computing neighbors: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 3/3 [00:01<00:00,  2.30it/s]
Embeddings:   0%|                                                                                                                                  | 0/3 [00:00<?, ?it/s]
Metrics:   0%|                                                                                                                                    | 0/10 [00:00<?, ?it/s]
Metrics:   0%|                                                                                                 | 0/10 [00:00<?, ?it/s, Bio conservation: isolated_labels]
Metrics:  10%|████████▉                                                                                | 1/10 [00:02<00:22,  2.49s/it, Bio conservation: isolated_labels]
Metrics:  10%|███████▌                                                                   | 1/10 [00:02<00:22,  2.49s/it, Bio conservation: nmi_ari_cluster_labels_leiden]
Metrics:  20%|███████████████                                                            | 2/10 [00:03<00:10,  1.36s/it, Bio conservation: nmi_ari_cluster_labels_leiden]
Metrics:  20%|███████████████                                                            | 2/10 [00:03<00:10,  1.36s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
Metrics:  30%|██████████████████████▌                                                    | 3/10 [00:05<00:14,  2.06s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
Metrics:  30%|██████████████████████████▍                                                             | 3/10 [00:06<00:14,  2.06s/it, Bio conservation: silhouette_label]
Metrics:  40%|███████████████████████████████████▏                                                    | 4/10 [00:06<00:08,  1.42s/it, Bio conservation: silhouette_label]
Metric
[output shortened]
```

```python
bm.plot_results_table(min_max_scale=False)
```

Output:

```text
[figure]
<plottable.table.Table at 0x7f1a2bb60d70>
```
