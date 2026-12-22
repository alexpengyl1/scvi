<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/hub/Tahoe100.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/hub/Tahoe100.ipynb -->
<!-- last run with scvi-tools: 1.3.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Use pretrained models of scVI-hub for Tahoe100M

This notebook represent an example of how to perform downstream anaylsis on a pretrained SCVI model that was minified and saved in a model hub.
In this case we use the model that was trained based on the [Tahoe100M](https://doi.org/10.1101/2025.02.20.639398) dataset , by [Vevo Therapuetics](https://www.tahoebio.ai/news/open-sourcing-tahoe-100m). See link to model hub [here](https://huggingface.co/tahoebio/Tahoe-100M-SCVI-v1)

**Steps performed**:

1. Loading the minified data from AWS
2. Setting up minified model with minified data
3. Visualize the latent space
4. Perform differential expression and visualize with interactive volcano plot and heatmap using Plotly

```python
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import scvi.hub
import seaborn as sns
import torch

sc.settings.n_jobs = -1
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.3.2
```

```python
sc.set_figure_params(figsize=(6, 6), frameon=False)
sns.set_theme()
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()

%config InlineBackend.print_figure_kwargs={"facecolor": "w"}
%config InlineBackend.figure_format="retina"
```

## Get the data

We start by downloading the model from its hub. 
Note that the model is very large therefore it will take time to being download.

```python
tahoe_hubmodel = scvi.hub.HubModel.pull_from_huggingface_hub(
    repo_name="vevotx/Tahoe-100M-SCVI-v1", cache_dir="."
)
```

Output:

```text
/tmp/ipykernel_37050/2829754636.py:1: UserWarning: No revision was passed, so the default (latest) revision will be used.
  tahoe_hubmodel = scvi.hub.HubModel.pull_from_huggingface_hub(

Fetching 3 files:   0%|          | 0/3 [00:00<?, ?it/s]
```

We can see the model card

```python
# This will be a bit long to scroll, but has all the info
# tahoe_hubmodel
```

We will extract he model and the minifed adata

```python
tahoe = tahoe_hubmodel.model
tahoe
```

Output:

```text
INFO     Loading model...
INFO     File ./models--vevotx--Tahoe-100M-SCVI-v1/snapshots/b5283a73fbbed812a95264ace360da538b20af89/model.pt
         already downloaded

SCVI model with the following parameters:
n_hidden: 128, n_latent: 10, n_layers: 1, dropout_rate: 0.1, dispersion: gene, gene_likelihood: nb,
latent_distribution: normal.
Training status: Trained
Model's adata is minified?: True
```

```python
tahoe.adata
```

Output:

```text
AnnData object with n_obs × n_vars = 95624334 × 62710
    obs: 'sample', 'species', 'gene_count', 'tscp_count', 'mread_count', 'bc1_wind', 'bc2_wind', 'bc3_wind', 'bc1_well', 'bc2_well', 'bc3_well', 'id', 'drugname_drugconc', 'drug', 'INT_ID', 'NUM.SNPS', 'NUM.READS', 'demuxlet_call', 'BEST.LLK', 'NEXT.LLK', 'DIFF.LLK.BEST.NEXT', 'BEST.POSTERIOR', 'SNG.POSTERIOR', 'SNG.BEST.LLK', 'SNG.NEXT.LLK', 'SNG.ONLY.POSTERIOR', 'DBL.BEST.LLK', 'DIFF.LLK.SNG.DBL', 'sublibrary', 'BARCODE', 'pcnt_mito', 'S_score', 'G2M_score', 'phase', 'pass_filter', 'dataset', '_scvi_batch', '_scvi_labels', '_scvi_observed_lib_size', 'plate', 'Cell_Name_Vevo', 'Cell_ID_Cellosaur', 'observed_lib_size'
    var: 'gene_id', 'genome', 'SUB_LIB_ID'
    uns: '_scvi_adata_minify_type', '_scvi_manager_uuid', '_scvi_uuid'
    obsm: 'X_latent_qzm', 'X_latent_qzv', 'scvi_latent_qzm', 'scvi_latent_qzv'
    layers: 'counts'
```

```python
tahoe.view_anndata_setup()
```

Output:

```text
Anndata setup with scvi-tools version 1.3.2.

Setup via `SCVI.setup_anndata` with arguments:

{
│   'layer': 'counts',
│   'batch_key': None,
│   'labels_key': None,
│   'size_factor_key': 'tscp_count',
│   'categorical_covariate_keys': None,
│   'continuous_covariate_keys': None
}

          Summary Statistics
┏━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃     Summary Stat Key     ┃  Value   ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│         n_batch          │    1     │
│         n_cells          │ 95624334 │
│ n_extra_categorical_covs │    0     │
│ n_extra_continuous_covs  │    0     │
│         n_labels         │    1     │
│       n_latent_qzm       │    10    │
│       n_latent_qzv       │    10    │
│          n_vars          │  62710   │
└──────────────────────────┴──────────┘

                       Data Registry
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃   Registry Key    ┃         scvi-tools Location          ┃
[output shortened]
```

```python
# from pprint import pprint
# pprint(tahoe.registry)
```

## Get the latent space

```python
SCVI_LATENT_KEY = "X_scVI"
latent = tahoe.get_latent_representation()
tahoe.adata.obsm[SCVI_LATENT_KEY] = latent
latent.shape
```

Output:

```text
(95624334, 10)
```

```python
# we visualize a subset of the results to avoid meaningless overplotting.
subset_adata = tahoe.adata[np.random.randint(0, tahoe.adata.shape[0], (1_000_000,))]
subset_adata
```

Output:

```text
View of AnnData object with n_obs × n_vars = 1000000 × 62710
    obs: 'sample', 'species', 'gene_count', 'tscp_count', 'mread_count', 'bc1_wind', 'bc2_wind', 'bc3_wind', 'bc1_well', 'bc2_well', 'bc3_well', 'id', 'drugname_drugconc', 'drug', 'INT_ID', 'NUM.SNPS', 'NUM.READS', 'demuxlet_call', 'BEST.LLK', 'NEXT.LLK', 'DIFF.LLK.BEST.NEXT', 'BEST.POSTERIOR', 'SNG.POSTERIOR', 'SNG.BEST.LLK', 'SNG.NEXT.LLK', 'SNG.ONLY.POSTERIOR', 'DBL.BEST.LLK', 'DIFF.LLK.SNG.DBL', 'sublibrary', 'BARCODE', 'pcnt_mito', 'S_score', 'G2M_score', 'phase', 'pass_filter', 'dataset', '_scvi_batch', '_scvi_labels', '_scvi_observed_lib_size', 'plate', 'Cell_Name_Vevo', 'Cell_ID_Cellosaur', 'observed_lib_size'
    var: 'gene_id', 'genome', 'SUB_LIB_ID'
    uns: '_scvi_adata_minify_type', '_scvi_manager_uuid', '_scvi_uuid'
    obsm: 'X_latent_qzm', 'X_latent_qzv', 'scvi_latent_qzm', 'scvi_latent_qzv', 'X_scVI'
    layers: 'counts'
```

```python
subset_adata.X.shape
```

Output:

```text
(1000000, 62710)
```

```python
import gc

gc.collect()
```

Output:

```text
0
```

## Exploritory Analysis

```python
tahoe.adata.obs.head()
```

Output:

```text
                       sample species  gene_count  tscp_count  mread_count  \
BARCODE_SUB_LIB_ID
01_001_052-lib_1105  smp_1783    hg38        1878        2893         3284
01_001_105-lib_1105  smp_1783    hg38        1765        2434         2764
01_001_165-lib_1105  smp_1783    hg38        3174        5691         6454
01_003_094-lib_1105  smp_1783    hg38        1380        1804         2050
01_003_164-lib_1105  smp_1783    hg38        1179        1514         1715

                     bc1_wind  bc2_wind  bc3_wind bc1_well bc2_well  ...  \
BARCODE_SUB_LIB_ID                                                   ...
01_001_052-lib_1105         1         1        52       A1       A1  ...
01_001_105-lib_1105         1         1       105       A1       A1  ...
01_001_165-lib_1105         1         1       165       A1       A1  ...
01_003_094-lib_1105         1         3        94       A1       A3  ...
01_003_164-lib_1105         1         3       164       A1       A3  ...

                    phase pass_filter dataset _scvi_batch  _scvi_labels  \
BARCODE_SUB_LIB_ID
01_001_052-lib_1105   G2M        full       0           0             0
01_001_105-lib_1105   G2M        full       0           0             0
01_001_165-lib_1105   G2M        full       0           0             0
01_003_094-lib_1105   G2M        full       0           0             0
01_003_164-lib_1105    G1        full       0           0             0

                     _scvi_observed_lib_size  plate Cell_Name_Vevo  \
BARCODE_SUB_LIB_ID
01_001_052-lib_1105                     2893      4         PANC-1
01_001_105-lib_1105                     2434      4          SW480
01_001_165-lib_1105                     5691      4         SW1417
01_003_094-lib_1105                     1804      4         SW1417
[output shortened]
```

```python
# confuison table of plates and cell type (they are spread evently)
pd.crosstab(subset_adata.obs.plate, subset_adata.obs.Cell_ID_Cellosaur)
```

Output:

```text
Cell_ID_Cellosaur  CVCL_0023  CVCL_0332  CVCL_0292  CVCL_1285  CVCL_0069  \
plate
1                       1605        866        785       1649        699
2                       2331       1249       1288       2660       1063
3                       1286        817        475       1533        538
4                       2181       1157       1044       2310       1093
5                       1931       1209        684       2282       1056
6                       2321       1122       1261       2508       1307
7                       1379       1147        796       2001        968
8                       2063       1550       1696       2856       1642
9                       1340       1084       1019       1896        967
10                      1945       1537       1342       2968       1433
11                      1843       1716       1122       2866       1097
12                      2616       1963       1863       3943       1876
13                      2026       1555       1568       2931       1638
14                      1814       1028        887       2220        939

Cell_ID_Cellosaur  CVCL_1056  CVCL_1381  CVCL_0218  CVCL_0320  CVCL_0546  ...  \
plate                                                                     ...
1                       1172       1128       1056       1648       3410  ...
2                       1856       1624       1344       2035       5109  ...
3                       1123       1031        537       1131       2394  ...
4                       1867       1616       1089       1681       4242  ...
5                       1975       1560        786       1463       3108  ...
6                       1935       1811       1153       1689       4736  ...
7                       1843       1492        693       1149       3210  ...
8                       2380       2062       1472       1898       6383  ...
9                       1702       1322        924       1348       4024  ...
10                      2434       1897       1241       1732       5459  ...
11                      2602       1616       1083       1671       4643  ...
[output shortened]
```

```python
# integration of drugs and cell type (certain type of cancer are given certian type of drugs)
df = subset_adata.obs.groupby(["drug", "Cell_ID_Cellosaur"]).size().unstack(fill_value=0)
norm_df = df / df.sum(axis=0)
plt.figure(figsize=(8, 8))
_ = plt.pcolor(norm_df)
_ = plt.xticks(np.arange(0.5, len(df.columns), 1), df.columns, rotation=90)
_ = plt.yticks(np.arange(0.5, len(df.index), 1), df.index)
plt.xlabel("Cell_ID_Cellosaur")
plt.ylabel("drug")
```

Output:

```text
/tmp/ipykernel_37050/3072969794.py:2: FutureWarning: The default of observed=False is deprecated and will be changed to True in a future version of pandas. Pass observed=False to retain current behavior or observed=True to adopt the future default and silence this warning.
  df = subset_adata.obs.groupby(["drug", "Cell_ID_Cellosaur"]).size().unstack(fill_value=0)

Text(0, 0.5, 'drug')
[figure]
```

### Visualization with batch correction (scVI)

```python
gc.collect()
```

Output:

```text
0
```

```python
# use scVI latent space for UMAP generation
sc.pp.neighbors(subset_adata, use_rep=SCVI_LATENT_KEY)
sc.tl.umap(subset_adata, min_dist=0.3)
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/anndata/_core/anndata.py:1756: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
  utils.warn_names_duplicates("obs")
```

```python
# because we have so many drugs, we wont plot the umap here
# sc.pl.umap(
#    subset_adata,
#    color=["drug"],
#    frameon=False,
# )
```

```python
sc.pl.umap(
    subset_adata,
    color=["plate", "Cell_ID_Cellosaur"],
    ncols=2,
    frameon=False,
)
```

Output:

```text
[figure]
```

### Visualization PCA

In order to save time we will subset the data even further

```python
subset_adata2 = subset_adata[np.random.randint(0, subset_adata.shape[0], (100_000,))]
subset_adata2
```

Output:

```text
View of AnnData object with n_obs × n_vars = 100000 × 62710
    obs: 'sample', 'species', 'gene_count', 'tscp_count', 'mread_count', 'bc1_wind', 'bc2_wind', 'bc3_wind', 'bc1_well', 'bc2_well', 'bc3_well', 'id', 'drugname_drugconc', 'drug', 'INT_ID', 'NUM.SNPS', 'NUM.READS', 'demuxlet_call', 'BEST.LLK', 'NEXT.LLK', 'DIFF.LLK.BEST.NEXT', 'BEST.POSTERIOR', 'SNG.POSTERIOR', 'SNG.BEST.LLK', 'SNG.NEXT.LLK', 'SNG.ONLY.POSTERIOR', 'DBL.BEST.LLK', 'DIFF.LLK.SNG.DBL', 'sublibrary', 'BARCODE', 'pcnt_mito', 'S_score', 'G2M_score', 'phase', 'pass_filter', 'dataset', '_scvi_batch', '_scvi_labels', '_scvi_observed_lib_size', 'plate', 'Cell_Name_Vevo', 'Cell_ID_Cellosaur', 'observed_lib_size'
    var: 'gene_id', 'genome', 'SUB_LIB_ID'
    uns: '_scvi_adata_minify_type', '_scvi_manager_uuid', '_scvi_uuid', 'neighbors', 'umap', 'plate_colors', 'Cell_ID_Cellosaur_colors'
    obsm: 'X_latent_qzm', 'X_latent_qzv', 'scvi_latent_qzm', 'scvi_latent_qzv', 'X_scVI', 'X_umap'
    layers: 'counts'
    obsp: 'distances', 'connectivities'
```

```python
# run PCA then generate UMAP plots (here no results will be shown as no raw data exists)
sc.tl.pca(subset_adata2)
sc.pp.neighbors(subset_adata2, n_pcs=50, n_neighbors=50)
sc.tl.umap(subset_adata2, min_dist=0.1)
```

```python
# sc.pl.umap(
#    subset_adata2,
#    color=["plate", "Cell_ID_Cellosaur"],
#    frameon=False,
# )
```

### Clustering on the scVI latent space

```python
# neighbors were already computed using scVI
SCVI_CLUSTERS_KEY = "leiden_scVI"
sc.tl.leiden(subset_adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
```

Output:

```text
/tmp/ipykernel_37050/788717315.py:3: FutureWarning: In the future, the default backend for leiden will be igraph instead of leidenalg.

 To achieve the future defaults please pass: flavor="igraph" and n_iterations=2.  directed must also be False to work with igraph's implementation.
  sc.tl.leiden(subset_adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
```

```python
sc.pl.umap(
    subset_adata,
    color=[SCVI_CLUSTERS_KEY],
    frameon=False,
)
```

Output:

```text
[figure]
```

```python
# integration of leiden clsuters and cell type
df = subset_adata.obs.groupby(["leiden_scVI", "Cell_ID_Cellosaur"]).size().unstack(fill_value=0)
norm_df = df / df.sum(axis=0)
plt.figure(figsize=(8, 8))
_ = plt.pcolor(norm_df)
_ = plt.xticks(np.arange(0.5, len(df.columns), 1), df.columns, rotation=90)
_ = plt.yticks(np.arange(0.5, len(df.index), 1), df.index)
plt.xlabel("Cell_ID_Cellosaur")
plt.ylabel("leiden_scVI")
```

Output:

```text
/tmp/ipykernel_37050/3155172663.py:2: FutureWarning: The default of observed=False is deprecated and will be changed to True in a future version of pandas. Pass observed=False to retain current behavior or observed=True to adopt the future default and silence this warning.
  df = subset_adata.obs.groupby(["leiden_scVI", "Cell_ID_Cellosaur"]).size().unstack(fill_value=0)

Text(0, 0.5, 'leiden_scVI')
[figure]
```

### SCANVI

Running scanvi from the scvi model will require the original counts matrix and cant be done, as count matrix is all 0.

```python
gc.collect()
```

Output:

```text
0
```

```python
tahoe.save("tahoe_tmp", save_anndata=True, overwrite=True)
```

```python
tahoe_loaded = scvi.model.SCVI.load("tahoe_tmp", adata=tahoe.adata)
```

Output:

```text
INFO     File tahoe_tmp/model.pt already downloaded
```

```python
tahoe_loaded.minify_adata(minified_data_type="latent_posterior_parameters_with_counts")
```

Output:

```text
INFO     Input AnnData not setup with scvi-tools. attempting to transfer AnnData setup
INFO     Generating sequential column names
INFO     Generating sequential column names
```

```python
# predict on drug?
tahoe_scanvi = scvi.model.SCANVI.from_scvi_model(
    tahoe_loaded,
    unlabeled_category="Unknown",
    labels_key="drug",
)
```

```python
tahoe_loaded.adata.X
```

Output:

```text
<Compressed Sparse Row sparse matrix of dtype 'float64'
	with 0 stored elements and shape (95624334, 62710)>
```

```python
# tahoe_scanvi.train(max_epochs=5,batch_size=64) #this fails in the workstation
```

```python
predictions = tahoe_scanvi.predict(subset_adata)
subset_adata.obs["predictions_scanvi"] = predictions
# predictions
```

Output:

```text
INFO     Input AnnData not setup with scvi-tools. attempting to transfer AnnData setup
```

See the predictions confusion matrix

```python
df = subset_adata.obs.groupby(["drug", "predictions_scanvi"]).size().unstack(fill_value=0)
norm_df = df / df.sum(axis=0)
```

Output:

```text
/tmp/ipykernel_37050/3390525814.py:1: FutureWarning: The default of observed=False is deprecated and will be changed to True in a future version of pandas. Pass observed=False to retain current behavior or observed=True to adopt the future default and silence this warning.
  df = subset_adata.obs.groupby(["drug", "predictions_scanvi"]).size().unstack(fill_value=0)
```

```python
print("The overall Accuracy is:", np.round(np.trace(norm_df), 2))
```

Output:

```text
The overall Accuracy is: 0.63
```

We create the scanvi embeddings as well (if model was trained)

```python
SCANVI_LATENT_KEY = "X_scanVI"
# latent_scanvi = tahoe_scanvi.get_latent_representation(subset_adata2)
# subset_adata2.obsm[SCANVI_LATENT_KEY] = latent_scanvi
```

```python
# use scVI latent space for UMAP generation
# sc.pp.neighbors(subset_adata2, use_rep=SCANVI_LATENT_KEY)
# sc.tl.umap(subset_adata2, min_dist=0.3)
```

```python
# sc.pl.umap(
#    subset_adata2,
#    color=["plate", "Cell_ID_Cellosaur"],
#    ncols=2,
#    frameon=False,
# )
```

### Perform Integration Analysis

```python
from scib_metrics.benchmark import Benchmarker

bm = Benchmarker(
    subset_adata2,
    batch_key="plate",
    label_key="Cell_ID_Cellosaur",
    embedding_obsm_keys=["X_pca", "X_scVI"],
    n_jobs=-1,
)
bm.benchmark()
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/scanpy/preprocessing/_pca/__init__.py:438: FutureWarning: Argument `use_highly_variable` is deprecated, consider using the mask argument. Use_highly_variable=True can be called through mask_var="highly_variable". Use_highly_variable=False can be called through mask_var=None
  warn(msg, FutureWarning)
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/sklearn/decomposition/_pca.py:794: RuntimeWarning: invalid value encountered in divide
  self.explained_variance_ratio_ = self.explained_variance_ / total_var
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/anndata/_core/anndata.py:1756: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
  utils.warn_names_duplicates("obs")
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/anndata/_core/anndata.py:1756: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
  utils.warn_names_duplicates("obs")
Computing neighbors: 100%|██████████████████████████████████████████████████████████████| 2/2 [00:43<00:00, 21.67s/it]
Embeddings:   0%|                                                                               | 0/2 [00:00<?, ?it/s]
rics:   0%|                                                                                 | 0/10 [00:00<?, ?it/s]
rics:   0%|                                              | 0/10 [00:00<?, ?it/s, Bio conservation: isolated_labels]
rics:  10%|███▋                                 | 1/10 [04:11<37:40, 251.15s/it, Bio conservation: isolated_labels]
rics:  10%|██▎                    | 1/10 [04:11<37:40, 251.15s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
rics:  20%|████▌                  | 2/10 [04:13<13:57, 104.72s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
rics:  20%|███████▏                            | 2/10 [04:13<13:57, 104.72s/it, Bio conservation: silhouette_label]
rics:  30%|██████████▊                         | 3/10 [08:24<20:01, 171.66s/it, Bio conservation: silhouette_label]
rics:  30%|████████████▉                              | 3/10 [08:24<20:01, 171.66s/it, Bio conservation: clisi_knn]
rics:  40%|█████████████████▏                         | 4/10 [09:20<12:35, 125.87s/it, Bio conservation: clisi_knn]
rics:  40%|██████████████▍                     | 4/10 [09:20<12:35, 125.87s/it, Batch correction: silhouette_batch]
rics:  50%|██████████████████▌                  | 5/10 [09:53<07:42, 92
[output shortened]
```

```python
bm.plot_results_table(min_max_scale=False)
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/numpy/lib/nanfunctions.py:1215: RuntimeWarning: Mean of empty slice
  return np.nanmean(a, axis, out=out, keepdims=keepdims)
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/numpy/lib/nanfunctions.py:1215: RuntimeWarning: Mean of empty slice
  return np.nanmean(a, axis, out=out, keepdims=keepdims)

[figure]
<plottable.table.Table at 0x7f036c17d670>
```

## Performing Differential Expression in scVI

While we only have access to the minified data, we can still perform downstream analysis using the generative part of the model.
For example here, we will do it on a cluster of DMSO_TF controls vs the drug Harringtonine that is used for protein synthesis inhibitor per the cell line CVCL_0459 which is typicaly associated with Lung large cell carcinoma, a sub type of NSCLC. 
We also choose to use the sub group of G2M cell cycle phase.

```python
tahoe.adata.obs["drug"].value_counts().head()
```

Output:

```text
drug
DMSO_TF                    2205786
Adagrasib                  1433284
Afatinib                    696323
Almonertinib (mesylate)     592031
Cytarabine                  551715
Name: count, dtype: int64
```

```python
tahoe.adata.obs["Cell_ID_Cellosaur"].value_counts().head()
```

Output:

```text
Cell_ID_Cellosaur
CVCL_0546    6040371
CVCL_0459    5736238
CVCL_0480    4089586
CVCL_1285    3307302
CVCL_0399    3013246
Name: count, dtype: int64
```

scVI provides several options to identify the two populations of interest.

```python
cell_line = "CVCL_0459"
cell_cycle = "G2M"

drug1 = "Harringtonine"
cell_idx1 = np.logical_and(
    tahoe.adata.obs["Cell_ID_Cellosaur"] == cell_line,
    tahoe.adata.obs["drug"] == drug1,
    tahoe.adata.obs["phase"] == cell_cycle,
)
print(sum(cell_idx1), "cells from drug", drug1)

drug2 = "DMSO_TF"
cell_idx2 = np.logical_and(
    tahoe.adata.obs["Cell_ID_Cellosaur"] == cell_line,
    tahoe.adata.obs["drug"] == drug2,
    tahoe.adata.obs["phase"] == cell_cycle,
)
print(sum(cell_idx2), "cells of drug", drug2)
```

Output:

```text
17297 cells from drug Harringtonine
126345 cells of drug DMSO_TF
```

A simple DE analysis can then be performed using the following command

```python
de_change = tahoe.differential_expression(
    idx1=cell_idx1,
    idx2=cell_idx2,
    all_stats=True,
    batch_correction=True,
    mode="change",
    delta=0.05,
    pseudocounts=1e-12,
)
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/scvi/model/base/_rnamixin.py:420: UserWarning: Count statistics make no sense for minified model. Consider disabling all_stats.
  result = _de_core(

DE...:   0%|          | 0/1 [00:00<?, ?it/s]
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/scvi/model/_utils.py:205: RuntimeWarning: divide by zero encountered in divide
  scaling_factor = 1 / np.asarray(data.sum(axis=1)).ravel().reshape(-1, 1)
```

Volcano plot with p-values

```python
de_change["log10_pscore"] = np.log10(de_change["proba_not_de"] + 1e-6)
de_change = de_change.join(tahoe.adata.var, how="inner")
de_change = de_change.loc[np.max(de_change[["scale1", "scale2"]], axis=1) > 1e-4]
de_change.head()
```

Output:

```text
           proba_de  proba_not_de  bayes_factor    scale1    scale2  \
gene_name
FAM172A      0.9922        0.0078     -4.845800  0.000152  0.000431
CXCL3        0.9922        0.0078      4.845800  0.001353  0.000023
KLF10        0.9920        0.0080      4.820280  0.001278  0.000072
PIM3         0.9914        0.0086      4.747355  0.000254  0.000021
NFKBIB       0.9906        0.0094      4.657600  0.000140  0.000017

           pseudocounts  delta  lfc_mean  lfc_median   lfc_std  ...  \
gene_name                                                       ...
FAM172A    1.000000e-12   0.05 -1.552615   -1.596409  0.511571  ...
CXCL3      1.000000e-12   0.05  5.886231    6.114166  1.914412  ...
KLF10      1.000000e-12   0.05  3.911682    4.109592  1.268676  ...
PIM3       1.000000e-12   0.05  3.689933    3.854218  1.218505  ...
NFKBIB     1.000000e-12   0.05  3.133634    3.264093  1.026415  ...

           raw_mean2  non_zeros_proportion1  non_zeros_proportion2  \
gene_name
FAM172A          0.0                    0.0                    0.0
CXCL3            0.0                    0.0                    0.0
KLF10            0.0                    0.0                    0.0
PIM3             0.0                    0.0                    0.0
NFKBIB           0.0                    0.0                    0.0

           raw_normalized_mean1  raw_normalized_mean2  is_de_fdr_0.05  \
gene_name
FAM172A                     0.0                   0.0            True
CXCL3                       0.0                   0.0            True
KLF10                       0.0                   0.0            True
PIM3                        0.0                   0.0            True
[output shortened]
```

We will use external gene annotations data base to extend our data

```python
gene_annotations = sc.queries.biomart_annotations(
    org="hsapiens",
    attrs=["ensembl_gene_id", "gene_biotype"],
)
```

```python
gene_annotations.index = gene_annotations["ensembl_gene_id"]
gene_annotation_dict = gene_annotations["gene_biotype"].to_dict()
```

```python
# gene_annotations.head()
```

```python
de_change["Biotype"] = [gene_annotation_dict.pop(i, "Unannotated") for i in de_change["gene_id"]]
de_change["Biotype"].value_counts()
```

Output:

```text
Biotype
protein_coding                        2763
lncRNA                                  89
transcribed_unprocessed_pseudogene       4
Unannotated                              3
Mt_rRNA                                  2
misc_RNA                                 1
transcribed_unitary_pseudogene           1
Name: count, dtype: int64
```

display volcano plot Harringtonine vs controls volcano plot for a specific cell line and cycle

```python
import plotnine as p9

(
    p9.ggplot(de_change, p9.aes("lfc_mean", "-log10_pscore", color="Biotype"))
    + p9.geom_point(
        de_change.query("Biotype == 'protein_coding'"), alpha=0.5
    )  # Plot other genes with transparence
    + p9.xlim(-5, 5)  # Set x limits
    + p9.ylim(0, 2.5)  # Set y limits
    + p9.geom_point(de_change.query("Biotype != 'protein_coding'"))
    + p9.labs(x="LFC mean", y="Significance score (higher is more significant)")
)
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/plotnine/layer.py:364: PlotnineWarning: geom_point : Removed 6 rows containing missing values.
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/plotnine/layer.py:364: PlotnineWarning: geom_point : Removed 1 rows containing missing values.

[figure]
```

Display generated counts from scVI model, for top 4 genes

```python
upregulated_genes = de_change.loc[de_change["lfc_median"] > 0, ["gene_id"]].head(4)
```

```python
upregulated_genes
```

Output:

```text
                   gene_id
gene_name
CXCL3      ENSG00000163734
KLF10      ENSG00000155090
PIM3       ENSG00000198355
NFKBIB     ENSG00000104825
```

```python
upregulated_genes.index
```

Output:

```text
Index(['CXCL3', 'KLF10', 'PIM3', 'NFKBIB'], dtype='object', name='gene_name')
```

```python
# get the generated expression from the minified model (will take very long time)
# tahoe.adata[:, upregulated_genes.index] = tahoe.get_normalized_expression(
#    gene_list=list(upregulated_genes.index), n_samples=10
# )
```

## Future Work

Perform DE between each cell line and/or drug vs all other cell lines and/or drigs and make a dotplot of the result. In order to do this we will have to use a subset of data (both cells and genes) to save time.

Run advance models on this data such as SCANVI, MrVI using the AnnCollector dataloader.
