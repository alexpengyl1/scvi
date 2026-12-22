<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/atac/scbasset_batch.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/atac/scbasset_batch.ipynb -->
<!-- last run with scvi-tools: 1.4.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# scBasset: Batch correction of scATACseq data

```{warning}
SCBASSET's development is still in progress. The current version may not fully reproduce the original implementation's results.
```

In addition to performing [representation learning on scATAC-seq data](https://docs.scvi-tools.org/en/latest/tutorials/notebooks/atac/scbasset.html), scBasset can also be used to integrate data across several samples. This tutorial walks through the following:

1. Loading the dataset
1. Preprocessing the dataset with `scanpy`
1. Setting up and training the model
1. Visualizing the batch-corrected latent space with `scanpy`
1. Quantifying integration performance with `scib-metrics`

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

import matplotlib.pyplot as plt
import scanpy as sc
import scvi
import seaborn as sns
import torch
from scib_metrics.benchmark import Benchmarker

sc.settings.n_jobs = -1

scvi.settings.seed = 0
sc.set_figure_params(figsize=(4, 4), frameon=False)
%config InlineBackend.print_figure_kwargs={'facecolor' : "w"}
%config InlineBackend.figure_format='retina'
```

Output:

```text
Seed set to 0
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.4.2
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

## Loading the dataset

We will use the dataset from [Buenrostro et al., 2018](https://pubmed.ncbi.nlm.nih.gov/29706549/) throughout this tutorial, which contains single-cell chromatin accessibility profiles across 10 populations of human hematopoietic cell types.

```python
adata = sc.read(
    "data/buen_ad_sc.h5ad",
    backup_url="https://storage.googleapis.com/scbasset_tutorial_data/buen_ad_sc.h5ad",
)
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 2034 × 103151
    obs: 'cell_barcode', 'label', 'batch'
    var: 'chr', 'start', 'end', 'n_cells'
    uns: 'label_colors'
```

We see that batch information is stored in `adata.obs["batch"]`. In this case, batches correspond to different donors.

```python
BATCH_KEY = "batch"
adata.obs[BATCH_KEY].value_counts()
```

Output:

```text
batch
BM0828    533
BM1077    507
BM1137    402
BM1214    298
BM0106    203
other      91
Name: count, dtype: int64
```

We also have author-provided cell type labels available.

```python
LABEL_KEY = "label"
adata.obs[LABEL_KEY].value_counts()
```

Output:

```text
label
CMP     502
GMP     402
HSC     347
LMPP    160
MPP     142
pDC     141
MEP     138
CLP      78
mono     64
UNK      60
Name: count, dtype: int64
```

## Preprocessing the dataset

We now use `scanpy` to preprocess the data before giving it to the model. In our case, we filter out peaks that are rarely detected (detected in less than 5% of cells) in order to make the model train faster.

```python
print("before filtering:", adata.shape)
min_cells = int(adata.n_obs * 0.05)  # threshold: 5% of cells
sc.pp.filter_genes(adata, min_cells=min_cells)  # in-place filtering of regions
print("after filtering:", adata.shape)
```

Output:

```text
before filtering: (2034, 103151)
after filtering: (2034, 33247)
```

Taking a look at `adata.var`, we see that this dataset has already been processed to include the `start` and `end` positions of each peak, as well as the chromosomes on which they are located.

```python
adata.var.sample(10)
```

Output:

```text
          chr      start        end  n_cells
218963   chr8  121761544  121762104      107
227586   chr9  117167843  117168397      125
223385   chr9   34986390   34987016      470
90362   chr17   15602531   15603282      542
48102   chr12   14537791   14538412      111
83864   chr16   29634123   29634443      110
206831   chr7  112030880  112032276      390
176756   chr5   72143780   72145204      363
100447  chr18   29599335   29600153      265
23121   chr10   11217571   11218248      102
```

We will use this information to add DNA sequences into `adata.varm`. This can be performed in-place with `scvi.data.add_dna_sequence`.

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

Output:

```text
20:57:35 | INFO | Downloading assembly summaries from GENCODE
20:58:06 | INFO | Downloading assembly summaries from UCSC
20:58:10 | INFO | Downloading assembly summaries from Ensembl
20:58:30 | INFO | Downloading genome from UCSC. Target URL: https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/chromFa.tar.gz...

Download:   0%|          | 0.00/905M [00:00<?, ?B/s]
20:59:50 | INFO | Genome download successful, starting post processing...
21:00:06 | INFO | name: hg19
21:00:06 | INFO | local name: hg19
21:00:06 | INFO | fasta: /__w/scvi-tutorials/scvi-tutorials/atac/data/hg19/hg19.fa

Filtering Fasta: 0.00 lines [00:00, ? lines/s]
Working...: 100%|██████████| 24/24 [00:01<00:00, 13.53it/s]

/env/lib/python3.11/site-packages/scvi/data/_preprocessing.py:455: FutureWarning: DataFrame.applymap has been deprecated. Use DataFrame.map instead.
  adata.varm[code_varm_key] = sequence_df.applymap(_dna_to_code)

AnnData object with n_obs × n_vars = 2034 × 33247
    obs: 'cell_barcode', 'label', 'batch'
    var: 'chr', 'start', 'end', 'n_cells'
    uns: 'label_colors'
    varm: 'dna_sequence', 'dna_code'
```

The function adds two new fields into `adata.varm`: `dna_sequence`, containing bases for each position, and `dna_code`, containing bases encoded as integers.

```python
adata.varm["dna_sequence"]
```

Output:

```text
       0    1    2    3    4    5    6    7    8    9     ... 1334 1335 1336  \
0         N    N    N    N    N    N    N    N    N    N  ...    A    G    C
3         A    A    G    G    A    C    A    C    T    C  ...    C    A    G
5         T    T    C    C    C    A    A    T    T    C  ...    C    T    T
8         A    A    G    A    G    G    T    T    T    A  ...    C    C    A
9         T    T    T    C    G    T    C    A    T    G  ...    A    C    T
...     ...  ...  ...  ...  ...  ...  ...  ...  ...  ...  ...  ...  ...  ...
237371    C    T    G    C    A    G    G    C    T    G  ...    G    A    C
237383    C    T    G    A    T    A    A    G    C    T  ...    G    C    T
237399    T    A    A    G    C    C    A    T    G    A  ...    T    T    T
237425    T    T    T    T    T    T    G    C    T    A  ...    T    T    G
237449    G    G    T    T    G    G    G    G    T    T  ...    N    N    N

       1337 1338 1339 1340 1341 1342 1343
0         C    G    G    G    C    A    C
3         A    A    C    A    T    A    C
5         G    G    T    T    G    T    G
8         C    C    C    A    G    G    A
9         G    A    A    A    C    C    C
...     ...  ...  ...  ...  ...  ...  ...
237371    C    A    G    C    C    T    G
237383    C    T    T    T    C    T    C
237399    C    C    T    T    G    T    T
237425    A    A    G    T    T    T    G
237449    N    N    N    N    N    N    N

[33247 rows x 1344 columns]
```

## Setting up and training the model

Now, we are readyto register our data with `scvi`. We set up our data with the model using `setup_anndata`, which will ensure everything the model needs is in place for training.

In this stage, we can condition the model on covariates, which encourages the model to remove the impact of those covariates from the learned latent space. Since we are integrating our data across donors, we set the `batch_key` argument to the key in `adata.obs` that contains donor information (in our case, just `"batch"`).

Additionally, since scBasset considers training mini-batches across regions rather than observations, we transpose the data prior to giving it to the model. The model also expects binary accessibility data, so we add a new layer with binary information.

```python
# alternatively load the local preprocessed data
# import os
# temp_dir_obj = tempfile.TemporaryDirectory()

# adata_path = os.path.join(temp_dir_obj.name, "adata_scbasset_batch.h5ad")
# adata = sc.read(adata_path, backup_url="https://exampledata.scverse.org/scvi-tools/adata_scbasset_batch.h5ad")
# adata
```

Output:

```text
  0%|          | 0.00/64.3M [00:00<?, ?B/s]
AnnData object with n_obs × n_vars = 2034 × 33247
    obs: 'cell_barcode', 'label', 'batch'
    var: 'chr', 'start', 'end', 'n_cells'
    uns: 'label_colors'
    varm: 'dna_code', 'dna_sequence'
```

```python
bdata = adata.transpose()
bdata.layers["binary"] = (bdata.X.copy() > 0).astype(float)
scvi.external.SCBASSET.setup_anndata(
    bdata, layer="binary", dna_code_key="dna_code", batch_key=BATCH_KEY
)
```

Output:

```text
INFO     Using column names from columns of adata.obsm['dna_code']
```

We now create the model. We use a non-default argument (`l2_reg_cell_embedding`), which is designed to aid integration of scATAC-seq data.

```python
model = scvi.external.SCBASSET(bdata, l2_reg_cell_embedding=1e-8)
model.view_anndata_setup()
```

Output:

```text
Anndata setup with scvi-tools version 1.4.2.

Setup via `SCBASSET.setup_anndata` with arguments:

{'dna_code_key': 'dna_code', 'layer': 'binary', 'batch_key': 'batch'}

     Summary Statistics
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━┓
┃ Summary Stat Key ┃ Value ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━┩
│     n_batch      │   6   │
│     n_cells      │ 33247 │
│    n_dna_code    │ 1344  │
│      n_vars      │ 2034  │
└──────────────────┴───────┘

               Data Registry
┏━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Registry Key ┃   scvi-tools Location    ┃
┡━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│      X       │  adata.layers['binary']  │
│    batch     │ adata.var['_scvi_batch'] │
│   dna_code   │  adata.obsm['dna_code']  │
└──────────────┴──────────────────────────┘

                  batch State Registry
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┓
┃  Source Location   ┃ Categories ┃ scvi-tools Encoding ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━┩
│ adata.var['batch'] │   BM0106   │          0          │
[output shortened]
```

```python
model.train(
    max_epochs=150,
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

Training:   0%|          | 0/150 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=150` reached.
```

```python
fig, ax = plt.subplots()
model.history_["auroc_train"].plot(ax=ax)
model.history_["auroc_validation"].plot(ax=ax)
```

Output:

```text
<Axes: xlabel='epoch'>
[figure]
```

## Visualizing the batch-corrected latent space

After training, we retrieve the integrated latent space and save it into `adata.obsm`.

```python
LATENT_KEY = "X_scbasset"
adata.obsm[LATENT_KEY] = model.get_latent_representation()
adata.obsm[LATENT_KEY].shape
```

Output:

```text
(2034, 32)
```

Now, we use `scanpy` to visualize the latent space by first computing the k-nearest-neighbor graph and then computing its TSNE representation with parameters to reproduce the original scBasset tutorial for this dataset.

```python
sc.pp.neighbors(adata, use_rep=LATENT_KEY)
sc.tl.umap(adata, min_dist=1.0)
```

```python
sc.pl.umap(adata, color=LABEL_KEY)
```

Output:

```text
[figure]
```

```python
sc.pl.umap(adata, color=BATCH_KEY)
```

Output:

```text
[figure]
```

## Quantifying integration performance

Here we use the [scib-metrics](https://scib-metrics.readthedocs.io/en/stable/) package, which contains scalable implementations of the metrics used in the scIB benchmarking suite. We can use these metrics to assess the quality of the integration.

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

Output:

```text
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/scib_metrics/benchmark/_core.py:193: FutureWarning: Argument `use_highly_variable` is deprecated, consider using the mask argument. Use_highly_variable=True can be called through mask_var="highly_variable". Use_highly_variable=False can be called through mask_var=None
  sc.tl.pca(self._adata, svd_solver=self._solver, use_highly_variable=False)
Computing neighbors: 100%|██████████████████████████████████████████████████████████████████████████████████████████| 1/1 [00:08<00:00,  8.80s/it]
Embeddings:   0%|                                                                                                           | 0/1 [00:00<?, ?it/s]
Metrics:   0%|                                                                                                             | 0/10 [00:00<?, ?it/s]
Metrics:   0%|                                                                          | 0/10 [00:00<?, ?it/s, Bio conservation: isolated_labels]
Metrics:  10%|██████▌                                                           | 1/10 [00:01<00:17,  1.99s/it, Bio conservation: isolated_labels]
Metrics:  10%|█████▏                                              | 1/10 [00:02<00:17,  1.99s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
Metrics:  20%|██████████▍                                         | 2/10 [00:04<00:19,  2.49s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
Metrics:  20%|█████████████                                                    | 2/10 [00:05<00:19,  2.49s/it, Bio conservation: silhouette_label]
Metrics:  30%|███████████████████▌                                             | 3/10 [00:05<00:11,  1.65s/it, Bio conservation: silhouette_label]
Metrics:  30%|█████████████████████▌                                                  | 3/10 [00:05<00:11,  1.65s/it, Bio conservation: clisi_knn]
Metrics:  40%|████████████████████████████▊                                           | 4/10 [00:08<00:13,  2.23s/it, Bio conservation: clisi_knn]
Metrics:  40%|██████████████████████████████▊                                              | 4/10 [00:09<00:13,  2.23s/it, Batch correction: bras]
Metrics:  50%|██████████████████████████████████████▌                                      | 5/10 [00:16<00:21,  4.23s/it, Batch correction: bras]
Metrics:  50%|████████████████████████████████████                                    | 5/10 [00:16<00:21,  4.23s/it, Batch correction: ilisi_knn]
Metrics:  60%|████████████████████████
[output shortened]
```

```python
df = bm.get_results(min_max_scale=False)
```

```python
bm.plot_results_table(min_max_scale=False)
```

Output:

```text
[figure]
<plottable.table.Table at 0x7403ad72bcb0>
```
