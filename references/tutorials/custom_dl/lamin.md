<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/custom_dl/lamin.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/custom_dl/lamin.ipynb -->
<!-- last run with scvi-tools: not shown on the page; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Train a scVI model using Lamin

This notebook demonstrates a scalable approach to training an [scVI](https://docs.scvi-tools.org/en/latest/user_guide/models/scvi.html) model on Census data using [Lamin](https://lamin.ai/) dataloader.
LaminDB is a database system based on its MappedCollection designed to support efficient storage, management, and querying of scientific data, particularly in machine learning, bioinformatics, and data science applications. It allows for the easy organization, sharing, and querying of complex datasets, such as those involved in research, experiments, or models.
See [here](https://docs.scvi-tools.org/en/stable/user_guide/use_case/custom_dataloaders.html) for more information

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import time

import scanpy as sc
import scvi
from scvi.dataloaders import MappedCollectionDataModule

sc.settings.n_jobs = -1
```

Output:

```text
→ connected lamindb: anonymous/lamindb_collection_scanvi
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Well start by init the lamindb backend and read the known PBMC data

```python
import lamindb as ln

# create (or reconnect to) a local lamindb instance that stores this tutorial's artifacts
ln.setup.init(storage="./lamindb_collection")
```

```python
pbmc_dataset = scvi.data.pbmc_dataset(
    save_path=".",
    remove_extracted_data=True,
)
```

Output:

```text
INFO     File ./gene_info_pbmc.csv already downloaded
INFO     File ./pbmc_metadata.pickle already downloaded
INFO     File ./pbmc8k/filtered_gene_bc_matrices.tar.gz already downloaded
INFO     Extracting tar file
INFO     Removing extracted data at ./pbmc8k/filtered_gene_bc_matrices
INFO     File ./pbmc4k/filtered_gene_bc_matrices.tar.gz already downloaded
INFO     Extracting tar file
INFO     Removing extracted data at ./pbmc4k/filtered_gene_bc_matrices

/home/access/.conda/envs/scvi/lib/python3.12/site-packages/scvi/data/_built_in_data/_pbmc.py:75: FutureWarning: Use anndata.concat instead of AnnData.concatenate, AnnData.concatenate is deprecated and will be removed in the future. See the tutorial for concat at: https://anndata.readthedocs.io/en/latest/concatenation.html
  adata = pbmc8k.concatenate(pbmc4k)
```

```python
pbmc_seurat_v4_cite_seq = scvi.data.pbmc_seurat_v4_cite_seq(save_path=".")
# anndata >= 0.13 refuses "/" in h5ad keys, and some protein names contain it (e.g. "CD66a/c/e")
protein_counts = pbmc_seurat_v4_cite_seq.obsm["protein_counts"]
protein_counts.columns = protein_counts.columns.str.replace("/", "_")
pbmc_seurat_v4_cite_seq.obsm["protein_counts"] = protein_counts
```

Output:

```text
INFO     File ./pbmc_seurat_v4.h5ad already downloaded
```

## Preprocessing of the data

In this case we read 2 PBMC data so that we will later show the integration power.
We will select the intersection of those 2 datasets gene names, and consolidate cell types names so that they will be alligned

```python
pbmc_seurat_v4_cite_seq.obs["batch"] = pbmc_seurat_v4_cite_seq.obs.Phase
```

```python
pbmc_seurat_v4_cite_seq.obs["batch"] = pbmc_seurat_v4_cite_seq.obs["batch"].astype("str")
pbmc_dataset.obs["batch"] = pbmc_dataset.obs["batch"].astype("str")
```

```python
import numpy as np

gene_intersection = np.intersect1d(
    pbmc_dataset.var.gene_symbols.values, pbmc_seurat_v4_cite_seq.var.index.values
)
pbmc_dataset_filtered = pbmc_dataset[:, pbmc_dataset.var["gene_symbols"].isin(gene_intersection)]
pbmc_seurat_v4_cite_seq_filtered = pbmc_seurat_v4_cite_seq[
    :, pbmc_seurat_v4_cite_seq.var_names.isin(gene_intersection)
]
```

```python
pbmc_dataset_filtered.var_names = pbmc_dataset_filtered.var["gene_symbols"].values
```

```python
pbmc_dataset_filtered.obs["cell_type"] = pbmc_dataset_filtered.obs["str_labels"].astype("str")
pbmc_dataset_filtered.obs.loc[
    pbmc_dataset_filtered.obs["cell_type"] == "FCGR3A+ Monocytes", "cell_type"
] = "Monocytes"
pbmc_dataset_filtered.obs.loc[
    pbmc_dataset_filtered.obs["cell_type"] == "CD14+ Monocytes", "cell_type"
] = "Monocytes"
pbmc_dataset_filtered.obs.loc[
    pbmc_dataset_filtered.obs["cell_type"] == "Megakaryocytes", "cell_type"
] = "Other"
```

```python
pbmc_dataset_filtered
```

Output:

```text
AnnData object with n_obs × n_vars = 11990 × 3315
    obs: 'n_counts', 'batch', 'labels', 'str_labels', 'cell_type'
    var: 'gene_symbols', 'n_counts-0', 'n_counts-1', 'n_counts'
    uns: 'cell_types'
    obsm: 'design', 'raw_qc', 'normalized_qc', 'qc_pc'
```

The list of different cell types for the first dataaset can be seen

```python
pbmc_dataset_filtered.obs["cell_type"].value_counts()
```

Output:

```text
cell_type
CD4 T cells        4996
Monocytes          2578
B cells            1621
CD8 T cells        1448
Other               551
NK cells            457
Dendritic Cells     339
Name: count, dtype: int64
```

We will repeat for the other dataset

```python
pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] = pbmc_seurat_v4_cite_seq_filtered.obs[
    "celltype.l1"
].astype("str")
pbmc_seurat_v4_cite_seq_filtered.obs.loc[
    pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] == "other", "cell_type"
] = "Other"
pbmc_seurat_v4_cite_seq_filtered.obs.loc[
    pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] == "B", "cell_type"
] = "B cells"
pbmc_seurat_v4_cite_seq_filtered.obs.loc[
    pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] == "DC", "cell_type"
] = "Dendritic Cells"
pbmc_seurat_v4_cite_seq_filtered.obs.loc[
    pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] == "NK", "cell_type"
] = "NK cells"
pbmc_seurat_v4_cite_seq_filtered.obs.loc[
    pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] == "CD4 T", "cell_type"
] = "CD4 T cells"
pbmc_seurat_v4_cite_seq_filtered.obs.loc[
    pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] == "CD8 T", "cell_type"
] = "CD8 T cells"
pbmc_seurat_v4_cite_seq_filtered.obs.loc[
    pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"] == "Mono", "cell_type"
] = "Monocytes"
```

Output:

```text
/tmp/ipykernel_390973/3888762861.py:1: ImplicitModificationWarning: Trying to modify attribute `.obs` of view, initializing view as actual.
  pbmc_seurat_v4_cite_seq_filtered.obs['cell_type'] = pbmc_seurat_v4_cite_seq_filtered.obs['celltype.l1'].astype("str")
```

```python
pbmc_seurat_v4_cite_seq_filtered
```

Output:

```text
AnnData object with n_obs × n_vars = 152094 × 3315
    obs: 'nCount_ADT', 'nFeature_ADT', 'nCount_RNA', 'nFeature_RNA', 'orig.ident', 'lane', 'donor', 'time', 'celltype.l1', 'celltype.l2', 'celltype.l3', 'Phase', 'nCount_SCT', 'nFeature_SCT', 'X_index', 'total_counts', 'total_counts_mt', 'pct_counts_mt', 'Protein log library size', 'Number proteins detected', 'RNA log library size', 'batch', 'cell_type'
    var: 'mt'
    obsm: 'protein_counts'
```

```python
pbmc_seurat_v4_cite_seq_filtered.obs["cell_type"].value_counts()
```

Output:

```text
cell_type
Monocytes          47217
CD4 T cells        40245
CD8 T cells        24399
NK cells           15384
B cells            13192
other T             5828
Dendritic Cells     3488
Other               2341
Name: count, dtype: int64
```

In the next part we are creating artifacts from those adata's and unite them to a collection.
Artifacts and collections are the ways lamindb interactes with the data.
From this point forward we will not use adatas again.

```python
ln.track()
```

Output:

```text
→ created Transform('hUtoQ4gffICo0000'), started new Run('miLp7BSR...') at 2025-05-08 09:03:42 UTC
```

```python
artifact1 = ln.Artifact.from_anndata(pbmc_dataset_filtered, key="part_one1.h5ad").save()
artifact2 = ln.Artifact.from_anndata(pbmc_seurat_v4_cite_seq_filtered, key="part_two1.h5ad").save()

collection = ln.Collection([artifact1, artifact2], key="gather")
collection.save()
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/numba/core/decorators.py:246: RuntimeWarning: nopython is set for njit and is ignored
  warnings.warn('nopython is set for njit and is ignored', RuntimeWarning)

Collection(uid='WYhawczHOi6K1dYG0004', is_latest=True, key='gather', hash='wPM0DpO-bWnuNH5Kqd1zEA', space_id=1, created_by_id=1, run_id=1, created_at=2025-05-08 09:03:45 UTC)
```

```python
# We load the collection to see it consists of many h5ad files
artifacts = collection.artifacts.all()
artifacts.df()
```

Output:

```text
                     uid             key description suffix     kind    otype  \
id
9   cq4K7ESTSPnef6Ol0000  part_one1.h5ad        None  .h5ad  dataset  AnnData
10  0DZgfpOHWcVI3tgI0000  part_two1.h5ad        None  .h5ad  dataset  AnnData

         size                    hash n_files  n_observations _hash_type  \
id
9    49787918  Qa1fqQcaprCKNBrFOF1l1g    None           11990        md5
10  998889103  DozCh58Pwbgf9-wzsb976e    None          152094    sha1-fl

    _key_is_virtual  _overwrite_versions  space_id  storage_id schema_id  \
id
9              True                False         1           1      None
10             True                False         1           1      None

   version  is_latest  run_id                       created_at  created_by_id  \
id
9     None       True       1 2025-05-08 09:03:44.063000+00:00              1
10    None       True       1 2025-05-08 09:03:44.913000+00:00              1

    _aux  _branch_code
id
9   None             1
10  None             1
```

we can now define the batch and data loader which replaces the default AnnDataloder of SCVI.

```python
batch_keys = "batch"
datamodule = MappedCollectionDataModule(
    collection,
    batch_key=batch_keys,
    batch_size=1024,
    shuffle=True,
    join="inner",
)
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/torch/cuda/__init__.py:716: UserWarning: Can't initialize NVML
  warnings.warn("Can't initialize NVML")
```

```python
print(datamodule.n_obs, datamodule.n_vars, datamodule.n_batch)
```

Output:

```text
164084 3315 5
```

From here we continue like always, define the model (with the registry and not AnnDataManager ) and train it

```python
# Init the model
model = scvi.model.SCVI(registry=datamodule.registry)
```

```python
# Training the model
import gc

gc.collect()
start = time.time()
model.train(
    max_epochs=100,
    batch_size=1024,
    plan_kwargs={"lr": 0.003, "compile": False},
    early_stopping=False,
    datamodule=datamodule.inference_dataloader(),
)
end = time.time()
print(f"Elapsed time: {end - start:.2f} seconds")
```

Output:

```text
GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
HPU available: False, using: 0 HPUs
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/lightning/pytorch/trainer/configuration_validator.py:70: You defined a `validation_step` but have no `val_dataloader`. Skipping val loop.
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/torch/cuda/__init__.py:716: UserWarning: Can't initialize NVML
  warnings.warn("Can't initialize NVML")
You are using a CUDA device ('NVIDIA RTX 6000 Ada Generation') that has Tensor Cores. To properly utilize them, you should set `torch.set_float32_matmul_precision('medium' | 'high')` which will trade-off precision for performance. For more details, read https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

Training:   0%|          | 0/100 [00:00<?, ?it/s]
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/lightning/pytorch/utilities/data.py:79: Trying to infer the `batch_size` from an ambiguous collection. The batch size we found is 4096. To avoid any miscalculations, use `self.log(..., batch_size=batch_size)`.
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/lightning/pytorch/utilities/data.py:79: Trying to infer the `batch_size` from an ambiguous collection. The batch size we found is 244. To avoid any miscalculations, use `self.log(..., batch_size=batch_size)`.
`Trainer.fit` stopped: `max_epochs=100` reached.

Elapsed time: 485.27 seconds
```

```python
model.history["elbo_train"].tail()
```

Output:

```text
        elbo_train
epoch
95     1853.080566
96      1852.66333
97     1852.367554
98     1852.291748
99     1852.092651
```

```python
# Save the model
model.save("lamin_model", save_anndata=False, overwrite=True, datamodule=datamodule)
```

```python
model.history.keys()
```

Output:

```text
dict_keys(['kl_weight', 'train_loss_step', 'train_loss_epoch', 'elbo_train', 'reconstruction_loss_train', 'kl_local_train', 'kl_global_train'])
```

```python
# The way to extract the internal model analysis is by the inference_dataloader
# Datamodule will always require to pass it into all downstream functions.
inference_dataloader = datamodule.inference_dataloader()
latent = model.get_latent_representation(dataloader=inference_dataloader)
```

```python
# We extract the adata of the model, to be able to use it for plot umaps
# To save time we could also select a sub set of it
adata = collection.load(join="inner")
```

```python
adata.obsm["scvi"] = latent
```

```python
adata.obs
```

Output:

```text
                      batch    cell_type          artifact_uid
AAACCTGAGCTAGTGG-1        0  CD4 T cells  cq4K7ESTSPnef6Ol0000
AAACCTGCACATTAGC-1        0  CD4 T cells  cq4K7ESTSPnef6Ol0000
AAACCTGCACTGTTAG-1        0    Monocytes  cq4K7ESTSPnef6Ol0000
AAACCTGCATAGTAAG-1        0    Monocytes  cq4K7ESTSPnef6Ol0000
AAACCTGCATGAACCT-1        0  CD8 T cells  cq4K7ESTSPnef6Ol0000
...                     ...          ...                   ...
E2L8_TTTGTTGGTCGTGATT     S  CD8 T cells  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGGTGTGCCTG    G1    Monocytes  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGGTTAGTTCG     S      B cells  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGGTTGGCTAT    G1    Monocytes  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGTCTCATGGA    G1    Monocytes  0DZgfpOHWcVI3tgI0000

[164084 rows x 3 columns]
```

```python
# We can now generate the neighbors and the UMAP.
sc.pp.neighbors(adata, use_rep="scvi", key_added="scvi")
sc.tl.umap(adata, neighbors_key="scvi")
```

```python
sc.pl.umap(adata, color=batch_keys, title="batch_SCVI")
```

Output:

```text
[figure]
```

```python
sc.pl.umap(adata, color="cell_type", title="cell_type_SCVI")
```

Output:

```text
[figure]
```

## scanvi

We will repeat the process just did for SCVI to run a SCANVI model

```python
labels_keys = "cell_type"
datamodule_scanvi = MappedCollectionDataModule(
    collection,
    batch_key=batch_keys,
    label_key=labels_keys,
    batch_size=1024,
    shuffle=True,
    model_name="SCANVI",
    join="inner",
)
```

Output:

```text
164084 3315 5 9
```

```python
print(
    datamodule_scanvi.n_obs,
    datamodule_scanvi.n_vars,
    datamodule_scanvi.n_batch,
    datamodule_scanvi.n_labels,
)
```

```python
# We can now create the scanVI model object and train it:
datamodule_scanvi.setup(stage="train")
model_scanvi = scvi.model.SCANVI(
    adata=None,
    registry=datamodule_scanvi.registry,
    datamodule=datamodule_scanvi,
)
```

```python
# Training the model
import gc

gc.collect()
start3 = time.time()
model_scanvi.train(
    max_epochs=20,
    batch_size=1024,
    plan_kwargs={"lr": 0.01, "compile": False},
    early_stopping=False,
    n_samples_per_label=100,
    datamodule=datamodule_scanvi,
)
end3 = time.time()
print(f"Elapsed time: {end3 - start3:.2f} seconds")
```

Output:

```text
INFO     Training for 20 epochs.

GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
HPU available: False, using: 0 HPUs
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

Training:   0%|          | 0/20 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=20` reached.

Elapsed time: 135.02 seconds
```

```python
# Save the model
model_scanvi.save(
    "lamin_scanvi_model", save_anndata=False, overwrite=True, datamodule=datamodule_scanvi
)
```

```python
model_scanvi.history.keys()
```

Output:

```text
dict_keys(['train_loss_step', 'train_loss_epoch', 'elbo_train', 'reconstruction_loss_train', 'kl_local_train', 'kl_global_train', 'train_classification_loss', 'train_accuracy', 'train_f1_score', 'train_calibration_error'])
```

```python
model_scanvi.history["train_accuracy"].tail()
```

Output:

```text
      train_accuracy
epoch
15          0.993022
16          0.993101
17          0.993912
18          0.993973
19          0.994369
```

```python
# The way to extract the internal model analysis is by the inference_dataloader
# Datamodule will always require to pass it into all downstream functions.
inference_scanvi_dataloader = datamodule_scanvi.inference_dataloader()
latent_scanvi = model_scanvi.get_latent_representation(dataloader=inference_scanvi_dataloader)
```

```python
adata.obsm["scanvi"] = latent_scanvi
```

```python
# We can now generate the neighbors and the UMAP.
sc.pp.neighbors(adata, use_rep="scanvi", key_added="scanvi")
sc.tl.umap(adata, neighbors_key="scanvi")
```

```python
sc.pl.umap(adata, color=batch_keys, title="batch_SCANVI")
```

Output:

```text
[figure]
```

```python
sc.pl.umap(adata, color="cell_type", title="cell_type_SCANVI")
```

Output:

```text
[figure]
```

Beucase its a scanvi model we can also produce the cell type predictions now

```python
adata.obs["predictions_scanvi"] = model_scanvi.predict(
    dataloader=inference_scanvi_dataloader, batch_size=1024
)
```

```python
df = adata.obs.groupby(["cell_type", "predictions_scanvi"]).size().unstack(fill_value=0)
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
/tmp/ipykernel_390973/1595341984.py:1: FutureWarning: The default of observed=False is deprecated and will be changed to True in a future version of pandas. Pass observed=False to retain current behavior or observed=True to adopt the future default and silence this warning.
  df = adata.obs.groupby(["cell_type", "predictions_scanvi"]).size().unstack(fill_value=0)

Text(0, 0.5, 'Observed')
[figure]
```

## Run regulary using adata and compare

We will use the adata we already extracted and train an SCVI and SCANVI models under the 
same conditions as was done for Lamin, in order to compare the results

```python
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # freeze the state in `.raw`
```

```python
adata.obs
```

Output:

```text
                      batch    cell_type          artifact_uid  \
AAACCTGAGCTAGTGG-1        0  CD4 T cells  cq4K7ESTSPnef6Ol0000
AAACCTGCACATTAGC-1        0  CD4 T cells  cq4K7ESTSPnef6Ol0000
AAACCTGCACTGTTAG-1        0    Monocytes  cq4K7ESTSPnef6Ol0000
AAACCTGCATAGTAAG-1        0    Monocytes  cq4K7ESTSPnef6Ol0000
AAACCTGCATGAACCT-1        0  CD8 T cells  cq4K7ESTSPnef6Ol0000
...                     ...          ...                   ...
E2L8_TTTGTTGGTCGTGATT     S  CD8 T cells  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGGTGTGCCTG    G1    Monocytes  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGGTTAGTTCG     S      B cells  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGGTTGGCTAT    G1    Monocytes  0DZgfpOHWcVI3tgI0000
E2L8_TTTGTTGTCTCATGGA    G1    Monocytes  0DZgfpOHWcVI3tgI0000

                      predictions_scanvi
AAACCTGAGCTAGTGG-1           CD4 T cells
AAACCTGCACATTAGC-1           CD4 T cells
AAACCTGCACTGTTAG-1             Monocytes
AAACCTGCATAGTAAG-1             Monocytes
AAACCTGCATGAACCT-1           CD8 T cells
...                                  ...
E2L8_TTTGTTGGTCGTGATT        CD8 T cells
E2L8_TTTGTTGGTGTGCCTG          Monocytes
E2L8_TTTGTTGGTTAGTTCG            B cells
E2L8_TTTGTTGGTTGGCTAT          Monocytes
E2L8_TTTGTTGTCTCATGGA          Monocytes

[164084 rows x 4 columns]
```

```python
scvi.model.SCVI.setup_anndata(adata, batch_key="batch", layer="counts")
```

```python
# model_census3 = scvi.model.SCVI.load("census_model", adata=adata)
model_census3 = scvi.model.SCVI(adata)
```

```python
start2 = time.time()
model_census3.train(
    max_epochs=100,
)
end2 = time.time()
print(f"Elapsed time: {end2 - start2:.2f} seconds")
```

Output:

```text
GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
HPU available: False, using: 0 HPUs
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:425: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/100 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=100` reached.

Elapsed time: 548.92 seconds
```

We can see that under same conditions, lamin training was faster by about 10% than using the AnnDataLoader

```python
model_census3.history["elbo_train"].tail()
```

Output:

```text
        elbo_train
epoch
95      1828.02417
96     1827.902954
97     1827.885864
98     1827.774658
99     1827.692383
```

```python
adata.obsm["scvi_non_dataloder"] = model_census3.get_latent_representation()
```

```python
sc.pp.neighbors(adata, use_rep="scvi_non_dataloder", key_added="scvi_non_dataloder")
sc.tl.umap(adata, neighbors_key="scvi_non_dataloder")
```

```python
sc.pl.umap(adata, color="batch", title="batch_SCVI_adata")
```

Output:

```text
[figure]
```

```python
sc.pl.umap(adata, color="cell_type", title="cell_type_SCVI_adata")
```

Output:

```text
[figure]
```

## scanvi (regular)

```python
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 164084 × 3315
    obs: 'batch', 'cell_type', 'artifact_uid', 'predictions_scanvi', '_scvi_batch', '_scvi_labels'
    uns: 'scvi', 'umap', 'batch_colors', 'cell_type_colors', 'scanvi', 'log1p', '_scvi_uuid', '_scvi_manager_uuid', 'scvi_non_dataloder'
    obsm: 'scvi', 'X_umap', 'scanvi', 'scvi_non_dataloder'
    layers: 'counts'
    obsp: 'scvi_distances', 'scvi_connectivities', 'scanvi_distances', 'scanvi_connectivities', 'scvi_non_dataloder_distances', 'scvi_non_dataloder_connectivities'
```

```python
scvi.model.SCANVI.setup_anndata(
    adata,
    layer="counts",
    labels_key="cell_type",
    unlabeled_category="label_0",
    batch_key=batch_keys,
)
```

```python
# model_census4 = scvi.model.SCVI.load("census_model", adata=adata)
model_census4 = scvi.model.SCANVI(adata)
```

```python
start4 = time.time()
model_census4.train(
    max_epochs=100,
)
end4 = time.time()
print(f"Elapsed time: {end4 - start4:.2f} seconds")
```

Output:

```text
INFO     Training for 100 epochs.

GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
HPU available: False, using: 0 HPUs
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:425: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/100 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=100` reached.

Elapsed time: 1110.17 seconds
```

```python
model_census4.history["train_accuracy"].tail()
```

Output:

```text
      train_accuracy
epoch
95           0.99784
96          0.997176
97          0.997765
98           0.99765
99          0.997522
```

```python
adata.obsm["scanvi_non_dataloder"] = model_census4.get_latent_representation()
```

```python
sc.pp.neighbors(adata, use_rep="scanvi_non_dataloder", key_added="scanvi_non_dataloder")
sc.tl.umap(adata, neighbors_key="scanvi_non_dataloder")
```

```python
sc.pl.umap(adata, color=["batch"], title=["SCANVI__non_dataloder_" + x for x in ["batch"]])
```

Output:

```text
[figure]
```

```python
sc.pl.umap(adata, color="cell_type", title="SCANVI_non_dataloder")
```

Output:

```text
[figure]
```

```python
adata.obs["predictions_scanvi_non_dataloder"] = model_census4.predict()
```

```python
df = (
    adata.obs.groupby(["cell_type", "predictions_scanvi_non_dataloder"])
    .size()
    .unstack(fill_value=0)
)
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
/tmp/ipykernel_390973/704304115.py:1: FutureWarning: The default of observed=False is deprecated and will be changed to True in a future version of pandas. Pass observed=False to retain current behavior or observed=True to adopt the future default and silence this warning.
  df = adata.obs.groupby(["cell_type", "predictions_scanvi_non_dataloder"]).size().unstack(fill_value=0)

Text(0, 0.5, 'Observed')
[figure]
```

## Compare results

Compute integration metrics

```python
from scib_metrics.benchmark import Benchmarker

bm = Benchmarker(
    adata,
    batch_key="batch",
    label_key="cell_type",
    embedding_obsm_keys=["X_pca", "scvi", "scanvi", "scvi_non_dataloder", "scanvi_non_dataloder"],
    n_jobs=-1,
)
bm.benchmark()
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/scanpy/preprocessing/_pca.py:374: FutureWarning: Argument `use_highly_variable` is deprecated, consider using the mask argument. Use_highly_variable=True can be called through mask_var="highly_variable". Use_highly_variable=False can be called through mask_var=None
  warn(msg, FutureWarning)
Computing neighbors: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5/5 [02:15<00:00, 27.14s/it]
Embeddings:   0%|                                                                                                                               | 0/5 [00:00<?, ?it/s]
rics:   0%|                                                                                                                                 | 0/10 [00:00<?, ?it/s]
rics:   0%|                                                                                              | 0/10 [00:00<?, ?it/s, Bio conservation: isolated_labels]
rics:  10%|████████▌                                                                             | 1/10 [00:05<00:45,  5.10s/it, Bio conservation: isolated_labels]
rics:  10%|███████▏                                                                | 1/10 [00:05<00:45,  5.10s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
rics:  20%|██████████████▍                                                         | 2/10 [00:07<00:26,  3.32s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]
rics:  20%|█████████████████                                                                    | 2/10 [00:07<00:26,  3.32s/it, Bio conservation: silhouette_label]
rics:  30%|█████████████████████████▌                                                           | 3/10 [00:11<00:26,  3.83s/it, Bio conservation: silhouette_label]
rics:  30%|███████████████████████████▌                                                                | 3/10 [00:11<00:26,  3.83s/it, Bio conservation: clisi_knn]
rics:  40%|████████████████████████████████████▊                                                       | 4/10 [00:12<00:15,  2.54s/it, Bio conservation: clisi_knn]
rics:  40%|██████████████████████████████████                                                   | 4/10 [00:12<00:15,  2.54s/it, Batch correction: silhouette_batch]
rics:  50%|██████████████████████████████████████████▌                                          | 5/10 [00:16<00:16,  3.29s/it, Batch correction: silhouette_batch]
rics:  50%
[output shortened]
```

```python
bm.plot_results_table(min_max_scale=False)
```

Output:

```text
/home/access/.conda/envs/scvi/lib/python3.12/site-packages/numpy/lib/nanfunctions.py:1215: RuntimeWarning: Mean of empty slice
  return np.nanmean(a, axis, out=out, keepdims=keepdims)

[figure]
<plottable.table.Table at 0x7438a6749940>
```

As expected SCANVI outperforms the SCVI using the labels data, 
however as can be seen the regular use of Anndataloader dataloader
gives 5% better integration results comparing to the lamin dataloader
