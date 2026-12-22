<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/harmonization.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/harmonization.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Atlas-level integration of lung data

An important task of single-cell analysis is the integration of several samples, which we can perform with scVI. For integration, scVI treats the data as unlabelled. When our dataset is fully labelled (perhaps in independent studies, or independent analysis pipelines), we can obtain an integration that better preserves biology using scANVI, which incorporates cell type annotation information. Here we demonstrate this functionality with an integrated analysis of cells from the lung atlas integration task from the [scIB manuscript](https://www.biorxiv.org/content/10.1101/2020.05.22.111161v2). The same pipeline would generally be used to analyze any collection of scRNA-seq datasets.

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

import scanpy as sc
import scvi
import seaborn as sns
import torch
from rich import print
from scib_metrics.benchmark import Benchmarker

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

## Dataset Preprocessing
For this tutorial we use an already preprocessed dataset from the lung atlas integration task in the [scIB manuscript](https://www.biorxiv.org/content/10.1101/2020.05.22.111161v2). To see the exact preprocessing that was done, or to preprocess your own scRNA dataset for use with scvi-tools models, see our [preprocessing tutorial](https://docs.scvi-tools.org/en/stable/tutorials/notebooks/use_cases/preprocessing.html#scrna-seq).

```python
# download preprocessed dataset
adata_path = os.path.join(save_dir.name, "lung_atlas_preprocessed.h5ad")

adata = sc.read(
    adata_path,
    backup_url="https://exampledata.scverse.org/scvi-tools/lung_atlas_preprocessed.h5ad",
)
adata
```

Output:

```text
/tmp/ipykernel_383/2799818186.py:4: FutureWarning: Import from `scanpy.io` instead
  adata = sc.read(
Downloading file 'lung_atlas_preprocessed.h5ad' from 'https://exampledata.scverse.org/scvi-tools/lung_atlas_preprocessed.h5ad' to '/tmp/tmpv02tza6j'.

  0%|                                               | 0.00/659M [00:00<?, ?B/s]
AnnData object with n_obs × n_vars = 32472 × 2000
    obs: 'dataset', 'location', 'nGene', 'nUMI', 'patientGroup', 'percent.mito', 'protocol', 'sanger_type', 'size_factors', 'sampling_method', 'batch', 'cell_type', 'donor'
    var: 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm', 'highly_variable_nbatches'
    uns: 'hvg'
    layers: 'counts', None (.X)
```

## Integration with scVI

As a first step, we assume that the data is completely unlabelled and we wish to find common axes of variation between the two datasets. There are many methods available in scanpy for this purpose (BBKNN, Scanorama, etc.). In this notebook we present scVI. To run scVI, we simply need to:

- Register the AnnData object with the correct key to identify the sample and the layer key with the count data.
- Create an SCVI model object.

```python
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="batch")
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/data/fields/_base_field.py:63: UserWarning: adata.layers[counts] does not contain unnormalized count data. Are you sure this is what you want?
  self.validate_field(adata)
```

We note that these parameters are non-default; however, they have been verified to generally work well in the integration task.

```python
model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")
```

Now we train scVI. This should take a couple of minutes on a Colab session

```python
model.train()
```

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/246 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=246` reached.
```

Once the training is done, we can evaluate the latent representation of each cell in the dataset and add it to the AnnData object

```python
SCVI_LATENT_KEY = "X_scVI"
adata.obsm[SCVI_LATENT_KEY] = model.get_latent_representation()
```

Finally, we can cluster the dataset and visualize it the scVI latent space.

```python
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
sc.tl.leiden(adata)
```

Output:

```text
/tmp/ipykernel_383/2529970008.py:1: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)

/usr/local/lib/python3.13/site-packages/scverse_misc/_deprecated/__init__.py:117: FutureWarning: The `igraph` and `networkit` implementations of leiden clustering are *orders of magnitude faster*. Set the flavor argument to (and install if needed) 'igraph' or 'networkit' to use them.
In the future, the default backend for leiden will be igraph instead of leidenalg. To achieve the future defaults please pass: `flavor='igraph'` and `n_iterations=2`.
  return func(*args, **kwargs)
```

To visualize the scVI's learned embeddings, we use UMAP.

```python
sc.tl.umap(adata, min_dist=0.3)
sc.pl.umap(
    adata,
    color=["batch", "leiden"],
    frameon=False,
    ncols=1,
)
```

Output:

```text
[figure]
```

Because this data has been used for benchmarking, we have access here to curated annotations. We can use those to assess whether the integration worked reasonably well.

```python
sc.pl.umap(
    adata,
    color=["cell_type"],
    frameon=False,
    ncols=1,
)
```

Output:

```text
[figure]
```

At a quick glance, it looks like the integration worked well. Indeed, the two datasets are relatively mixed in latent space and the cell types cluster together. We see that this dataset is quite complex, where only some batches contain certain cell types.

Below we quantify the performance.

## Integration with scANVI

Previously, we used scVI as we assumed we did not have any cell type annotations available to guide us. Consequently, after the previous analysis, one would have to annotate clusters using differential expression, or by other means.

Now, we assume that all of our data is annotated. This can lead to a more accurate integration result when using scANVI, i.e., our latent data manifold is better suited to downstream tasks like visualization, trajectory inference, or nearest-neighbor-based tasks. scANVI requires:

- the sample identifier for each cell (as in scVI)
- the cell type/state for each cell

scANVI can also be used for label transfer and we recommend checking out the other scANVI tutorials to see explore this functionality.

Since we've already trained an scVI model on our data, we will use it to initialize scANVI.  When initializing scANVI, we provide it the `labels_key`. As scANVI can also be used for datasets with partially-observed annotations, we need to give it the name of the category that corresponds to unlabeled cells. As we have no unlabeled cells, we can give it any random name that is not the name of an exisiting cell type.

```{important}
scANVI should be initialized from a scVI model pre-trained on the same exact data.
```

```python
scanvi_model = scvi.model.SCANVI.from_scvi_model(
    model,
    adata=adata,
    labels_key="cell_type",
    unlabeled_category="Unknown",
)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/data/fields/_base_field.py:63: UserWarning: adata.layers[counts] does not contain unnormalized count data. Are you sure this is what you want?
  self.validate_field(adata)
```

```python
scanvi_model.train(max_epochs=20, n_samples_per_label=100)
```

Output:

```text
INFO     Training for 20 epochs.

GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/20 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=20` reached.
```

Now we can retrieve the latent space

```python
SCANVI_LATENT_KEY = "X_scANVI"
adata.obsm[SCANVI_LATENT_KEY] = scanvi_model.get_latent_representation(adata)
```

Again, we may visualize the latent space as well as the inferred labels

```python
sc.pp.neighbors(adata, use_rep=SCANVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.3)
```

Output:

```text
/tmp/ipykernel_383/4239678700.py:1: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep=SCANVI_LATENT_KEY)
```

```python
sc.pl.umap(
    adata,
    color=["cell_type"],
    frameon=False,
    ncols=1,
)
```

Output:

```text
[figure]
```

### Compute integration metrics

Here we use the [scib-metrics](https://scib-metrics.readthedocs.io/en/stable/) package, which contains scalable implementations of the metrics used in the scIB benchmarking suite. We can use these metrics to assess the quality of the integration.

We can see that the additional training with label information and scANVI improved the metrics that capture bio conservation (`cLISI, Silhouette labels`) without sacrificing too much batch correction power (`iLISI, Silhouette batch`)

```python
bm = Benchmarker(
    adata,
    batch_key="batch",
    label_key="cell_type",
    embedding_obsm_keys=["X_pca", SCVI_LATENT_KEY, SCANVI_LATENT_KEY],
    n_jobs=-1,
)
bm.benchmark()
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scib_metrics/benchmark/_core.py:197: FutureWarning: The argument mask_var is deprecated and will be removed in the future. Use `mask` instead.
  sc.tl.pca(self._adata, svd_solver=self._solver, mask_var=None)

Computing neighbors:   0%|          | 0/3 [00:00<?, ?it/s]
Computing neighbors:  33%|███▎      | 1/3 [00:02<00:04,  2.08s/it]
Computing neighbors:  67%|██████▋   | 2/3 [00:03<00:01,  1.60s/it]
Computing neighbors: 100%|██████████| 3/3 [00:04<00:00,  1.50s/it]
Computing neighbors: 100%|██████████| 3/3 [00:04<00:00,  1.58s/it]
Embeddings:   0%|          | 0/3 [00:00<?, ?it/s]
Metrics:   0%|          | 0/11 [00:00<?, ?it/s]

Metrics:   0%|          | 0/11 [00:00<?, ?it/s, Bio conservation: isolated_labels]

WARNING:jax._src.xla_bridge:An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.

Metrics:   9%|▉         | 1/11 [00:06<01:06,  6.61s/it, Bio conservation: isolated_labels]

Metrics:   9%|▉         | 1/11 [00:07<01:06,  6.61s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]

Metrics:  18%|█▊        | 2/11 [00:12<00:55,  6.19s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]

Metrics:  18%|█▊        | 2/11 [00:12<00:55,  6.19s/it, Bio conservation: silhouette_label]

Metrics:  27%|██▋       | 3/11 [00:18<00:47,  5.93s/it, Bio conservation: silhouette_label]

Metrics:  27%|██▋       | 3/11 [00:18<00:47,  5.93s/it, Bio conservation: clisi_knn]

Metrics:  36%|███▋      | 4/11 [00:18<00:27,  3.91s/it, Bio conservation: clisi_knn]

Metrics:  36%|███▋      | 4/11 [00:19<00:27,  3.91s/it, Batch correction: bras]
[output shortened]
```

```python
bm.plot_results_table(min_max_scale=False)
```

Output:

```text
[figure]
<plottable.table.Table at 0x7965c4232e40>
```

```python
df = bm.get_results(min_max_scale=False)
print(df)
```

Output:

```text
              Isolated labels        KMeans NMI        KMeans ARI  \
Embedding
X_pca                 0.64364          0.676374          0.468682
X_scVI               0.610286          0.632203           0.42125
X_scANVI             0.694482          0.778303          0.626232
Metric Type  Bio conservation  Bio conservation  Bio conservation

             Silhouette label             cLISI              BRAS  \
Embedding
X_pca                0.557418               1.0          0.484236
X_scVI               0.541687          0.994348          0.803112
X_scANVI             0.624962               1.0          0.789033
Metric Type  Bio conservation  Bio conservation  Batch correction

                        iLISI              KBET Graph connectivity  \
Embedding
X_pca                0.003445          0.223724           0.728504
X_scVI               0.113059          0.331711           0.907963
X_scANVI             0.085681          0.333674           0.945324
Metric Type  Batch correction  Batch correction   Batch correction

               PCR comparison Batch correction Bio conservation  \
Embedding
X_pca                     0.0         0.287982         0.669223
X_scVI               0.877744         0.606718         0.639955
X_scANVI             0.722978         0.575338         0.744796
Metric Type  Batch correction  Aggregate score  Aggregate score

                       Total
Embedding
[output shortened]
```
