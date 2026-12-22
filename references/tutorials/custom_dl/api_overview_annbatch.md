<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/custom_dl/api_overview_annbatch.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/custom_dl/api_overview_annbatch.ipynb -->
<!-- last run with scvi-tools: 1.4.3; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Introduction to scvi-tools with Annbatch and Rapids-singlecell

In this introductory tutorial, we go through the different steps of an scvi-tools workflow while using Annbatch, and not Anndata as our dataloader.

[annbatch](https://github.com/scverse/annbatch) is a custom dataloader backend for streaming AnnData-like datasets at very large scale {cite:p}`Gold2026b`.
It builds a zarr-backed `DatasetCollection` from one or more AnnData files and exposes an `annbatch.Loader` that can feed scvi-tools models without materializing the full dataset in memory.
In scvi-tools, model classes expose this path through `setup_annbatch`, which returns an `AnnbatchDataModule` and a registry that can be passed directly to model constructors. In order to use Annbatch with scvi-tools, one should install it with annbatch[zarrs]>=0.2.0.

In addition we will show the usage of [rapids-singlecell](https://rapids-singlecell.readthedocs.io/en/latest/) in Umaps calcualtion. rapids-singlecell provides GPU-accelerated single-cell analysis with an AnnData-first API. It is largely compatible with Scanpy. Computations use CuPy and NVIDIA RAPIDS for performance on large datasets.
In order to use rapids-singlecell with scvi-tools, one should install it with "scvi-tools[rapids]".

Both of those additions improve the runtime of this tutorial comparing to the original [api_tutorial](../quick_start/api_overview.ipynb)

While we focus on scVI in this tutorial, the API is consistent across all models.

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import gc
import os
import tempfile

import scanpy as sc
import scvi
import seaborn as sns
import torch

sc.settings.n_jobs = -1

torch.cuda.empty_cache()
gc.collect()
```

Output:

```text
40
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.4.3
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

## Loading and preparing data

Let us first load a subsampled version of the heart cell atlas dataset described in Litviňuková et al. (2020). scvi-tools has many "built-in" datasets as well as support for loading arbitrary `.csv`, `.loom`, and `.h5ad` (AnnData) files. Please see our tutorial on data loading for more examples.

- Litviňuková, M., Talavera-López, C., Maatz, H., Reichart, D., Worth, C. L., Lindberg, E. L., ... & Teichmann, S. A. (2020). Cells of the adult human heart. Nature, 588(7838), 466-472.

```{important}
All scvi-tools models require AnnData objects as input.
```

```python
adata = scvi.data.heart_cell_atlas_subsampled(save_path=save_dir.name)
adata
```

Output:

```text
INFO     Downloading file at /tmp/tmpta8m06ms/hca_subsampled_20k.h5ad

Downloading...:   0%|          | 0/65714.0 [00:00<?, ?it/s]
AnnData object with n_obs × n_vars = 18641 × 26662
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender', 'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region', 'sample', 'scrublet_score', 'source', 'type', 'version', 'cell_states', 'Used'
    var: 'gene_ids-Harvard-Nuclei', 'feature_types-Harvard-Nuclei', 'gene_ids-Sanger-Nuclei', 'feature_types-Sanger-Nuclei', 'gene_ids-Sanger-Cells', 'feature_types-Sanger-Cells', 'gene_ids-Sanger-CD45', 'feature_types-Sanger-CD45', 'n_counts'
    uns: 'cell_type_colors'
```

Now we preprocess the data to remove, for example, genes that are very lowly expressed and other outliers. For these tasks we prefer the [Scanpy preprocessing module](https://scanpy.readthedocs.io/en/stable/api.html#module-scanpy.pp).

```python
sc.pp.filter_genes(adata, min_counts=3)
```

In scRNA-seq analysis, it's popular to normalize the data. These values are not used by scvi-tools, but given their popularity in other tasks as well as for visualization, we store them in the anndata object separately (via the `.raw` attribute).

```{important}
Unless otherwise specified, scvi-tools models require the raw counts (not log library size normalized). scvi-tools models will run for non-negative real-valued data, but we strongly suggest checking that these possibly non-count values are intended to represent pseudocounts (e.g. SoupX-corrected counts), and not some other normalized data, in which the variance/covariance structure of the data has changed dramatically.
```

```python
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # freeze the state in `.raw`
```

Finally, we perform feature selection, to reduce the number of features (genes in this case) used as input to the scvi-tools model. For best practices of how/when to perform feature selection, please refer to the model-specific tutorial. For scVI, we recommend anywhere from 1,000 to 10,000 HVGs, but it will be context-dependent.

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

Now it's time to run `setup_annbatch()`, which has the very same api as `setup_anndata()` alerts scvi-tools to the locations of various matrices inside the anndata. It's important to run this function with the correct arguments so scvi-tools is notified that your dataset has batches, annotations, etc. For example, if batches are registered with scvi-tools, the subsequent model will correct for batch effects. See the full documentation for details.

In this dataset, there is a "cell_source" categorical covariate, and within each "cell_source", multiple "donors", "gender" and "age_group". There are also two continuous covariates we'd like to correct for: "percent_mito" and "percent_ribo". These covariates can be registered using the `categorical_covariate_keys` argument. If you only have one categorical covariate, you can also use the `batch_key` argument instead.

```python
adata.write_h5ad("hca_subsampled_20k_filtered.h5ad")
```

```python
dm = scvi.model.SCVI.setup_annbatch(
    paths=["hca_subsampled_20k_filtered.h5ad"],
    layer="counts",
    labels_key="cell_type",
    categorical_covariate_keys=["cell_source", "donor"],
    continuous_covariate_keys=["percent_mito", "percent_ribo"],
)
```

Output:

```text
Validating anndatas:   0%|          | 0/1 [00:00<?, ?it/s]
Lazy loading anndatas:   0%|          | 0/1 [00:00<?, ?it/s]
Creating dataset collection:   0%|          | 0/1 [00:00<?, ?it/s]
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/zarr/core/array.py:4682: ZarrUserWarning: Automatic shard shape inference is experimental and may change without notice.
  shard_shape_parsed, chunk_shape_parsed = _auto_partition(
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/zarr/api/asynchronous.py:247: ZarrUserWarning: Consolidated metadata is currently not part in the Zarr format 3 specification. It may not be supported by other zarr implementations and may change in the future.
  warnings.warn(
```

```{warning}
If the adata is modified after running `setup_anndata`, please run `setup_anndata` again, before creating an instance of a model.
```

## Creating and training a model

While we highlight the scVI model here, the API is consistent across all scvi-tools models and is inspired by that of [scikit-learn](https://scikit-learn.org/stable/). For a full list of options, see the scvi [documentation](https://scvi-tools.org).

```python
model = scvi.model.SCVI(registry=dm.registry)
```

We can see an overview of the model by printing it.

```python
model
```

Output:

```text
SCVI model with the following parameters:
n_hidden: 128, n_latent: 10, n_layers: 1, dropout_rate: 0.1, dispersion: gene, gene_likelihood: zinb,
latent_distribution: normal.
Training status: Not Trained
Model's adata is minified?: False
```

```{important}
All scvi-tools models run faster when using a GPU. By default, scvi-tools will use a GPU if one is found to be available. Please see the installation page for more information about installing scvi-tools when a GPU is available.
```

```python
model.train(
    datamodule=dm,
)
```

Output:

```text
GPU available: True (cuda), used: True
TPU available: False, using: 0 TPU cores
💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/opt/anaconda3/envs/scvi_new/lib/python3.13/site-packages/lightning/pytorch/loops/fit_loop.py:317: The number of training batches (5) is smaller than the logging interval Trainer(log_every_n_steps=10). Set a lower value for log_every_n_steps if you want to see logs for the training epoch.

Training:   0%|          | 0/400 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=400` reached.
```

### Saving and loading

Saving consists of saving the model neural network weights, as well as parameters used to initialize the model.

```python
model_dir = os.path.join(save_dir.name, "scvi_model")
model.save(model_dir, overwrite=True, datamodule=dm)
```

```python
model = scvi.model.SCVI.load(model_dir, adata=False)
```

Output:

```text
INFO     File /tmp/tmpta8m06ms/scvi_model/model.pt already downloaded
```

## Obtaining model outputs

```python
inference_dl = dm.inference_dataloader()
```

It's often useful to store the outputs of scvi-tools back into the original anndata, as it permits interoperability with Scanpy.

```python
SCVI_LATENT_KEY = "X_scVI"

latent = model.get_latent_representation(dataloader=inference_dl)
adata.obsm[SCVI_LATENT_KEY] = latent
latent.shape
```

Output:

```text
(18641, 10)
```

The `model.get...()` functions default to using the AnnData that was used to initialize the model. It's possible to also query a subset of the anndata, or even use a completely independent anndata object as long as the anndata is organized in an equivalent fashion.

```python
denoised = model.get_normalized_expression(dataloader=inference_dl, library_size=1e4)
denoised
```

Output:

```text
array([[1.7378012e+01, 2.1277404e+00, 3.7584120e-01, ..., 2.2473043e+01,
        1.1829707e+01, 3.4105945e+02],
       [1.1532291e+00, 2.5655704e-02, 5.5411987e-02, ..., 3.4635267e-01,
        1.2471192e-01, 1.5808533e+01],
       [3.5739213e-01, 3.5051350e-02, 5.5259991e-01, ..., 5.9288219e-02,
        1.7998247e-01, 8.2002058e+00],
       ...,
       [2.0366261e+01, 6.5069280e+00, 9.3790984e-01, ..., 1.5595999e+01,
        9.1564960e+00, 3.1649680e+02],
       [4.6064642e-01, 9.0747580e-02, 9.8809943e-02, ..., 3.4504575e-01,
        1.5397163e-01, 7.1330361e+00],
       [2.0771199e-01, 1.6277014e-01, 7.3777691e-02, ..., 1.2801941e-01,
        7.1286902e-02, 4.0619140e+00]], shape=(18641, 1200), dtype=float32)
```

Let's store the normalized values back in the anndata.

```python
SCVI_NORMALIZED_KEY = "scvi_normalized"
adata.layers[SCVI_NORMALIZED_KEY] = denoised
```

## Interoperability with Scanpy

Scanpy is a powerful python library for visualization and downstream analysis of scRNA-seq data. We show here how to feed the objects produced by scvi-tools into a scanpy workflow.

### Visualization without batch correction

```{warning}
We use UMAP to *qualitatively* assess our low-dimension embeddings of cells. We do not advise using UMAP or any similar approach quantitatively. We do recommend using the embeddings produced by scVI as a plug-in replacement of what you would get from PCA, as we show below.
```

First, we demonstrate the presence of nuisance variation with respect to nuclei/whole cell, age group, and donor by plotting the UMAP results of the top 30 PCA components for the raw count data. We use Rapids-singlecell here.

```python
import rapids_singlecell as rsc
import scanpy as sc
```

```python
# run PCA then generate UMAP plots
rsc.tl.pca(adata)
rsc.pp.neighbors(adata, n_pcs=30, n_neighbors=20)
rsc.tl.umap(adata, min_dist=0.3)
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

We see that while the cell types are generally well separated, nuisance variation plays a large part in the variation of the data.

### Visualization with batch correction (scVI)

Now, let us try using the scVI latent space to generate the same UMAP plots to see if scVI successfully accounts for batch effects in the data.

```python
# use scVI latent space for UMAP generation
rsc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
rsc.tl.umap(adata, min_dist=0.3)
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

We can see that scVI was able to correct for nuisance variation due to nuclei/whole cell, age group, and donor, while maintaining separation of cell types.

### Clustering on the scVI latent space

The user will note that we imported curated labels from the original publication. Our interface with scanpy makes it easy to cluster the data with scanpy from scVI's latent space and then reinject them into scVI (e.g., for differential expression).

```python
# neighbors were already computed using scVI
SCVI_CLUSTERS_KEY = "leiden_scVI"
rsc.tl.leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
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

## Differential expression

We can also use many scvi-tools models for differential expression. For further details on the methods underlying these functions as well as additional options, please see the [API docs](https://docs.scvi-tools.org/en/stable/api/reference/scvi.model.SCVI.html#scvi.model.SCVI.differential_expression).

```python
adata.obs.cell_type.head()
```

Output:

```text
AACTCCCCACGAGAGT-1-HCAHeart7844001                      Myeloid
ATAACGCAGAGCTGGT-1-HCAHeart7829979    Ventricular_Cardiomyocyte
GTCAAGTCATGCCACG-1-HCAHeart7702879                   Fibroblast
GGTGATTCAAATGAGT-1-HCAHeart8102858                  Endothelial
AGAGAATTCTTAGCAG-1-HCAHeart8102863                  Endothelial
Name: cell_type, dtype: category
Categories (11, object): ['Adipocytes', 'Atrial_Cardiomyocyte', 'Endothelial', 'Fibroblast', ..., 'Neuronal', 'Pericytes', 'Smooth_muscle_cells', 'Ventricular_Cardiomyocyte']
```

```python
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 18641 × 1200
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender', 'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region', 'sample', 'scrublet_score', 'source', 'type', 'version', 'cell_states', 'Used', 'leiden_scVI'
    var: 'gene_ids-Harvard-Nuclei', 'feature_types-Harvard-Nuclei', 'gene_ids-Sanger-Nuclei', 'feature_types-Sanger-Nuclei', 'gene_ids-Sanger-Cells', 'feature_types-Sanger-Cells', 'gene_ids-Sanger-CD45', 'feature_types-Sanger-CD45', 'n_counts', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm', 'highly_variable_nbatches'
    uns: 'cell_type_colors', 'log1p', 'hvg', 'pca', 'neighbors', 'umap', 'donor_colors', 'cell_source_colors', 'leiden_scVI', 'leiden_scVI_colors'
    obsm: 'X_scVI', 'X_pca', 'X_umap'
    varm: 'PCs'
    layers: 'counts', 'scvi_normalized'
    obsp: 'distances', 'connectivities'
```

For example, a 1-vs-1 DE test is as simple as:

```python
de_df = model.differential_expression(
    groupby="cell_type",
    group1="Endothelial",
    group2="Fibroblast",
    dataloader=dm.inference_dataloader(),
)
de_df.head()
```

Output:

```text
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
        proba_m1  proba_m2  bayes_factor    scale1    scale2  raw_mean1  \
PECAM1    0.9990    0.0010      6.906745  0.005389  0.000329   2.065953
EGFL7     0.9986    0.0014      6.569875  0.008212  0.000376   2.376734
VWF       0.9986    0.0014      6.569875  0.015251  0.000537   5.072524
SOX17     0.9974    0.0026      5.949637  0.001599  0.000061   0.784376
STC1      0.9972    0.0028      5.875328  0.002328  0.000076   0.785349

        raw_mean2  non_zeros_proportion1  non_zeros_proportion2  \
PECAM1   0.075634               0.653930               0.054374
EGFL7    0.036795               0.741543               0.025756
VWF      0.054374               0.808226               0.032298
SOX17    0.006541               0.307617               0.004497
STC1     0.004088               0.198832               0.003271

        raw_normalized_mean1  raw_normalized_mean2                 comparison  \
PECAM1             60.611971              3.404117  Endothelial vs Fibroblast
EGFL7              89.507459              1.169474  Endothelial vs Fibroblast
VWF               169.693559              2.207696  Endothelial vs Fibroblast
SOX17              17.128150              0.185868  Endothelial vs Fibroblast
STC1               17.157583              0.194772  Endothelial vs Fibroblast

             group1      group2
PECAM1  Endothelial  Fibroblast
EGFL7   Endothelial  Fibroblast
VWF     Endothelial  Fibroblast
SOX17   Endothelial  Fibroblast
STC1    Endothelial  Fibroblast
```

We can also do a 1-vs-all DE test, which compares each cell type with the rest of the dataset:

```python
de_df = model.differential_expression(
    groupby="cell_type", mode="change", dataloader=dm.inference_dataloader()
)
de_df.head()
```

Output:

```text
DE...:   0%|          | 0/11 [00:00<?, ?it/s]
           proba_de  proba_not_de  bayes_factor    scale1    scale2  \
HK2          0.9986        0.0014      6.569875  0.001874  0.000116
MLXIPL       0.9986        0.0014      6.569875  0.004701  0.000100
FASN         0.9984        0.0016      6.436144  0.009068  0.000118
DGAT2        0.9984        0.0016      6.436144  0.004091  0.000057
LINC01194    0.9984        0.0016      6.436144  0.001113  0.000057

           pseudocounts  delta  lfc_mean  lfc_median   lfc_std  ...  \
HK2            0.000005   0.25  4.638242    4.423180  1.821204  ...
MLXIPL         0.000005   0.25  6.342428    5.925156  2.348085  ...
FASN           0.000005   0.25  6.570916    6.713694  1.967809  ...
DGAT2          0.000005   0.25  6.298748    6.401631  1.836274  ...
LINC01194      0.000005   0.25  5.079752    4.628262  2.109121  ...

           raw_mean1  raw_mean2  non_zeros_proportion1  non_zeros_proportion2  \
HK2         1.117241   0.023789               0.455172               0.019842
MLXIPL      2.986207   0.013084               0.772414               0.011732
FASN        7.062069   0.025087               0.841379               0.022167
DGAT2       2.682759   0.005028               0.593103               0.004866
LINC01194   0.262069   0.002379               0.103448               0.002379

           raw_normalized_mean1  raw_normalized_mean2  is_de_fdr_0.05  \
HK2                   19.389530              0.763768            True
MLXIPL                51.871319              0.461252            True
FASN                 129.074369              1.084626            True
DGAT2                 43.613543              0.194096            True
LINC01194              4.863381              0.107672            True

                   comparison      group1 group2
[output shortened]
```

We now extract top markers for each cluster using the DE results.

```python
markers = {}
cats = adata.obs.cell_type.cat.categories
for c in cats:
    cid = f"{c} vs Rest"
    cell_type_df = de_df.loc[de_df.comparison == cid]

    cell_type_df = cell_type_df[cell_type_df.lfc_mean > 0]

    cell_type_df = cell_type_df[cell_type_df["bayes_factor"] > 3]
    cell_type_df = cell_type_df[cell_type_df["non_zeros_proportion1"] > 0.1]

    markers[c] = cell_type_df.index.tolist()[:3]
```

```python
sc.tl.dendrogram(adata, groupby="cell_type", use_rep="X_scVI")
```

```python
sc.pl.dotplot(
    adata,
    markers,
    groupby="cell_type",
    dendrogram=True,
    color_map="Blues",
    swap_axes=True,
    use_raw=True,
    standard_scale="var",
)
```

Output:

```text
[figure]
```

We can also visualize the scVI normalized gene expression values with the `layer` option.

```python
sc.pl.heatmap(
    adata,
    markers,
    groupby="cell_type",
    layer="scvi_normalized",
    standard_scale="var",
    dendrogram=True,
    figsize=(8, 12),
)
```

Output:

```text
[figure]
```

## Logging information

Verbosity varies in the following way:

- `logger.setLevel(logging.WARNING)` will show a progress bar.
- `logger.setLevel(logging.INFO)` will show global logs including the number of jobs done.
- `logger.setLevel(logging.DEBUG)` will show detailed logs for each training (e.g the parameters tested).

This function's behaviour can be customized, please refer to its documentation for information about the different parameters available.

In general, you can use `scvi.settings.verbosity` to set the verbosity of the scvi package.
Note that `verbosity` corresponds to the logging levels of the standard python `logging` module. By default, that verbosity level is set to `INFO` (=20).
As a reminder the logging levels are:

<table class="docutils align-center">
<colgroup>
<col style="width: 48%">
<col style="width: 52%">
</colgroup>
<thead>
<tr class="row-odd"><th class="head"><p>Level</p></th>
<th class="head"><p>Numeric value</p></th>
</tr>
</thead>
<tbody>
<tr class="row-even"><td><p><code class="docutils literal notranslate"><span class="pre">CRITICAL</span></code></p></td>
<td><p>50</p></td>
</tr>
<tr class="row-odd"><td><p><code class="docutils literal notranslate"><span class="pre">ERROR</span></code></p></td>
<td><p>40</p></td>
</tr>
<tr class="row-even"><td><p><code class="docutils literal notranslate"><span class="pre">WARNING</span></code></p></td>
<td><p>30</p></td>
</tr>
<tr class="row-odd"><td><p><code class="docutils literal notranslate"><span class="pre">INFO</span></code></p></td>
<td><p>20</p></td>
</tr>
<tr class="row-even"><td><p><code class="docutils literal notranslate"><span class="pre">DEBUG</span></code></p></td>
<td><p>10</p></td>
</tr>
<tr class="row-odd"><td><p><code class="docutils literal notranslate"><span class="pre">NOTSET</span></code></p></td>
<td><p>0</p></td>
</tr>
</tbody>
</table>
