<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/linear_decoder.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/linear_decoder.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Linearly decoded VAE

This notebook shows how to use the 'linearly decoded VAE' model which explicitly links latent variables of cells to genes.

The scVI model learns low-dimensional latent representations of cells which get mapped to parameters of probability distributions which can generate counts consistent to what is observed from data. In the standard version of scVI these parameters for each gene and cell arise from applying neural networks to the latent variables. Neural networks are flexible and can represent non-linearities in the data. This comes at a price, there is no direct link between a latent variable dimension and any potential set of genes which would covary across it.

The `LDVAE` model replaces the neural networks with linear functions. Now a higher value along a latent dimension will directly correspond to higher expression of the genes with high weights assigned to that dimension.

This leads to a generative model comparable to probabilistic PCA or factor analysis, but generates counts rather than real numbers. Using the framework of scVI also allows variational inference which scales to very large datasets and can make use of GPUs for additional speed.

This notebook demonstrates how to fit an `LDVAE` model to scRNA-seq data, plot the latent variables, and interpret which genes are linked to latent variables.

As an example, we use the PBMC 10K from 10x Genomics.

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
import scanpy as sc
import scvi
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

## Initialization

Load data and select the top 1000 variable genes with seurat_v3 method

```python
adata_path = os.path.join(save_dir.name, "pbmc_10k_protein_v3.h5ad")
adata = sc.read(
    adata_path,
    backup_url="https://github.com/YosefLab/scVI-data/raw/master/pbmc_10k_protein_v3.h5ad?raw=true",
)

adata
```

Output:

```text
/tmp/ipykernel_383/1858351664.py:2: FutureWarning: Import from `scanpy.io` instead
  adata = sc.read(
Downloading file 'pbmc_10k_protein_v3.h5ad' from 'https://github.com/YosefLab/scVI-data/raw/master/pbmc_10k_protein_v3.h5ad?raw=true' to '/tmp/tmpz70odp8p'.

  0%|                                              | 0.00/24.9M [00:00<?, ?B/s]
AnnData object with n_obs × n_vars = 6855 × 16727
    obs: 'n_genes', 'percent_mito', 'n_counts'
    var: 'n_cells', 'highly_variable', 'encode', 'hvg_encode'
    uns: 'protein_names'
    obsm: 'protein_expression'
    layers: None (.X)
```

```python
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.normalize_total(adata, target_sum=10e4)
sc.pp.log1p(adata)
adata.raw = adata  # freeze the state in `.raw`

sc.pp.highly_variable_genes(
    adata, flavor="seurat_v3", layer="counts", n_top_genes=1000, subset=True
)
```

Output:

```text
/tmp/ipykernel_383/373437350.py:6: FutureWarning: The argument layer is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.highly_variable_genes(
```

## Create and fit `LDVAE` model

First subsample 1,000 genes from the original data.

Then we initialize an `LinearSCVI` model. Here we set the latent space to have 10 dimensions.

```python
scvi.model.LinearSCVI.setup_anndata(adata, layer="counts")
model = scvi.model.LinearSCVI(adata, n_latent=10)
```

```python
model.train(max_epochs=250, plan_kwargs={"lr": 5e-3}, check_val_every_n_epoch=10)
```

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/250 [00:00<?, ?it/s]
/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

`Trainer.fit` stopped: `max_epochs=250` reached.
```

Inspecting the convergence

```python
train_elbo = model.history["elbo_train"][1:]
test_elbo = model.history["elbo_validation"]

ax = train_elbo.plot()
test_elbo.plot(ax=ax)
```

Output:

```text
<Axes: xlabel='epoch'>
[figure]
```

## Extract and plot latent dimensions for cells

From the fitted model we extract the (mean) values for the latent dimensions. We store the values in the AnnData object for convenience.

```python
Z_hat = model.get_latent_representation()
for i, z in enumerate(Z_hat.T):
    adata.obs[f"Z_{i}"] = z
```

Now we can plot the latent dimension coordinates for each cell. A quick (albeit not complete) way to view these is to make a series of 2D scatter plots that cover all the dimensions. Since we are representing the cells by 10 dimensions, this leads to 5 scatter plots.

```python
fig = plt.figure(figsize=(12, 8))

for f in range(0, 9, 2):
    plt.subplot(2, 3, int(f / 2) + 1)

    plt.scatter(adata.obs[f"Z_{f}"], adata.obs[f"Z_{f + 1}"], marker=".", s=4, label="Cells")

    plt.xlabel(f"Z_{f}")
    plt.ylabel(f"Z_{f + 1}")

plt.subplot(2, 3, 6)
plt.scatter(adata.obs[f"Z_{f}"], adata.obs[f"Z_{f + 1}"], marker=".", label="Cells", s=4)
plt.scatter(adata.obs[f"Z_{f}"], adata.obs[f"Z_{f + 1}"], c="w", label=None)
plt.gca().set_frame_on(False)
plt.gca().axis("off")

lgd = plt.legend(scatterpoints=3, loc="upper left")
for handle in lgd.legend_handles:
    handle.set_sizes([200])


plt.tight_layout()
```

Output:

```text
[figure]
```

The question now is how does the latent dimensions link to genes?

For a given cell x, the expression of the gene g is proportional to x_g = w\_(0, g) * z_0 + ... + w\_(9, g) * z_9. Moving from low values to high values in z_0 will mostly affect expression of genes with large w\_(0, :) weights. We can extract these weights from the `LDVAE` model, and identify which genes have high weights for each latent dimension.

```python
loadings = model.get_loadings()
loadings.head()
```

Output:

```text
                 Z_0       Z_1       Z_2       Z_3       Z_4       Z_5  \
AL645608.8 -0.595832  0.711886  0.589162  0.304141 -0.098546 -0.028096
HES4       -0.520185  0.830595  0.043514  0.156764 -0.359736 -0.243651
ISG15      -0.247785  0.639915  0.326502 -0.012180 -0.037609  0.621009
TNFRSF18   -0.836795  0.180373 -0.193832 -0.106825 -0.258796  2.104280
TNFRSF4    -0.761630  0.708278 -0.156485  0.247645 -0.212987  2.055098

                 Z_6       Z_7       Z_8       Z_9
AL645608.8 -0.006371 -0.318148  0.196647  0.538472
HES4        0.612316  0.032636 -0.115801  0.478514
ISG15       0.221789  0.016691  0.119802  0.007817
TNFRSF18    0.015936  0.314540  1.067401  0.097287
TNFRSF4     0.073044  0.405390  0.767511 -0.124558
```

For every latent variable Z, we extract the genes with largest _magnitude_, and separate genes with large negative values from genes with large positive values. We print out the top 5 genes in each direction for each latent variable.

```python
print(
    "Top loadings by magnitude\n------------------------------------------------------------------"
    "---------------------"
)
for clmn_ in loadings:
    loading_ = loadings[clmn_].sort_values()
    fstr = clmn_ + ":\t"
    fstr += "\t".join([f"{i}, {loading_[i]:.2}" for i in loading_.head(5).index])
    fstr += "\n\t...\n\t"
    fstr += "\t".join([f"{i}, {loading_[i]:.2}" for i in loading_.tail(5).index])
    print(
        fstr
        + "\n-------------------------------------------------------------------------------------"
        "--\n"
    )
```

Output:

```text
Top loadings by magnitude
---------------------------------------------------------------------------------------
Z_0:	IFI27, -1.1	LYPD2, -1.1	C1QA, -1.1	GFI1B, -0.99	TWIST1, -0.95
	...
	GZMK, 1.3	KLRC1, 1.3	LINC02446, 1.4	CD8A, 1.9	CD8B, 1.9
---------------------------------------------------------------------------------------

Z_1:	FCRL5, -1.0	HLA-DQA1, -0.83	SHISA8, -0.81	PPP1R14A, -0.77	CD1C, -0.76
	...
	CD40LG, 1.6	S100B, 1.7	C7ORF57, 1.7	SLC40A1, 1.8	LRRN3, 2.0
---------------------------------------------------------------------------------------

Z_2:	RASD1, -0.84	IGLV3-19, -0.82	RNASE1, -0.8	ZNF683, -0.77	IGHG2, -0.76
	...
	TRAV29DV5, 0.86	CXCL10, 0.86	TRBV23-1, 0.88	MIR4422HG, 0.91	AC004585.1, 1.2
---------------------------------------------------------------------------------------

Z_3:	KLRC1, -2.8	XCL2, -2.7	KLRC2, -2.4	KLRD1, -2.2	XCL1, -2.2
	...
	LINC01781, 1.3	KLK1, 1.3	CD24, 1.4	COCH, 1.4	TSHZ2, 1.5
---------------------------------------------------------------------------------------

Z_4:	ARG1, -1.2	PMCH, -1.1	MIR3681HG, -1.1	TWIST1, -0.88	FOXP3, -0.87
	...
	TYMS, 1.1	CDC20, 1.2	BIRC5, 1.2	FCER1A, 1.2	CCNB2, 1.3
---------------------------------------------------------------------------------------

Z_5:	LYZ, -1.6	S100A9, -1.5	S100A8, -1.5	CD14, -1.4	CST3, -1.4
	...
	CTLA4, 2.2	TRAV4, 2.3	CXCR3, 2.3	FOXP3, 2.5	RTKN2, 2.8
[output shortened]
```

It is important to keep in mind that unlike traditional PCA, these latent variables are not ordered. Z_0 does not necessarily explain more variance than Z_1.

These top genes can be interpreted as following most of the structural variation in the data.

The `LinearSCVI` model further supports the same scVI functionality as the `SCVI` model, so all posterior methods work the same. Here we show how to use scanpy to visualize the latent space.

```python
SCVI_LATENT_KEY = "X_scVI"
SCVI_CLUSTERS_KEY = "leiden_scVI"

adata.obsm[SCVI_LATENT_KEY] = Z_hat
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY, n_neighbors=20)
sc.tl.umap(adata, min_dist=0.3)
sc.tl.leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.8)
```

Output:

```text
/tmp/ipykernel_383/2258835019.py:5: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY, n_neighbors=20)

/tmp/ipykernel_383/2258835019.py:7: FutureWarning: The argument key_added is deprecated and will be removed in the future. Use `out` instead.
  sc.tl.leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.8)
/usr/local/lib/python3.13/site-packages/scverse_misc/_deprecated/__init__.py:117: FutureWarning: The `igraph` and `networkit` implementations of leiden clustering are *orders of magnitude faster*. Set the flavor argument to (and install if needed) 'igraph' or 'networkit' to use them.
In the future, the default backend for leiden will be igraph instead of leidenalg. To achieve the future defaults please pass: `flavor='igraph'` and `n_iterations=2`.
  return func(*args, **kwargs)
```

```python
sc.pl.umap(adata, color=[SCVI_CLUSTERS_KEY])
```

Output:

```text
[figure]
```

```python
zs = [f"Z_{i}" for i in range(model.n_latent)]
sc.pl.umap(adata, color=zs, ncols=3)
```

Output:

```text
[figure]
```
