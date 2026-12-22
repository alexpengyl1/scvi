<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/scVI_DE_worm.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/scVI_DE_worm.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Differential expression on C. elegans data

This notebook was contributed by Eduardo Beltrame [@Munfred](https://github.com/Munfred) and edited by Romain Lopez, Adam Gayoso, and Pierre Boyeau.

Processing and visualizing 89k cells from Packer et al. 2019 C. elegans 10xv2 single cell data

Original article:
`A lineage-resolved molecular atlas of C. elegans embryogenesis at single-cell resolution`

https://science.sciencemag.org/content/365/6459/eaax1971.long

The anndata object we provide  has 89,701 cells and 20,222 genes.
It includes short gene descriptions from [WormBase](https://wormbase.org) that will show up when mousing over the interactive plots.

**Steps performed**:

1. Loading the data from anndata containing cell labels and gene descriptions
1. Training the model with batch labels for integration with scVI
1. Retrieving the scVI latent space and imputed values
1. Visualize the latent space with an interactive t-SNE plot using Plotly
1. Perform differential expression and visualize with interactive volcano plot and heatmap using Plotly

This notebook was designed to be run in Google Colab.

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
import numpy as np
import pandas as pd
import plotnine as p9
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

```python
adata_path = os.path.join(save_dir.name, "packer2019.h5ad")

adata = sc.read(
    adata_path,
    backup_url="https://github.com/Munfred/wormcells-site/releases/download/packer2019/packer2019.h5ad",
)
adata
```

Output:

```text
/tmp/ipykernel_382/458170166.py:3: FutureWarning: Import from `scanpy.io` instead
Downloading file 'packer2019.h5ad' from 'https://github.com/Munfred/wormcells-site/releases/download/packer2019/packer2019.h5ad' to '/tmp/tmpqfbq_1ph'.

  0%|                                               | 0.00/685M [00:00<?, ?B/s]
AnnData object with n_obs × n_vars = 89701 × 20222
    obs: 'cell', 'numi', 'time_point', 'batch', 'size_factor', 'cell_type', 'cell_subtype', 'plot_cell_type', 'raw_embryo_time', 'embryo_time', 'embryo_time_bin', 'raw_embryo_time_bin', 'lineage', 'passed_qc'
    var: 'gene_id', 'gene_name', 'gene_description'
    layers: None (.X)
```

## Take a look at the gene descriptions

The gene descriptions were taken using the [WormBase API](https://wormbase.org/about/userguide/for_developers#3--10).

```python
display(adata.var.head().style.set_properties(subset=["gene_description"], **{"width": "600px"}))
```

Output:

```text
<pandas.io.formats.style.Styler at 0x732468781400>
```

## Selecting genes and loading data

We use the utility `scvi.data.poisson_gene_selection` to select genes according to their dropout rate, which is a simple and scalable approach to select genes.

This method was described by Andrews & Hemberg in the article `M3Drop: dropout-based feature selection for scRNASeq `:
https://academic.oup.com/bioinformatics/article/35/16/2865/5258099

This method modifies the adata to add the following fields:

```
highly_variable                   # boolean true for chosen genes
observed_fraction_zeros	       # fraction of observed zeros per gene
expected_fraction_zeros	       # expected fraction of observed zeros per gene
prob_zero_enriched_nbatches	   # If batch_key is given, this denotes in how many batches genes are detected as zero enriched
prob_zero_enrichment	          # Probability of zero enrichment, median across batches in the case of multiple batches
prob_zero_enrichment_rank         # Rank of the gene according to probability of zero enrichment
```

```{note}
Gene selection is an important step to obtain relevant cell representations with scVI.
Generally, selecting the top few thousands top-ranking genes predicted by a gene selection tool suffice to obtain good performance.

Increasing the number of selected genes may be required in some applications, e.g., to increase the number of considered genes for differential expression.
Note, however, that this will increase the time required to reach convergence and GPU memory load.
It may also require to tune scVI's model hyperparameters (see the autotune tutorial)

Alternatives to the Poisson gene selection can be used, e.g., via scanpy or seurat.
```

```python
scvi.data.poisson_gene_selection(adata)
adata.var.head()
```

Output:

```text
                       gene_id gene_name  \
index
WBGene00010957  WBGene00010957    nduo-6
WBGene00010958  WBGene00010958    ndfl-4
WBGene00010959  WBGene00010959    nduo-1
WBGene00010960  WBGene00010960     atp-6
WBGene00010961  WBGene00010961    nduo-2

                                                 gene_description  \
index
WBGene00010957  Is affected by several genes including daf-16;...
WBGene00010958  Is enriched in Psub2 based on RNA-seq studies....
WBGene00010959  Is an ortholog of human MT-ND1 (mitochondriall...
WBGene00010960  Is predicted to contribute to proton-transport...
WBGene00010961  Is affected by several genes including hsf-1; ...

                highly_variable  observed_fraction_zeros  \
index
WBGene00010957            False                 0.075685
WBGene00010958             True                 0.659680
WBGene00010959             True                 0.201993
WBGene00010960             True                 0.138081
WBGene00010961             True                 0.468434

                expected_fraction_zeros  prob_zero_enriched_nbatches  \
index
WBGene00010957                 0.002028                            0
WBGene00010958                 0.623356                            1
WBGene00010959                 0.046608                            1
WBGene00010960                 0.001848                            1
[output shortened]
```

```python
adata = adata[:, adata.var["highly_variable"]]  # focus on selected genes
adata.layers["counts"] = adata.X.copy().tocsr()  # converts to CSR format, preserve counts

scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="batch")  # prepare data for scVI
```

Output:

```text
/tmp/ipykernel_382/4273034814.py:2: ImplicitModificationWarning: Setting element `.layers['counts']` of view, initializing view as actual.
```

```{note}
For general pre-processing for various datatypes used by scvi-tools models, see the [preprocessing tutorial](https://docs.scvi-tools.org/en/stable/tutorials/notebooks/use_cases/preprocessing.html#scrna-seq).
```

## Define and train the model

```python
model = scvi.model.SCVI(
    adata, gene_likelihood="nb"
)  # We use Negative Binomial count likelihoods, following Boyeau et al., 2023.
model.train(
    check_val_every_n_epoch=1,
    max_epochs=400,
    early_stopping=True,
    early_stopping_patience=20,
    early_stopping_monitor="elbo_validation",
)
```

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/400 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=400` reached.
```

```python
# Ensure convergence
train_test_results = model.history["elbo_train"]
train_test_results["elbo_validation"] = model.history["elbo_validation"]
train_test_results.iloc[10:].plot(logy=True)  # exclude first 10 epochs
plt.show()
```

Output:

```text
[figure]
```

## Get the latent space and compute UMAP

```python
SCVI_LATENT_KEY = "X_scVI"

latent = model.get_latent_representation()
adata.obsm[SCVI_LATENT_KEY] = latent
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
sc.tl.umap(adata)
sc.pl.umap(adata, color="cell_type")
```

Output:

```text
/tmp/ipykernel_382/515591732.py:5: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.

[figure]
```

## Performing Differential Expression in scVI

Differential expression (DE) analysis is used to quantify the differences in gene expression across subpopulations of genes.
If we have two sets of cells $A$ and $B$, a DE test is typically used to predict two things for each gene:

1. Whether the gene's expression levels are significantly different in the A and B sets of cells.
1. An effect size that quantifies the strength of the differential expression.

Once trained, scVI can natively perform both of these tasks.
Additionally, its differential expression module can account for batch effects and filter DE genes expected to be of little relevance.

### Selecting cell subpopulations to compare

```python
# let's take a look at abundances of different cell types
adata.obs["cell_type"].value_counts()
```

Output:

```text
cell_type
nan                               35052
Body_wall_muscle                  17520
Hypodermis                         7746
Ciliated_amphid_neuron             6090
Ciliated_non_amphid_neuron         4468
Seam_cell                          2766
Pharyngeal_muscle                  2562
Glia                               1857
Intestine                          1732
Pharyngeal_neuron                  1471
Pharyngeal_marginal_cell            911
Coelomocyte                         787
Pharyngeal_gland                    786
GLR                                 768
Intestinal_and_rectal_muscle        568
Germline                            499
Pharyngeal_intestinal_valve         493
Arcade_cell                         434
Z1_Z4                               372
Rectal_cell                         327
M_cell                              315
ABarpaaa_lineage                    273
Rectal_gland                        265
Excretory_cell                      215
Excretory_gland                     205
hmc                                 189
hmc_homolog                         155
T                                   141
hmc_and_homolog                     122
[output shortened]
```

scVI provides several options to identify the two populations of interest.

```python
cell_type_1 = "Ciliated_non_amphid_neuron"
cell_idx1 = adata.obs["cell_type"] == cell_type_1
print(sum(cell_idx1), "cells of type", cell_type_1)

cell_type_2 = "Intestine"
cell_idx2 = adata.obs["cell_type"] == cell_type_2
print(sum(cell_idx2), "cells of type", cell_type_2)

# or equivalently, provide a string of the form "my_celltype_column == 'desired_celltype'"
# cell_idx1 = "cell_type == 'Ciliated_non_amphid_neuron'"
# cell_idx2 = "cell_type == 'Intestine'"
```

Output:

```text
4468 cells of type Ciliated_non_amphid_neuron
1732 cells of type Intestine
```

### Basic principle

#### DE and log fold-changes

scVI can natively be used to perform differential expression analyses to compare populations of cells, as described [here](https://doi.org/10.1101/794289) and [there](https://doi.org/10.1101/2022.05.27.493625).
It achieves this by estimating the posterior distribution of the log fold-change (LFC) between subpopulations $A$ and $B$.
Specifically, for a given gene g, scVI calculates the LFC as the difference between the logarithm of its expression level in population A, denoted by $h_g^A$, and the logarithm of its expression level in population B, denoted by $h_g^B$.

The resulting value, denoted by $\beta_g$, provides insights into the expression patterns of gene $g$.
Values close to zero indicate that the gene is expressed similarly in both populations, positive values suggest upregulation in population A and negative values indicate downregulation in population A. This information can be used to better understand the biological mechanisms underlying the differences between the two cell populations.

#### DE testing

In addition to estimating the LFC, scVI can also detect which genes have *significant* expression patterns.
To tag which genes are differentially expressed, scVI tests the following competing hypotheses
$M_{1, g}: \beta_g \in [-\delta, \delta]$ and $M_{2, g}: \beta_g \in (-\infty, -\delta) \cup (\delta, \infty)$.
Here, $\delta$ denotes a small LFC threshold, such that $\beta_g \in [-\delta, \delta]$ is evidence that the gene is equally expressed in the two subpopulations.

Differentially expressed genes are identified by computing the posterior probability of $M_{2, g}$.

### Running DE analyses

#### Running and understanding a DE run

A simple DE analysis can then be performed using the following command

```python
de_change = model.differential_expression(idx1=cell_idx1, idx2=cell_idx2, mode="change")
de_change
```

Output:

```text
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
                proba_de  proba_not_de  bayes_factor    scale1    scale2  \
index
WBGene00012420    0.9998        0.0002      8.516943  0.003494  0.000075
WBGene00006538    0.9996        0.0004      7.823621  0.001496  0.000007
WBGene00002994    0.9994        0.0006      7.417964  0.000676  0.000079
WBGene00001123    0.9994        0.0006      7.417964  0.000685  0.000003
WBGene00004372    0.9994        0.0006      7.417964  0.000949  0.000009
...                  ...           ...           ...       ...       ...
WBGene00020549    0.3344        0.6656     -0.688351  0.000140  0.000140
WBGene00002583    0.3330        0.6670     -0.694648  0.000106  0.000102
WBGene00000766    0.3300        0.6700     -0.708185  0.000062  0.000061
WBGene00021839    0.3220        0.6780     -0.744596  0.000265  0.000258
WBGene00019401    0.3072        0.6928     -0.813242  0.000359  0.000365

                pseudocounts  delta  lfc_mean  lfc_median   lfc_std   lfc_min  \
index
WBGene00012420  1.805384e-07   0.25  5.855345    5.896122  1.274876 -0.242988
WBGene00006538  1.805384e-07   0.25  7.811471    7.927327  1.627376 -1.964796
WBGene00002994  1.805384e-07   0.25  3.179228    3.229383  0.813079  0.004316
WBGene00001123  1.805384e-07   0.25  7.615411    7.804870  2.146841 -1.226577
WBGene00004372  1.805384e-07   0.25  6.989861    7.115019  1.626614 -0.450557
...                      ...    ...       ...         ...       ...       ...
WBGene00020549  1.805384e-07   0.25  0.030315   -0.008036  0.612760 -1.635737
WBGene00002583  1.805384e-07   0.25  0.043341    0.020000  0.529314 -1.659595
WBGene00000766  1.805384e-07   0.25  0.028176    0.011437  0.622562 -1.703488
WBGene00021839  1.805384e-07   0.25  0.081535   -0.003337  0.635512 -2.064734
WBGene00019401  1.805384e-07   0.25  0.014230   -0.021386  0.502903 -1.562145

                  lfc_max  raw_mean1  raw_mean2  non_zeros_proportion1  \
[output shortened]
```

This method returns a pandas DataFrame, where each row corresponds to a gene.
The most important columns of this dataframe are the following.
**proba_de**, which captures the posterior probability of $M_{2, g}$ that the gene is differentially expressed. Values close to one indicate that the gene is DE;
**lfc_mean** and **lfc_median**, respectively denoting the mean and the median of the posterior distribution of $\beta_g$. Positive values of the LFC signify that the gene is upregulated in `idx1`;
**is_de_fdr_0.05** is `True` when the gene is tagged DE after FDR correction at target level $\alpha=0.05$. The target level can be adjusted by specifying `fdr_target` in the `differential_expression` method.

#### Main hyperparameters

Additional parameters can be tuned in specific applications.

1. **weights**, which can correspond to <span style="color:#eb5e34">"uniform"</span> or <span style="color:#eb5e34">"importance"</span> specify how normalized gene expressions in the two subpopulations are computed. The <span style="color:#eb5e34">"importance"</span> flavor is specifically designed to provide FDR-calibrated gene sets, but may be overkill if you only aim to rank genes (via their LFC for instance).
1. **filter_outlier_cells** filters out outlier cells prior to computing normalized gene expressions. It is important to set this parameter to `True` when `weights='importance'`.
1. **delta** allows to specify $\delta$, which is used to detect differentially expressed genes. It can also be set automatically using `delta=None`
1. **pseudocounts**, which is zero by default, but can be set to a small value (e.g., 1e-6) when many detected DE genes are seldom expressed in the compared populations.
1. **batch_correction**, which should be set to `True` to account for batch effects. This only makes sense when `idx1` and `idx2` denote cells coming from overlapping batches.

The exact function of these parameters is described [here](https://doi.org/10.1101/2022.05.27.493625).

### Volcano plot of change mode DE with p-values

```python
de_change_uniform = model.differential_expression(
    idx1=cell_idx1,  # we use the same cells as chosen before
    idx2=cell_idx2,
    weights="uniform",
    batch_correction=True,
    mode="change",
)

# manipulate the DE results for plotting
de_change_uniform["log10_pscore"] = np.log10(de_change_uniform["proba_not_de"])
de_change_uniform = de_change_uniform.join(adata.var, how="inner")
de_change_uniform.head()
```

Output:

```text
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
                proba_de  proba_not_de  bayes_factor    scale1    scale2  \
index
WBGene00007286    0.9998        0.0002      8.516543  0.001002  0.000007
WBGene00008310    0.9994        0.0006      7.417564  0.000204  0.000006
WBGene00017125    0.9994        0.0006      7.417564  0.000037  0.000370
WBGene00020726    0.9994        0.0006      7.417564  0.000313  0.000010
WBGene00007000    0.9994        0.0006      7.417564  0.000055  0.000425

                pseudocounts  delta  lfc_mean  lfc_median   lfc_std  ...  \
index                                                                ...
WBGene00007286  2.665521e-07   0.25  6.883350    6.960266  1.748151  ...
WBGene00008310  2.665521e-07   0.25  5.039034    5.205226  1.281817  ...
WBGene00017125  2.665521e-07   0.25 -3.354537   -3.394108  0.745541  ...
WBGene00020726  2.665521e-07   0.25  5.397151    5.370596  1.313511  ...
WBGene00007000  2.665521e-07   0.25 -2.951648   -2.972847  0.841506  ...

                log10_pscore         gene_id  gene_name  \
index
WBGene00007286     -3.698796  WBGene00007286   C04A11.2
WBGene00008310     -3.221675  WBGene00008310   C54E10.6
WBGene00017125     -3.221675  WBGene00017125    acdh-12
WBGene00020726     -3.221675  WBGene00020726    T23C6.4
WBGene00007000     -3.221675  WBGene00007000     tufm-1

                                                 gene_description  \
index
WBGene00007286  Is enriched in dopaminergic neurons based on t...
WBGene00008310  Is enriched in muscle cell and nervous system ...
WBGene00017125  Is an ortholog of human ACADVL (acyl-CoA dehyd...
[output shortened]
```

```python
de_change_importance = model.differential_expression(
    idx1=cell_idx1,  # we use the same cells as chosen before
    idx2=cell_idx2,
    weights="importance",
    filter_outlier_cells=True,
    batch_correction=True,
    mode="change",
)

# manipulate the DE results for plotting
de_change_importance["log10_pscore"] = np.log10(de_change_importance["proba_not_de"])
de_change_importance = de_change_importance.join(adata.var, how="inner")
```

Output:

```text
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
/usr/local/lib/python3.13/site-packages/pandas/core/arraylike.py:402: RuntimeWarning: divide by zero encountered in log10
```

```python
de_comp = pd.concat(
    [
        de_change_importance.assign(flavor="importance"),
        de_change_uniform.assign(flavor="uniform"),
    ]
)
de_comp["gene_type"] = "Other"
de_comp.loc[lambda x: x["gene_name"].str.contains("rpl-"), "gene_type"] = "RPL"
de_comp.loc[lambda x: x["gene_name"].str.contains("ceh-"), "gene_type"] = "CEH"
de_comp.loc[lambda x: x["gene_name"].str.contains("flp-"), "gene_type"] = "FPL"

(
    p9.ggplot(de_comp, p9.aes("lfc_mean", "-log10_pscore", color="gene_type"))
    + p9.geom_point(
        de_comp.query("gene_type == 'Other'"), alpha=0.5
    )  # Plot other genes with transparence
    + p9.geom_point(de_comp.query("gene_type != 'Other'"))
    + p9.labs(x="LFC mean", y="Significance score (higher is more significant)")
    + p9.facet_wrap("flavor")
)
```

Output:

```text
[figure]
```

Contrary to the `uniform` flavor, the `importance` flavor returns sharper posterior probability scores (posterior probability near 0 or 1, respectively in case of equal expression or differential expression).

### Heatmap of top expressed genes

Now we perform DE between each cell type vs all other cells and make a heatmap of the result.

```python
# here we do a 1-vs-all DE test, which compares each cell type with all others
# this returns the concatenation of all 1vsall results, contained in a DataFrame
change_per_cluster_de = model.differential_expression(groupby="cell_type", mode="change")
```

Output:

```text
DE...:   0%|          | 0/37 [00:00<?, ?it/s]
```

We focus on cell-types with at least 500 cells, and which have annotations to facilitate heatmap visualization

```python
cell_types = (
    adata.obs["cell_type"]
    .value_counts()
    # .loc[lambda x: (x >= 500) & (x.index != "nan")]
    .loc[lambda x: x.index != "nan"]
    .to_frame("n_cells")
)
cell_types.loc[:, "associated_test"] = cell_types.index.astype(str) + " vs Rest"
```

```python
# This cell extracts list of top 5 upregulated genes for every cell-type
marker_genes = (
    change_per_cluster_de.reset_index()
    .loc[lambda x: x.comparison.isin(cell_types.associated_test.values)]
    .groupby("comparison")
    .apply(
        lambda x: x.sort_values("lfc_mean", ascending=False).iloc[:5]
    )  # Select top 5 DE genes per comparison
    .reset_index(drop=True)["index"]
    .unique()
)
```

```python
adata_log = adata[adata.obs.cell_type.isin(cell_types.index.values)].copy()
sc.pp.normalize_total(adata_log)
sc.pp.log1p(adata_log)
sc.pl.dotplot(adata_log, marker_genes, groupby="cell_type")
```

Output:

```text
[figure]
```
