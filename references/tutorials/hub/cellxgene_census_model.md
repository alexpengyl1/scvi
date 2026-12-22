<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/hub/cellxgene_census_model.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/hub/cellxgene_census_model.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Use pretrained models of scVI-hub for CELLxGENE

This notebook was contributed by Can Ergen and Martin Kim.

Original article:
`Scvi-hub: an actionable repository for model-driven single cell analysis`

https://www.biorxiv.org/content/10.1101/2024.03.01.582887

The anndata object we're using here is a subset of the full CELLxGENE census data. Use: s3://cellxgene-contrib-public/models/scvi/2024-02-12/mus_musculus/adata_minified.h5ad

**Steps performed**:

1. Loading the minified data from AWS
2. Setting up minified model with minified data
3. Visualize the latent space
4. Perform differential expression and visualize with interactive volcano plot and heatmap using Plotly

This notebook was designed to be run in Google Colab.

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
!pip install --quiet cellxgene-census
!pip install --quiet pybiomart
from scvi_colab import install

install()
```

```python
import os
import tempfile

import botocore
import cellxgene_census
import numpy as np
import plotnine as p9
import scanpy as sc
import scvi
import seaborn as sns
import torch
from scvi.hub import HubModel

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

We download a toy example here (all cells from the spinal cord). To download the full census use backup_url: https://cellxgene-contrib-public.s3.amazonaws.com/models/scvi/2024-02-12/homo_sapiens/adata_minified.h5ad. Expect that the download of the full census takes ~30 minutes with a high bandwidth internet connection.

We share models for mouse at https://cellxgene-contrib-public.s3.amazonaws.com/models/scvi/2024-02-12/mus_musculus (same folder structure).

```python
adata_path = os.path.join(save_dir.name, "adata-spinal-cord-minified.h5ad")

adata = sc.read(
    adata_path,
    backup_url="https://cellxgene-contrib-public.s3.amazonaws.com/models/scvi/2024-02-12/homo_sapiens/adata-spinal-cord-minified.h5ad",
)

model = HubModel.pull_from_s3(
    s3_bucket="cellxgene-contrib-public",
    s3_path="models/scvi/2024-02-12/homo_sapiens/modelhub",
    pull_anndata=False,
    config=botocore.config.Config(signature_version=botocore.UNSIGNED),
)

adata, model
```

Output:

```text
/tmp/ipykernel_382/1133124876.py:3: FutureWarning: Import from `scanpy.io` instead
Downloading file 'adata-spinal-cord-minified.h5ad' from 'https://cellxgene-contrib-public.s3.amazonaws.com/models/scvi/2024-02-12/homo_sapiens/adata-spinal-cord-minified.h5ad' to '/tmp/tmpvpi0z3aa'.

  0%|                                              | 0.00/47.2M [00:00<?, ?B/s]
HubModel with:
local_dir: /tmp/tmpe6r7qpx2
model loaded? No
adata loaded? No
large_training_adata loaded? No
metadata:
HubMetadata(scvi_version='1.0.4', anndata_version='0.8.0', model_cls_name='SCVI', training_data_url=None, model_parent_module='scvi.model')
model_card:

-------------------------------------------------------------------------------------------------------------------

license: cc-by-4.0

library_name: scvi-tools

tags:

 • biology
 • genomics
 • single-cell
 • model_cls_name:SCVI
 • scvi_version:1.0.4
 • anndata_version:0.8.0

-------------------------------------------------------------------------------------------------------------------

[output shortened]
```

## Setup minified model

Census was trained on all primary cells. We don't encode covariates so inference and generating latent codes works without retraining on these batches. We have to subset to all training batches.
The setup will be optimized in a future version of scvi-tools.

```python
del adata.uns["_scvi_adata_minify_type"]
model.load_model(adata=adata[adata.obs["is_primary_data"]].copy())
census_model = model.model
```

Output:

```text
INFO     Loading model...

INFO     File /tmp/tmpe6r7qpx2/model.pt already downloaded
```

```python
census_model_all = scvi.model.SCVI.load_query_data(adata, census_model)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/data/fields/_dataframe_field.py:233: UserWarning: Category 6006 in adata.obs['_scvi_batch'] has fewer than 3 cells. Models may not train properly.
```

For spinal cord less than a half of cells is labeled as primary cells, while the other cells are duplicated from this dataset. census_model_all contains all cells while census_model only contains primary cells.

```python
adata.obs["is_primary_data"].value_counts()
```

Output:

```text
is_primary_data
False    67707
True     49756
Name: count, dtype: int64
```

```python
census_model.adata, census_model_all.adata
```

Output:

```text
(AnnData object with n_obs × n_vars = 49756 × 8000
     obs: 'soma_joinid', 'dataset_id', 'assay', 'assay_ontology_term_id', 'cell_type', 'cell_type_ontology_term_id', 'development_stage', 'development_stage_ontology_term_id', 'disease', 'disease_ontology_term_id', 'donor_id', 'is_primary_data', 'self_reported_ethnicity', 'self_reported_ethnicity_ontology_term_id', 'sex', 'sex_ontology_term_id', 'suspension_type', 'tissue', 'tissue_ontology_term_id', 'tissue_general', 'tissue_general_ontology_term_id', 'raw_sum', 'nnz', 'raw_mean_nnz', 'raw_variance_nnz', 'n_measured_vars', 'batch', '_scvi_batch', '_scvi_labels', '_scvi_observed_lib_size'
     var: 'soma_joinid', 'feature_name', 'feature_length', 'nnz', 'n_measured_obs'
     uns: '_scvi_manager_uuid', '_scvi_uuid'
     obsm: '_scvi_latent_qzm', '_scvi_latent_qzv'
     layers: None (.X),
 AnnData object with n_obs × n_vars = 117463 × 8000
     obs: 'soma_joinid', 'dataset_id', 'assay', 'assay_ontology_term_id', 'cell_type', 'cell_type_ontology_term_id', 'development_stage', 'development_stage_ontology_term_id', 'disease', 'disease_ontology_term_id', 'donor_id', 'is_primary_data', 'self_reported_ethnicity', 'self_reported_ethnicity_ontology_term_id', 'sex', 'sex_ontology_term_id', 'suspension_type', 'tissue', 'tissue_ontology_term_id', 'tissue_general', 'tissue_general_ontology_term_id', 'raw_sum', 'nnz', 'raw_mean_nnz', 'raw_variance_nnz', 'n_measured_vars', 'batch', '_scvi_batch', '_scvi_labels', '_scvi_observed_lib_size'
     var: 'soma_joinid', 'feature_name', 'feature_length', 'nnz', 'n_measured_obs'
     uns: '_scvi_manager_uuid', '_scvi_uuid'
     obsm: '_scvi_latent_qzm', '_scvi_latent_qzv'
     layers: None (.X))
```

By default scvi-tools loads models as not minified. We set up the model here with minified data, so we minify the model using the respective obsm fields.

```python
census_model.minify_adata(
    use_latent_qzm_key="_scvi_latent_qzm", use_latent_qzv_key="_scvi_latent_qzv"
)
```

Output:

```text
INFO     Input AnnData not setup with scvi-tools. attempting to transfer AnnData setup

INFO     Generating sequential column names

INFO     Generating sequential column names
```

### Get the latent space and compute UMAP

```python
sc.pp.neighbors(census_model.adata, n_neighbors=20, use_rep="_scvi_latent_qzm")
sc.tl.umap(census_model.adata)
sc.pl.umap(census_model.adata, color=["tissue", "cell_type", "assay", "disease"], ncols=1)
```

Output:

```text
/tmp/ipykernel_382/355043403.py:1: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.

[figure]
```

## Performing Differential Expression in scVI

While we only have access to the minified data, we can still perform downstream analysis using the generative part of the model.

Differential expression (DE) analysis is used to quantify the differences in gene expression across subpopulations of genes.
If we have two sets of cells $A$ and $B$, a DE test is typically used to predict two things for each gene:

1. Whether the gene's expression levels are significantly different in the A and B sets of cells.
2. An effect size that quantifies the strength of the differential expression.

Once trained, scVI can natively perform both of these tasks.
Additionally, its differential expression module can account for batch effects and filter DE genes expected to be of little relevance.

### Selecting cell subpopulations to compare

```python
# let's take a look at abundances of different cell types
print(
    census_model.adata.obs["cell_type"].value_counts(),
    "\n\n\n\n",
    census_model.adata.obs["tissue"].value_counts(),
)
```

Output:

```text
cell_type
oligodendrocyte                                        20708
neuron                                                  7831
astrocyte                                               4449
oligodendrocyte precursor cell                          3191
microglial cell                                         1864
GABAergic neuron                                        1790
central nervous system macrophage                       1777
erythroid lineage cell                                  1684
capillary endothelial cell                               915
mural cell                                               879
neutrophil                                               708
erythroid progenitor cell                                606
glutamatergic neuron                                     576
leukocyte                                                542
endothelial cell of artery                               330
endothelial cell                                         247
mesenchymal stem cell                                    238
cerebellar granule cell                                  236
macrophage                                               159
ependymal cell                                           147
professional antigen presenting cell                     140
vascular associated smooth muscle cell                   125
cord blood hematopoietic stem cell                        87
pericyte                                                  78
differentiation-committed oligodendrocyte precursor       75
fibroblast                                                69
monocyte                                                  54
dendritic cell                                            52
B cell                                                    35
[output shortened]
```

scVI provides several options to identify the two populations of interest.

```python
cell_type = "oligodendrocyte"
tissue1 = "spinal cord"
cell_idx1 = np.logical_and(
    census_model.adata.obs["cell_type"] == cell_type,
    census_model.adata.obs["tissue"] == tissue1,
)
print(sum(cell_idx1), "cells from tissue", tissue1)

tissue2 = "cervical spinal cord white matter"
cell_idx2 = np.logical_and(
    census_model.adata.obs["cell_type"] == cell_type,
    census_model.adata.obs["tissue"] == tissue2,
)
print(sum(cell_idx2), "cells of type", tissue2)

# or equivalently, provide a string of the form "my_celltype_column == 'desired_celltype'"
# cell_idx1 = "cell_type == 'Ciliated_non_amphid_neuron'"
# cell_idx2 = "cell_type == 'Intestine'"
```

Output:

```text
11547 cells from tissue spinal cord
9161 cells of type cervical spinal cord white matter
```

### Running DE analyses

A simple DE analysis can then be performed using the following command

```python
de_change = census_model.differential_expression(
    idx1=cell_idx1, idx2=cell_idx2, all_stats=False, mode="change"
)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/model/base/_rnamixin.py:537: UserWarning: Count statistics make no sense for minified model. Consider disabling all_stats.

DE...:   0%|          | 0/1 [00:00<?, ?it/s]
```

This method returns a pandas DataFrame, where each row corresponds to a gene.
The most important columns of this dataframe are the following.
**proba_de**, which captures the posterior probability of $M_{2, g}$ that the gene is differentially expressed. Values close to one indicate that the gene is DE;
**lfc_mean** and **lfc_median**, respectively denoting the mean and the median of the posterior distribution of $\beta_g$. Positive values of the LFC signify that the gene is upregulated in `idx1`;
**is_de_fdr_0.05** is `True` when the gene is tagged DE after FDR correction at target level $\alpha=0.05$. The target level can be adjusted by specifying `fdr_target` in the `differential_expression` method.

### Volcano plot with p-values

```python
de_change["log10_pscore"] = np.log10(de_change["proba_not_de"] + 1e-6)
de_change = de_change.join(census_model.adata.var, how="inner")
de_change = de_change.loc[np.max(de_change[["scale1", "scale2"]], axis=1) > 1e-4]
de_change["feature_id"] = de_change.index
de_change.index = de_change["feature_name"]
de_change.head(20)
```

Output:

```text
               proba_de  proba_not_de  bayes_factor    scale1        scale2  \
feature_name
SOX2                1.0           0.0     18.420681  0.000003  1.134236e-04
SOX2-OT             1.0           0.0     18.420681  0.004391  7.189553e-07
STX16               1.0           0.0     18.420681  0.000154  6.498519e-05
IQCJ-SCHIP1         1.0           0.0     18.420681  0.000002  6.494825e-04
RWDD3               1.0           0.0     18.420681  0.000103  9.013797e-06
CTD-2015H6.3        1.0           0.0     18.420681  0.000570  5.856180e-05
PANTR1              1.0           0.0     18.420681  0.000211  5.572800e-06
MAGI2-AS3           1.0           0.0     18.420681  0.000446  2.465615e-07
ZNRD1ASP            1.0           0.0     18.420681  0.000163  1.123639e-05
MIR100HG            1.0           0.0     18.420681  0.002160  2.152191e-05
MT-RNR1             1.0           0.0     18.420681  0.000183  1.170589e-07
MT-RNR2             1.0           0.0     18.420681  0.001082  3.473199e-07
RPS10               1.0           0.0     18.420681  0.000156  5.741546e-06
MRPL45P2            1.0           0.0     18.420681  0.000124  1.815674e-07
AC079610.1          1.0           0.0     18.420681  0.000143  1.560369e-06
FAHD2CP             1.0           0.0     18.420681  0.000206  9.075794e-08
RP11-13A2.5         1.0           0.0     18.420681  0.000215  4.373114e-07
RP11-326E22.2       1.0           0.0     18.420681  0.000203  5.617816e-07
RPL17               1.0           0.0     18.420681  0.000176  5.756230e-06
RPL32P3             1.0           0.0     18.420681  0.000170  1.114423e-07

               pseudocounts  delta   lfc_mean  lfc_median   lfc_std  \
feature_name
SOX2           5.445409e-08   0.25  -5.054113   -5.044994  0.501231
SOX2-OT        5.445409e-08   0.25  12.812697   12.828041  0.838063
STX16          5.445409e-08   0.25   1.271753    1.255208  0.319273
IQCJ-SCHIP1    5.445409e-08   0.25  -8.606106   -8.551805  1.081577
RWDD3          5.445409e-08   0.25   3.540983    3.553060  0.340478
[output shortened]
```

```python
gene_annotations = sc.queries.biomart_annotations(
    org="hsapiens",
    attrs=["ensembl_gene_id", "gene_biotype"],
)
```

```python
gene_annotations.index = gene_annotations["ensembl_gene_id"]
gene_annotation_dict = gene_annotations["gene_biotype"].to_dict()
de_change["Biotype"] = [
    gene_annotation_dict.pop(i, "Unannotated") for i in de_change["feature_id"]
]
de_change["Biotype"].value_counts()
```

Output:

```text
Biotype
protein_coding                        816
lncRNA                                 69
transcribed_unprocessed_pseudogene      7
Unannotated                             4
Mt_rRNA                                 2
transcribed_unitary_pseudogene          1
Name: count, dtype: int64
```

```python
(
    p9.ggplot(de_change, p9.aes("lfc_mean", "-log10_pscore", color="Biotype"))
    + p9.geom_point(
        de_change.query("Biotype == 'protein_coding'"), alpha=0.5
    )  # Plot other genes with transparence
    + p9.xlim(-10, 10)  # Set x limits
    + p9.ylim(0, 7)  # Set y limits
    + p9.geom_point(de_change.query("Biotype != 'protein_coding'"))
    + p9.labs(x="LFC mean", y="Significance score (higher is more significant)")
)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/plotnine/layer.py:374: PlotnineWarning: geom_point : Removed 13 rows containing missing values.

[figure]
```

```python
upregulated_genes = de_change.loc[
    de_change["lfc_median"] > 0, ["feature_id", "feature_name"]
].head(4)
```

Display generated counts from scVI model

```python
# store the denoised expression of each gene in .obs so it can be plotted by name
normalized_expression = census_model.get_normalized_expression(
    gene_list=list(upregulated_genes["feature_id"]), n_samples=10
)
for feature_id, feature_name in zip(
    upregulated_genes["feature_id"], upregulated_genes["feature_name"], strict=True
):
    census_model.adata.obs[feature_name] = normalized_expression[feature_id].to_numpy()
sc.pl.umap(
    census_model.adata,
    color=list(upregulated_genes["feature_name"]),
    cmap="viridis",
)
```

Output:

```text
[figure]
```

## Performing differential expression and yield expression from census

Now we perform DE between each cell type vs all other cells and make a dotplot of the result.

### Performing differential expression

```python
# here we do a 1-vs-all DE test, which compares each cell type with all others
# this returns the concatenation of all 1 vs all results, contained in a DataFrame
change_per_cluster_de = census_model.differential_expression(
    adata=census_model.adata[census_model.adata.obs["assay"] == "10x 3' v3"],
    groupby="cell_type",
    all_stats=False,
    mode="change",
)
```

Output:

```text
INFO     Received view of anndata, making copy.

INFO     Input AnnData not setup with scvi-tools. attempting to transfer AnnData setup

/usr/local/lib/python3.13/site-packages/scvi/model/base/_rnamixin.py:537: UserWarning: Count statistics make no sense for minified model. Consider disabling all_stats.

DE...:   0%|          | 0/21 [00:00<?, ?it/s]
```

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
change_per_cluster_de = change_per_cluster_de.join(census_model.adata.var, how="inner")
change_per_cluster_de = change_per_cluster_de[
    change_per_cluster_de[["scale1", "scale2"]].max(axis=1) > 1e-4
]
change_per_cluster_de.head(20)
```

Output:

```text
                 proba_de  proba_not_de  bayes_factor    scale1    scale2  \
feature_id
ENSG00000287544    0.9852        0.0148      4.198217  0.000315  0.000013
ENSG00000204929    0.9852        0.0148      4.198217  0.000935  0.000113
ENSG00000151322    0.9828        0.0172      4.045496  0.015345  0.004521
ENSG00000080493    0.9806        0.0194      3.922891  0.003834  0.000304
ENSG00000236790    0.9798        0.0202      3.881665  0.002117  0.000139
ENSG00000233639    0.9794        0.0206      3.861649  0.000869  0.000143
ENSG00000288560    0.9782        0.0218      3.803804  0.000164  0.000023
ENSG00000261404    0.9780        0.0220      3.794467  0.000546  0.000156
ENSG00000145476    0.9740        0.0260      3.623314  0.000222  0.000098
ENSG00000287292    0.9734        0.0266      3.599884  0.001757  0.000182
ENSG00000091138    0.9732        0.0268      3.592187  0.000005  0.000298
ENSG00000273118    0.9726        0.0274      3.569430  0.000378  0.000087
ENSG00000234377    0.9702        0.0298      3.482994  0.006508  0.000448
ENSG00000083067    0.9686        0.0314      3.429044  0.016181  0.001911
ENSG00000287158    0.9650        0.0350      3.316780  0.000195  0.000015
ENSG00000164089    0.9650        0.0350      3.316780  0.001621  0.000120
ENSG00000116117    0.9622        0.0378      3.236913  0.004131  0.001084
ENSG00000231304    0.9612        0.0388      3.209762  0.000431  0.000079
ENSG00000198963    0.9586        0.0414      3.142193  0.001042  0.000127
ENSG00000115380    0.9582        0.0418      3.132160  0.001480  0.000128

                 pseudocounts  delta   lfc_mean  lfc_median   lfc_std  ...  \
feature_id                                                             ...
ENSG00000287544  3.282595e-07   0.25   9.740479    8.178198  4.598839  ...
ENSG00000204929  3.282595e-07   0.25   4.648843    4.424880  2.397946  ...
ENSG00000151322  3.282595e-07   0.25   2.463856    1.636012  1.891304  ...
ENSG00000080493  3.282595e-07   0.25   6.000161    6.913113  2.520949  ...
ENSG00000236790  3.282595e-07   0.25   6.793385    7.522885  2.634558  ...
[output shortened]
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
    .reset_index(drop=True)[["feature_name", "soma_joinid"]]
    .drop_duplicates()
)
```

### Download raw counts for these genes from CELLxGENE census

We can download the raw expression only for cells and genes of interest from CELLxGENE census. This drastically improves runtime. It is important to use the same census version used for training the model

```python
census = cellxgene_census.open_soma(census_version="2023-12-15")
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
    .reset_index(drop=True)[["feature_name", "soma_joinid"]]
    .drop_duplicates()
)
```

```python
adata = cellxgene_census.get_anndata(
    census=census,
    organism="Homo sapiens",
    var_coords=marker_genes["soma_joinid"].to_list(),
    obs_coords=census_model.adata.obs.loc[
        census_model.adata.obs["assay"] == "10x 3' v3", "soma_joinid"
    ].to_list(),
    column_names={
        "obs": [
            "soma_joinid",
            "dataset_id",
            "assay",
            "cell_type",
            "disease",
            "donor_id",
            "sex",
            "suspension_type",
            "tissue",
            "raw_sum",
            "nnz",
            "raw_mean_nnz",
            "raw_variance_nnz",
            "n_measured_vars",
        ]
    },
)
```

Output:

```text
/tmp/ipykernel_382/1573711683.py:1: FutureWarning: The argument `column_names` is deprecated and will be removed in a future release. Please use `obs_column_names` and `var_column_names` instead.

/usr/local/lib/python3.13/functools.py:934: ImplicitModificationWarning: Transforming to str index.
```

#### Confirm results of downloading cells and dotplot

Check that census download yields the same cells

```python
adata.var.index = adata.var["feature_id"]
```

```python
np.all(
    adata.obs["dataset_id"].values
    == census_model.adata.obs.loc[census_model.adata.obs["assay"] == "10x 3' v3", "dataset_id"]
)
```

Output:

```text
np.True_
```

```python
adata_log = adata[adata.obs.cell_type.isin(cell_types.index.values)].copy()
sc.pp.normalize_total(adata_log)
sc.pp.log1p(adata_log)
sc.pl.dotplot(
    adata_log,
    marker_genes["feature_name"].to_list(),
    groupby="cell_type",
    gene_symbols="feature_name",
    standard_scale="var",
)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scverse_misc/_deprecated/__init__.py:117: UserWarning: Some cells have zero counts

[figure]
```
