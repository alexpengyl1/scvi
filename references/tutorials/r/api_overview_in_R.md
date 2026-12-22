<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/r/api_overview_in_R.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/r/api_overview_in_R.ipynb -->
<!-- last run with scvi-tools: not shown on the page; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Introduction to scvi-tools in R

In this introductory tutorial, we go through the different steps of an scvi-tools workflow. It is the R version of [this](https://docs.scvi-tools.org/en/latest/tutorials/notebooks/quick_start/api_overview.html) python tutorial.

While we focus on scVI in this tutorial, the API is consistent across all models.

```r
library(reticulate)
library(anndataR)
library(ggplot2)
library(IRdisplay)
```

Before we use reticulate, we will need to point it to the correct conda env we use for the analysis

```r
use_condaenv("base", required = TRUE)
```

## Import Python libraries with reticulate

```r
sc <- import('scanpy', convert = FALSE)
scvi <- import("scvi", convert = FALSE)
```

Output:

```text
<contextlib.ExitStack object at 0x7f8661192910>
```

```r
scvi$`__version__`
```

Output:

```text
'1.4.0.post1'
```

```r
scvi$settings$seed=42L
```

Load a subsampled version of the heart cell atlas dataset directly from scvi, like the python tutorial:

```r
adata = scvi$data$heart_cell_atlas_subsampled()
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 18641 × 26662
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender', 'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region', 'sample', 'scrublet_score', 'source', 'type', 'version', 'cell_states', 'Used'
    var: 'gene_ids-Harvard-Nuclei', 'feature_types-Harvard-Nuclei', 'gene_ids-Sanger-Nuclei', 'feature_types-Sanger-Nuclei', 'gene_ids-Sanger-Cells', 'feature_types-Sanger-Cells', 'gene_ids-Sanger-CD45', 'feature_types-Sanger-CD45', 'n_counts'
    uns: 'cell_type_colors'
```

Apply scanpy preprocessing functions directly:

```r
sc$pp$filter_genes(adata, min_counts=3L)
sc$pp$filter_cells(adata, min_genes = 200L)
adata$layers["counts"] = adata$X$copy()  # preserve counts
sc$pp$normalize_total(adata, target_sum = 1e4)
sc$pp$log1p(adata)
adata$raw = adata  # freeze the state in `.raw`
```

Output:

```text
None
None
None
None
```

Select highly variable genes

```r
sc$pp$highly_variable_genes(
    adata,
    n_top_genes=r_to_py(1200),
    subset=TRUE,
    layer="counts",
    flavor="seurat_v3",
    batch_key="cell_source",
)
```

Output:

```text
None
```

```r
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 18641 × 1200
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender', 'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region', 'sample', 'scrublet_score', 'source', 'type', 'version', 'cell_states', 'Used'
    var: 'gene_ids-Harvard-Nuclei', 'feature_types-Harvard-Nuclei', 'gene_ids-Sanger-Nuclei', 'feature_types-Sanger-Nuclei', 'gene_ids-Sanger-Cells', 'feature_types-Sanger-Cells', 'gene_ids-Sanger-CD45', 'feature_types-Sanger-CD45', 'n_counts', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm', 'highly_variable_nbatches'
    uns: 'cell_type_colors', 'log1p', 'hvg'
    layers: 'counts'
```

## Creating and training a model

```r
# run setup_anndata
scvi$model$SCVI$setup_anndata(adata,
                            layer="counts",
                            categorical_covariate_keys=c("cell_source", "donor"),
                            continuous_covariate_keys=c("percent_mito", "percent_ribo")
                             )
```

Output:

```text
None
```

```r
# create the model
model = scvi$model$SCVI(adata)
model
```

```r
# train the model
model$train(max_epochs = 400L)
```

Output:

```text
None
```

```r
str(py_to_r(model$registry))
```

Output:

```text
List of 6
 $ scvi_version     : chr "1.4.0.post1"
 $ model_name       : chr "SCVI"
 $ setup_args       :List of 6
  ..$ layer                     : chr "counts"
  ..$ batch_key                 : NULL
  ..$ labels_key                : NULL
  ..$ size_factor_key           : NULL
  ..$ categorical_covariate_keys: chr [1:2] "cell_source" "donor"
  ..$ continuous_covariate_keys : chr [1:2] "percent_mito" "percent_ribo"
 $ field_registries :defaultdict(<class 'dict'>, {'X': {'data_registry': {'attr_name': 'layers', 'attr_key': 'counts'}, 'state_registry': {'n_obs': 18641, 'n_vars': 1200, 'column_names': array(['ISG15', 'TNFRSF18', 'VWA1', ..., 'ITGB2', 'S100B', 'MT-ND4'],
      dtype=object)}, 'summary_stats': {'n_vars': 1200, 'n_cells': 18641}}, 'batch': {'data_registry': {'attr_name': 'obs', 'attr_key': '_scvi_batch'}, 'state_registry': {'categorical_mapping': array([0]), 'original_key': '_scvi_batch'}, 'summary_stats': {'n_batch': 1}}, 'labels': {'data_registry': {'attr_name': 'obs', 'attr_key': '_scvi_labels'}, 'state_registry': {'categorical_mapping': array([0]), 'original_key': '_scvi_labels'}, 'summary_stats': {'n_labels': 1}}, 'size_factor': {'data_registry': {}, 'state_registry': {}, 'summary_stats': {}}, 'extra_categorical_covs': {'data_registry': {'attr_name': 'obsm', 'attr_key': '_scvi_extra_categorical_covs'}, 'state_registry': {'mappings': {'cell_source': array(['Harvard-Nuclei', 'Sanger-CD45', 'Sanger-Cells', 'Sanger-Nuclei'],
      dtype=object), 'donor': array(['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D11', 'H2', 'H3', 'H4',
       'H5', 'H6', 'H7'], dtype=object)}, 'field_keys': ['cell_source', 'donor'], 'n_cats_per_key': [4, 14]}, 'summary_stats': {'n_extra_categorical_covs': 2}}, 'extra_continuous_covs': {'data_registry': {'attr_name': 'obsm', 'attr_key': '_scvi_extra_continuous_covs'}, 'state_registry': {'columns': array(['percent_mito', 'percent_ribo'], dtype=object)}, 'summary_stats': {'n_extra_continuous_covs': 2}}})
 $ setup_method_name: chr "setup_anndata"
 $ _scvi_uuid       : chr "2bb1a520-9757-49c0-a818-ba50ae4761a9"
```

## Show trainning curves

```r
elbo_train <- py_to_r(model$history[['elbo_train']])
elbo_train$epoch = as.numeric(row.names(elbo_train))
elbo_train$elbo_train <- as.numeric(unlist(elbo_train$elbo_train))
```

```r
head(elbo_train)
```

Output:

```text
  elbo_train epoch
0 399.2092   0
1 343.5973   1
2 336.7948   2
3 333.0187   3
4 329.7122   4
5 327.3822   5
```

```r
ggplot(elbo_train, aes(x = epoch, y = elbo_train)) +
  geom_line(color = "steelblue") +
  labs(title = "Negative ELBO over training epochs")
```

Output:

```text
[figure]
```

## Saving and loading

```r
model_dir = file.path(getwd(), "scvi_model")
model$save(model_dir, overwrite=TRUE)
```

Output:

```text
None
```

```r
model = scvi$model$SCVI$load(model_dir, adata=adata)
model
```

## Obtaining model outputs

```r
SCVI_LATENT_KEY = "X_scVI"

latent = model$get_latent_representation()
adata$obsm[SCVI_LATENT_KEY] = latent
latent$shape
```

Output:

```text
(18641, 10)
```

```r
adata_subset = adata[adata$obs$cell_type == "Fibroblast"]
latent_subset = model$get_latent_representation(adata_subset)
latent_subset$shape
```

Output:

```text
(2446, 10)
```

```r
denoised = py_to_r(model$get_normalized_expression(adata_subset, library_size=1e4))
denoised[c(1:6),c(1:6)]
```

Output:

```text
                                   ISG15     TNFRSF18     VWA1      HES5
GTCAAGTCATGCCACG-1-HCAHeart7702879 0.7888508 0.0119431289 1.1120404 0.018676627
GAGTCATTCTCCGTGT-1-HCAHeart8287128 4.9257708 0.0007238826 2.9720101 0.010875043
CCTCTGATCGTGACAT-1-HCAHeart7702881 1.2384006 0.1348758042 1.2358764 0.005328822
CGCCATTCATCATCTT-1-H0035_apex      0.1494295 0.0366671458 3.6661482 0.002467821
TCGTAGAGTAGGACTG-1-H0015_septum    0.4851573 0.0979742408 0.3467574 0.094333917
AAGTCTGCACCGATAT-1-HCAHeart7833854 1.8448507 0.1164853349 3.3415871 0.002791890
                                   SPSB1     ANGPTL7
GTCAAGTCATGCCACG-1-HCAHeart7702879  4.860909 0.07145255
GAGTCATTCTCCGTGT-1-HCAHeart8287128 23.505468 0.05364634
CCTCTGATCGTGACAT-1-HCAHeart7702881  2.995464 0.21579888
CGCCATTCATCATCTT-1-H0035_apex       4.662594 0.23152569
TCGTAGAGTAGGACTG-1-H0015_septum    10.356930 0.28906620
AAGTCTGCACCGATAT-1-HCAHeart7833854  7.842077 0.82429951
```

```r
SCVI_NORMALIZED_KEY = "scvi_normalized"

adata$layers[SCVI_NORMALIZED_KEY] = model$get_normalized_expression(library_size=10e4)
```

## Visualization without batch correction

```r
# run PCA then generate UMAP plots
sc$tl$pca(adata)
```

Output:

```text
None
```

```r
sc$pp$neighbors(adata, n_pcs=30L, n_neighbors=20L) #note for the usage of "L" for integer
```

Output:

```text
None
```

```r
sc$tl$umap(adata, min_dist=0.3)
```

Output:

```text
None
```

```r
fig1 = sc$pl$umap(
    adata,
    color="cell_type",
    frameon=FALSE,
    return_fig=TRUE,
    show = FALSE
)
#We will use the saved file in order to plot in R notebook (might not directly render from the scanpy umap function)
fig1$savefig("pca_cell_type.png", bbox_inches="tight")
display_png(file = "pca_cell_type.png", width = 800, height = 600)
```

Output:

```text
None
[figure]
```

```r
fig2 = sc$pl$umap(
    adata,
    color=c("donor", "cell_source"),
    ncols=2L,
    frameon=FALSE,
    return_fig=TRUE,
    show = FALSE
)
fig2$savefig("pca_donor_source.png", bbox_inches="tight")
display_png(file = "pca_donor_source.png", width = 1400, height = 1200)
```

Output:

```text
None
[figure]
```

## Visualization with batch correction (scVI)

```r
# use scVI latent space for UMAP generation
sc$pp$neighbors(adata, use_rep=SCVI_LATENT_KEY)
sc$tl$umap(adata, min_dist=0.3)
```

Output:

```text
None
None
```

```r
fig3 = sc$pl$umap(
    adata,
    color="cell_type",
    frameon=FALSE,
    return_fig=TRUE,
    show = FALSE
)
fig3$savefig("scvi_cell_type.png", bbox_inches="tight")
display_png(file = "scvi_cell_type.png", width = 800, height = 600)
```

Output:

```text
None
[figure]
```

```r
fig4 = sc$pl$umap(
    adata,
    color=c("donor", "cell_source"),
    ncols=2L,
    frameon=FALSE,
    return_fig=TRUE,
    show = FALSE
)
fig4$savefig("scvi_donor_source.png", bbox_inches="tight")
display_png(file = "scvi_donor_source.png", width = 1400, height = 1200)
```

Output:

```text
None
[figure]
```

## Clustering on the scVI latent space

```r
# neighbors were already computed using scVI
SCVI_CLUSTERS_KEY = "leiden_scVI"
sc$tl$leiden(adata, key_added=SCVI_CLUSTERS_KEY, resolution=0.5)
```

Output:

```text
None
```

```r
fig5 = sc$pl$umap(
    adata,
    color=SCVI_CLUSTERS_KEY,
    frameon=FALSE,
    return_fig=TRUE,
    show = FALSE
)
fig5$savefig("scvi_leiden_cluster.png", bbox_inches="tight")
display_png(file = "scvi_leiden_cluster.png", width = 800, height = 600)
```

Output:

```text
None
[figure]
```

## Differential expression

```r
de_df = py_to_r(model$differential_expression(
    groupby="cell_type", group1="Endothelial", group2="Fibroblast"
))
head(de_df)
```

Output:

```text
       proba_m1 proba_m2 bayes_factor scale1      scale2       raw_mean1
EGFL7  0.9980   0.0020   6.212601     0.008562270 3.754362e-04 2.3767791
VWF    0.9976   0.0024   6.029880     0.016483497 6.488101e-04 5.0725632
PECAM1 0.9974   0.0026   5.949637     0.005570970 5.923296e-04 2.0659840
SOX17  0.9956   0.0044   5.421739     0.001486544 2.656643e-05 0.7843711
STC1   0.9942   0.0058   5.144079     0.001763363 3.538079e-05 0.7853462
CYYR1  0.9936   0.0064   5.045035     0.003264735 2.135453e-04 0.9250352
       raw_mean2   non_zeros_proportion1 non_zeros_proportion2
EGFL7  0.036794767 0.7415430             0.025756337
VWF    0.054374505 0.8082258             0.032297629
PECAM1 0.075633690 0.6539304             0.054374489
SOX17  0.006541292 0.3076174             0.004497138
STC1   0.004088308 0.1988318             0.003270646
CYYR1  0.017579721 0.4623996             0.011856092
       raw_normalized_mean1 raw_normalized_mean2 comparison
EGFL7   89.50991            1.1710879            Endothelial vs Fibroblast
VWF    169.69870            2.2100585            Endothelial vs Fibroblast
PECAM1  60.61557            3.4050260            Endothelial vs Fibroblast
SOX17   17.12826            0.1858679            Endothelial vs Fibroblast
STC1    17.15776            0.1948121            Endothelial vs Fibroblast
CYYR1   36.28695            0.6462995            Endothelial vs Fibroblast
       group1      group2
EGFL7  Endothelial Fibroblast
VWF    Endothelial Fibroblast
PECAM1 Endothelial Fibroblast
SOX17  Endothelial Fibroblast
STC1   Endothelial Fibroblast
CYYR1  Endothelial Fibroblast
```

```r
de_df = py_to_r(model$differential_expression(groupby="cell_type", mode="change"))
head(de_df)
```

Output:

```text
Warning message in py_to_r.pandas.core.frame.DataFrame(model$differential_expression(groupby = "cell_type", :
“index contains duplicated values: row names not set”

  proba_de proba_not_de bayes_factor scale1      scale2       pseudocounts
1 0.9990   0.0010       6.906745     0.028263256 1.929233e-04 9.363214e-06
2 0.9974   0.0026       5.949637     0.011404380 1.613644e-04 9.363214e-06
3 0.9964   0.0036       5.623212     0.002310156 2.986398e-05 9.363214e-06
4 0.9956   0.0044       5.421739     0.004022333 4.849749e-05 9.363214e-06
5 0.9952   0.0048       5.334326     0.003781068 3.304044e-05 9.363214e-06
6 0.9948   0.0052       5.253881     0.004146528 3.967208e-05 9.363214e-06
  delta lfc_mean lfc_median lfc_std  ⋯ raw_mean1 raw_mean2
1 0.25  7.635361 7.650973   2.310794 ⋯ 17.372416 0.035791390
2 0.25  6.560994 6.641238   2.107703 ⋯  7.062068 0.025086449
3 0.25  7.686715 7.257122   3.371668 ⋯  1.386207 0.002649222
4 0.25  7.317138 7.287269   2.508050 ⋯  2.799999 0.004379326
5 0.25  8.007197 7.646867   3.393191 ⋯  2.020689 0.002811420
6 0.25  7.130344 7.213494   2.497959 ⋯  2.682757 0.005028114
  non_zeros_proportion1 non_zeros_proportion2 raw_normalized_mean1
1 0.8965517             0.031520329           280.35031
2 0.8413793             0.022166955           129.08200
3 0.4620690             0.002595156            22.76950
4 0.8068966             0.004325260            52.92854
5 0.5379310             0.002757353            28.45890
6 0.5931034             0.004865917            43.61410
  raw_normalized_mean2 is_de_fdr_0.05 comparison         group1     group2
1 1.5660578            TRUE           Adipocytes vs Rest Adipocytes Rest
2 1.0845219            TRUE           Adipocytes vs Rest Adipocytes Rest
3 0.1100937            TRUE           Adipocytes vs Rest Adipocytes Rest
4 0.1964442            TRUE           Adipocytes vs Rest Adipocytes Rest
5 0.1279225            TRUE           Adipocytes vs Rest Adipocytes Rest
[output shortened]
```

```r
sc$tl$dendrogram(adata, groupby="cell_type", use_rep="X_scVI")
```

Output:

```text
None
```

## Session Info Summary

```r
#reticulate::py_last_error()
```

```r
sI <- sessionInfo()
sI$loadedOnly <- NULL
print(sI, locale=FALSE)
```

Output:

```text
R version 4.3.3 (2024-02-29)
Platform: x86_64-pc-linux-gnu (64-bit)
Running under: Ubuntu 24.04.3 LTS

Matrix products: default
BLAS:   /usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0
LAPACK: /opt/anaconda3/lib/libmkl_rt.so.2;  LAPACK version 3.10.1

attached base packages:
[1] stats     graphics  grDevices utils     datasets  methods   base

other attached packages:
[1] IRdisplay_1.1     ggplot2_4.0.0     anndataR_1.1.0    reticulate_1.44.0
```
