<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/r/peakvi_in_R.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/r/peakvi_in_R.ipynb -->
<!-- last run with scvi-tools: not shown on the page; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# ATAC-seq analysis in R


In this tutorial, we go over how to use scvi-tools functionality in R for analyzing ATAC-seq data. We will closely follow the PBMC tutorial from [Signac](https://satijalab.org/signac/articles/pbmc_vignette.html), using scvi-tools when appropriate. In particular, we will 

1. Use PeakVI for dimensionality reduction and differential accessiblity for the ATAC-seq data
2. Use scVI to integrate the unpaired ATAC-seq dataset with a match scRNA-seq dataset of PBMCs

This tutorial requires Reticulate. Please check out our installation [guide](https://www.scvi-tools.org/en/latest/installation.html#scvi-tools-installation-for-R) for instructions on installing Reticulate and scvi-tools.

## Loading and processing data with Signac

```r
system("wget https://cf.10xgenomics.com/samples/cell-atac/1.0.1/atac_v1_pbmc_10k/atac_v1_pbmc_10k_filtered_peak_bc_matrix.h5")
system("wget https://cf.10xgenomics.com/samples/cell-atac/1.0.1/atac_v1_pbmc_10k/atac_v1_pbmc_10k_singlecell.csv")
system("wget https://cf.10xgenomics.com/samples/cell-atac/1.0.1/atac_v1_pbmc_10k/atac_v1_pbmc_10k_fragments.tsv.gz")
system("wget https://cf.10xgenomics.com/samples/cell-atac/1.0.1/atac_v1_pbmc_10k/atac_v1_pbmc_10k_fragments.tsv.gz.tbi")
```

```r
library(Signac)
library(Seurat)
library(GenomeInfoDb)
library(EnsDb.Hsapiens.v75)
library(ggplot2)
library(patchwork)
library(reticulate)
library(sceasy)
library(hdf5r)
library(biovizBase)
set.seed(1234)
```

```r
use_condaenv("base", required = TRUE)
```

## Pre-processing

We follow the original tutorial to create the Seurat object with ATAC data.

```{note}
For general pre-processing for various datatypes used by scvi-tools models, see the [preprocessing tutorial](https://docs.scvi-tools.org/en/stable/tutorials/notebooks/use_cases/preprocessing.html#scatac-seq).
```

```r
counts <- Read10X_h5(filename = "atac_v1_pbmc_10k_filtered_peak_bc_matrix.h5")
metadata <- read.csv(
  file = "atac_v1_pbmc_10k_singlecell.csv",
  header = TRUE,
  row.names = 1
)
```

```r
chrom_assay <- CreateChromatinAssay(
  counts = counts,
  sep = c(":", "-"),
  genome = 'hg19',
  fragments = 'atac_v1_pbmc_10k_fragments.tsv.gz',
  min.cells = 10,
  min.features = 200
)
```

Output:

```text
Computing hash
```

```r
pbmc <- CreateSeuratObject(
  counts = chrom_assay,
  assay = "peaks",
  meta.data = metadata
)
```

```r
pbmc = UpdateSeuratObject(object = pbmc) 
pbmc
```

```r
pbmc[['peaks']]
```

Output:

```text
ChromatinAssay data with 87561 features for 8728 cells
Variable features: 0
Genome: hg19
Annotation present: FALSE
Motifs present: FALSE
Fragment files: 1
```

We add gene annotation information to facilitate downstream functionality.

```r
# extract gene annotations from EnsDb
annotations <- GetGRangesFromEnsDb(ensdb = EnsDb.Hsapiens.v75)

# change to UCSC style since the data was mapped to hg19
seqlevelsStyle(annotations) <- 'UCSC'
genome(annotations) <- "hg19"

# add the gene information to the object
Annotation(pbmc) <- annotations
```

## Computing QC metrics

We compute the same QC metrics as the [original tutorial](https://satijalab.org/signac/articles/pbmc_vignette.html#computing-qc-metrics-1). We leave it to the reader to follow the excellent Signac tutorial for understanding what these quantities represent.

```r
# compute nucleosome signal score per cell
pbmc <- NucleosomeSignal(object = pbmc)

# compute TSS enrichment score per cell
pbmc <- TSSEnrichment(object = pbmc, fast = FALSE)

# add blacklist ratio and fraction of reads in peaks
pbmc$pct_reads_in_peaks <- pbmc$peak_region_fragments / pbmc$passed_filters * 100
pbmc$blacklist_ratio <- pbmc$blacklist_region_fragments / pbmc$peak_region_fragments
```

Output:

```text
Extracting TSS positions

Finding + strand cut sites

Finding - strand cut sites

Computing mean insertion frequency in flanking regions

Normalizing TSS score
```

```r
pbmc
```

Output:

```text
An object of class Seurat
87561 features across 7060 samples within 1 assay
Active assay: peaks (87561 features, 0 variable features)
 2 layers present: counts, data
```

```r
VlnPlot(
  object = pbmc,
  features = c('pct_reads_in_peaks', 'peak_region_fragments',
               'TSS.enrichment', 'blacklist_ratio', 'nucleosome_signal'),
  ncol = 5
)
```

```r
pbmc <- subset(
  x = pbmc,
  subset = peak_region_fragments > 3000 &
    peak_region_fragments < 20000 &
    pct_reads_in_peaks > 15 &
    blacklist_ratio < 0.05 &
    nucleosome_signal < 4 &
    TSS.enrichment > 2
)
pbmc
```

Output:

```text
An object of class Seurat
87561 features across 7060 samples within 1 assay
Active assay: peaks (87561 features, 0 variable features)
 2 layers present: counts, data
```

## Dimensionality reduction (PeakVI)

### Creating an AnnData object

We follow the standard workflow for converting between Seurat and AnnData.

```r
sc <- import("scanpy", convert = FALSE)
scvi <- import("scvi", convert = FALSE)
```

```r
adata <- convertFormat(pbmc, from="seurat", to="anndata", main_layer="counts", assay="peaks", drop_single_values=FALSE)
print(adata) # Note generally in Python, dataset conventions are obs x var
```

Output:

```text
Warning message:
"The `slot` argument of `GetAssayData()` is deprecated as of SeuratObject 5.0.0.
ℹ Please use the `layer` argument instead.
ℹ The deprecated feature was likely used in the sceasy package.
  Please report the issue to the authors."

AnnData object with n_obs × n_vars = 7060 × 87561
    obs: 'orig.ident', 'nCount_peaks', 'nFeature_peaks', 'total', 'duplicate', 'chimeric', 'unmapped', 'lowmapq', 'mitochondrial', 'passed_filters', 'cell_id', 'is__cell_barcode', 'TSS_fragments', 'DNase_sensitive_region_fragments', 'enhancer_region_fragments', 'promoter_region_fragments', 'on_target_fragments', 'blacklist_region_fragments', 'peak_region_fragments', 'nucleosome_signal', 'nucleosome_percentile', 'TSS.enrichment', 'TSS.percentile', 'pct_reads_in_peaks', 'blacklist_ratio'
    var: 'count', 'percentile'
```

### Run the standard PeakVI workflow

```r
scvi$model$PEAKVI$setup_anndata(adata)
```

Output:

```text
None
```

```r
pvi <- scvi$model$PEAKVI(adata)
pvi$train()
```

Output:

```text
None
```

```r
# get the latent represenation
latent = pvi$get_latent_representation()

# put it back in our original Seurat object
latent <- as.matrix(latent)
rownames(latent) = colnames(pbmc)
ndims <- ncol(latent)
pbmc[["peakvi"]] <- CreateDimReducObject(embeddings = latent, key = "peakvi_", assay = "peaks")
```

Output:

```text
Warning message:
"No columnames present in cell embeddings, setting to 'peakvi_1:17'"
```

```r
# Find clusters, then run UMAP, and visualize
pbmc <- FindNeighbors(pbmc, reduction = "peakvi", dims=1:ndims)
pbmc <- FindClusters(pbmc, resolution = 1)

pbmc <- RunUMAP(pbmc, reduction = "peakvi", dims=1:ndims)
```

```r
DimPlot(object = pbmc, label = TRUE) + NoLegend()
```

Output:

```text
[figure]
```

## Create a gene activity matrix

```{important}
The gene activity is used as an approximation of a gene expression matrix such that unpaired ATAC data can be integrated with RNA data. We recommend using this approach only for this unpaired case. Better results can be acheived if there is partially paired data, in which case MultiVI can be used.
```

```r
gene.activities <- GeneActivity(pbmc)

# add the gene activity matrix to the Seurat object as a new assay and normalize it
pbmc[['RNA']] <- CreateAssayObject(counts = gene.activities)
pbmc <- NormalizeData(
  object = pbmc,
  assay = 'RNA',
  normalization.method = 'LogNormalize',
  scale.factor = median(pbmc$nCount_RNA)
)
```

Output:

```text
Extracting gene coordinates

Warning message in SingleFeatureMatrix(fragment = fragments[[x]], features = features, :
"13 features are on seqnames not present in the fragment file. These will be removed."
Extracting reads overlapping genomic regions

Warning message:
"Non-unique features (rownames) present in the input matrix, making unique"
```

```r
DefaultAssay(pbmc) <- 'RNA'

FeaturePlot(
  object = pbmc,
  features = c('MS4A1', 'CD3D', 'LEF1', 'NKG7', 'TREM1', 'LYZ'),
  max.cutoff = 'q95',
  ncol = 3
)
```

Output:

```text
[figure]
```

## Integrating with scRNA-seq data (scANVI)

We can integrate the gene activity matrix with annotated scRNA-seq data using scANVI.

First we download the Seurat-processed PBMC 10k dataset (as in their tutorial).

```r
pbmc_rna <- readRDS(url("https://www.dropbox.com/s/3f3p5nxrn5b3y4y/pbmc_10k_v3.rds?dl=1"))
```

```r
pbmc_rna<-UpdateSeuratObject(pbmc_rna)
```

And we convert it to AnnData using sceasy again. Subsequently, we follow the standard scANVI workflow: pretraining with scVI then running scANVI.

```r
adata_rna <- convertFormat(pbmc_rna, from="seurat", to="anndata", main_layer="counts", assay="RNA", drop_single_values=FALSE)
adata_atac_act <- convertFormat(pbmc, from="seurat", to="anndata", main_layer="counts", assay="RNA", drop_single_values=FALSE)
```

```r
# provide adata_atac_act unknown cell type labels
adata_atac_act$obs$insert(adata_atac_act$obs$shape[1], "celltype", "Unknown")
```

Output:

```text
None
```

```r
adata_both <- adata_rna$concatenate(adata_atac_act)
```

We concatenated the RNA expression with the activity matrix using AnnData. Now we can see the last column is called "batch" and denotes which dataset each cell originated from.

```r
head(py_to_r(adata_both$obs))
```

Output:

```text
                         orig.ident nCount_RNA nFeature_RNA observed
rna_AAACCCAAGCGCCCAT-1-0 10x_RNA    2204       1087         0.035812672
rna_AAACCCACAGAGTTGG-1-0 10x_RNA    5884       1836         0.019227034
rna_AAACCCACAGGTATGG-1-0 10x_RNA    5530       2216         0.005447865
rna_AAACCCACATAGTCAC-1-0 10x_RNA    5106       1615         0.014276003
rna_AAACCCACATCCAATG-1-0 10x_RNA    4572       1800         0.053857351
rna_AAACCCAGTGGCTACC-1-0 10x_RNA    6702       1965         0.056603774
                         simulated percent.mito RNA_snn_res.0.4 celltype
rna_AAACCCAAGCGCCCAT-1-0 0.4382022 0.02359347   1               CD4 Memory
rna_AAACCCACAGAGTTGG-1-0 0.1017964 0.10757988   0               CD14+ Monocytes
rna_AAACCCACAGGTATGG-1-0 0.1392801 0.07848101   5               NK cell
rna_AAACCCACATAGTCAC-1-0 0.4949495 0.10830396   3               pre-B cell
rna_AAACCCACATCCAATG-1-0 0.1392801 0.08989501   5               NK cell
rna_AAACCCAGTGGCTACC-1-0 0.3554328 0.06326470   1               CD4 Memory
                         nCount_peaks nFeature_peaks ⋯ peak_region_fragments
rna_AAACCCAAGCGCCCAT-1-0 NaN          NaN            ⋯ NaN
rna_AAACCCACAGAGTTGG-1-0 NaN          NaN            ⋯ NaN
rna_AAACCCACAGGTATGG-1-0 NaN          NaN            ⋯ NaN
rna_AAACCCACATAGTCAC-1-0 NaN          NaN            ⋯ NaN
rna_AAACCCACATCCAATG-1-0 NaN          NaN            ⋯ NaN
rna_AAACCCAGTGGCTACC-1-0 NaN          NaN            ⋯ NaN
                         nucleosome_signal nucleosome_percentile TSS.enrichment
rna_AAACCCAAGCGCCCAT-1-0 NaN               NaN                   NaN
rna_AAACCCACAGAGTTGG-1-0 NaN               NaN                   NaN
rna_AAACCCACAGGTATGG-1-0 NaN               NaN                   NaN
rna_AAACCCACATAGTCAC-1-0 NaN               NaN                   NaN
rna_AAACCCACATCCAATG-1-0 NaN               NaN                   NaN
rna_AAACCCAGTGGCTACC-1-0 NaN               NaN                   NaN
                         TSS.percentile pct_reads_in_peaks blacklist_ratio
rna_AAACCCAAGCGCCCAT-1-0 NaN            NaN                NaN
[output shortened]
```

```r
sc$pp$highly_variable_genes(
    adata_both, 
    flavor="seurat_v3", 
    n_top_genes=r_to_py(3000), 
    batch_key="batch", 
    subset=TRUE
)
scvi$model$SCVI$setup_anndata(adata_both, labels_key="celltype", batch_key="batch")
```

Output:

```text
None
None
```

```r
model <- scvi$model$SCVI(adata_both, gene_likelihood="nb", dispersion="gene-batch")
model$train()
```

Output:

```text
None
```

```r
lvae <- scvi$model$SCANVI$from_scvi_model(model, "Unknown", adata=adata_both)
lvae$train(max_epochs = as.integer(100), n_samples_per_label = as.integer(100))
```

Output:

```text
None
```

Here we only use the prediction functionality of scANVI, but we also could have viewed an integrated representation of the ATAC and RNA using UMAP.

```r
adata_both$obs$insert(adata_both$obs$shape[1], "predicted.labels", lvae$predict())
df <- py_to_r(adata_both$obs)
df <- subset(df, batch == 1)[, c("predicted.labels")]
pbmc <- AddMetaData(object = pbmc, metadata = df, col.name="predicted.labels")
```

Output:

```text
None
```

```{important}
These labels should only serve as a starting point. Further inspection should always be performed. We leave this to the user, but will continue with these labels as a demonstration.
```

```r
plot1 <- DimPlot(
  object = pbmc_rna,
  group.by = 'celltype',
  label = TRUE,
  repel = TRUE) + NoLegend() + ggtitle('scRNA-seq')
```

```r
plot2 <- DimPlot(
  object = pbmc,
  group.by = 'predicted.labels',
  label = TRUE,
  repel = TRUE) + ggtitle('scATAC-seq')
```

```r
plot1 + plot2
```

Output:

```text
[figure]
```

## Finding differentially accessible peaks between clusters

As PeakVI learns uncertainty around the observed data, it can be leveraged for differential accessibility analysis. First, let's store the seurat cluster information back inside the AnnData.

```r
adata$obs$insert(adata$obs$shape[1], "predicted_ct", pbmc[["predicted.labels"]][,1])
```

Output:

```text
None
```

Using our trained PEAKVI model, we call the `differential_accessibility()` (DA) method
We pass `predicted_ct` to the groupby argument and compare between naive CD4s and CD14 monocytes.

The output of DA is a DataFrame with the bayes factors. Bayes factors > 3 have high probability of being differentially expressed. You can also set fdr_target, which will return the differentially expressed genes based on the posteior expected FDR.

```r
DA <- pvi$differential_accessibility(adata, groupby="predicted_ct", group1 = "CD4 Naive", group2 = "CD14+ Monocytes")
DA <- py_to_r(DA)
head(DA)
```

Output:

```text
                         prob_da is_da_fdr bayes_factor effect_size emp_effect
chr11-6423143-6426269    1.0000  TRUE      18.420681    -0.66906351 -0.36049418
chr19-52286521-52287165  1.0000  TRUE      18.420681     0.19674754  0.09334312
chr1-192982179-192982378 1.0000  TRUE      18.420681     0.03513680  0.01540755
chr1-151912202-151912599 0.9998  TRUE       8.516943     0.05168253  0.02186879
chr12-64171123-64171501  0.9998  TRUE       8.516943     0.03884783  0.01540755
chr14-98655163-98656777  0.9998  TRUE       8.516943    -0.53328186 -0.23710120
                         est_prob1    est_prob2  emp_prob1   emp_prob2
chr11-6423143-6426269    0.6941726804 0.02510916 0.371428571 0.0109343936
chr19-52286521-52287165  0.0019015354 0.19864908 0.001587302 0.0949304175
chr1-192982179-192982378 0.0007102014 0.03584700 0.000000000 0.0154075547
chr1-151912202-151912599 0.0010064457 0.05268898 0.000000000 0.0218687873
chr12-64171123-64171501  0.0006218171 0.03946964 0.000000000 0.0154075547
chr14-98655163-98656777  0.5374415517 0.00415970 0.238095238 0.0009940358
```

```r
# sort by proba_da and effect_size
DA <- DA[order(-DA[, 1], -DA[, 4]), ]
head(DA)
```

Output:

```text
                         prob_da is_da_fdr bayes_factor effect_size emp_effect
chr19-52286521-52287165  1.0000  TRUE      18.420681     0.19674754  0.09334312
chr1-192982179-192982378 1.0000  TRUE      18.420681     0.03513680  0.01540755
chr11-6423143-6426269    1.0000  TRUE      18.420681    -0.66906351 -0.36049418
chr6-7263418-7263961     0.9998  TRUE       8.516943     0.09523730  0.04324056
chr1-161524733-161525188 0.9998  TRUE       8.516943     0.08392841  0.03867115
chr1-151912202-151912599 0.9998  TRUE       8.516943     0.05168253  0.02186879
                         est_prob1    est_prob2  emp_prob1   emp_prob2
chr19-52286521-52287165  0.0019015354 0.19864908 0.001587302 0.09493042
chr1-192982179-192982378 0.0007102014 0.03584700 0.000000000 0.01540755
chr11-6423143-6426269    0.6941726804 0.02510916 0.371428571 0.01093439
chr6-7263418-7263961     0.0015220228 0.09675932 0.000000000 0.04324056
chr1-161524733-161525188 0.0034062401 0.08733466 0.001587302 0.04025845
chr1-151912202-151912599 0.0010064457 0.05268898 0.000000000 0.02186879
```

```r
DefaultAssay(pbmc) <- 'peaks'
```

```r
Idents(pbmc) <- pbmc[["predicted.labels"]][,1]
```

```r
head(Idents(pbmc))
```

Output:

```text
AAACGAAAGAGCGAAA-1 AAACGAAAGAGTTTGA-1 AAACGAAAGCGAGCTA-1 AAACGAAAGTGCTGAG-1
    Dendritic cell    CD14+ Monocytes            NK cell    CD16+ Monocytes
AAACGAAGTCAGGCTC-1 AAACGAAGTGCCCGAT-1
        CD4 Memory    CD14+ Monocytes
13 Levels: Dendritic cell CD14+ Monocytes NK cell ... pre-B cell
```

```r
plot1 <- VlnPlot(
  object = pbmc,
  features = rownames(DA)[1],
  idents = c("CD4 Naive","CD14+ Monocytes")
)
```

```r
plot2 <- FeaturePlot(
  object = pbmc,
  features = rownames(DA)[1],
)
```

```r
plot1 | plot2
```

Output:

```text
[figure]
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
[1] stats4    stats     graphics  grDevices utils     datasets  methods
[8] base

other attached packages:
 [1] future_1.67.0             biovizBase_1.50.0
 [3] hdf5r_1.3.12              sceasy_0.0.7
 [5] reticulate_1.44.0         patchwork_1.3.2
 [7] ggplot2_4.0.0             EnsDb.Hsapiens.v75_2.99.0
 [9] ensembldb_2.26.0          AnnotationFilter_1.26.0
[11] GenomicFeatures_1.54.4    AnnotationDbi_1.64.1
[13] Biobase_2.62.0            GenomicRanges_1.54.1
[15] GenomeInfoDb_1.38.8       IRanges_2.36.0
[17] S4Vectors_0.40.2          BiocGenerics_0.48.1
[19] Seurat_5.3.1              SeuratObject_5.2.0
[21] sp_2.2-0                  Signac_1.16.0
```
