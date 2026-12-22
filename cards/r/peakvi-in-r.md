---
id: peakvi-in-r
title: 在 R 里跑 PeakVI：Signac 的 scATAC 数据降维、标签迁移、差异可及性
category: r
class: scvi.model.PEAKVI
zh: scATAC 数据在 R 的 Signac / Seurat 对象里，想用 PeakVI 降维和做差异可及性，并用 scANVI 从带注释的 scRNA 数据迁移细胞类型标签
en: scATAC data sit in a Signac / Seurat object; PeakVI gives the latent space and differential accessibility, and scANVI transfers cell type labels from annotated scRNA data
input: Seurat 对象，peaks assay 里是 peak × 细胞的 count，已按 Signac 流程质控；标签迁移另需一份带 celltype 注释的 scRNA Seurat 对象
version: 页面未注明
tested: "no | 按任务要求没有运行 R；只在 Python 里核对了 adata.concatenate 在 anndata 0.14.0 里是否还存在"
sources:
  - references/tutorials/r/peakvi_in_R.md
---

## 最小骨架

```r
# Step: load packages, bind the conda environment, import the Python modules
# Input: conda environment with scanpy and scvi-tools
# Output: sc, scvi (Python modules, no automatic conversion)
library(Signac)
library(Seurat)
library(reticulate)
library(sceasy)

use_condaenv("base", required = TRUE)
sc <- import("scanpy", convert = FALSE)
scvi <- import("scvi", convert = FALSE)
```

```r
# Step: convert the peaks assay to AnnData, train PeakVI, put the latent space back
# Input: atac (Seurat object with a "peaks" assay, after QC)
# Output: trained pvi, atac[["peakvi"]], clusters, UMAP
adata <- convertFormat(atac, from="seurat", to="anndata", main_layer="counts", assay="peaks", drop_single_values=FALSE)
scvi$model$PEAKVI$setup_anndata(adata)
pvi <- scvi$model$PEAKVI(adata)
pvi$train()
latent = pvi$get_latent_representation()
latent <- as.matrix(latent)
rownames(latent) = colnames(atac)
ndims <- ncol(latent)
atac[["peakvi"]] <- CreateDimReducObject(embeddings = latent, key = "peakvi_", assay = "peaks")
atac <- FindNeighbors(atac, reduction = "peakvi", dims=1:ndims)
atac <- FindClusters(atac, resolution = 1)
atac <- RunUMAP(atac, reduction = "peakvi", dims=1:ndims)
```

```r
# Step: label transfer from annotated scRNA: gene activity, scVI, then scANVI
# Input: rna (annotated scRNA Seurat object, column "celltype"); atac with a gene-activity "RNA" assay
#        made by GeneActivity(atac) and CreateAssayObject(counts = ...)
# Output: atac$predicted.labels
adata_rna <- convertFormat(rna, from="seurat", to="anndata", main_layer="counts", assay="RNA", drop_single_values=FALSE)
adata_atac_act <- convertFormat(atac, from="seurat", to="anndata", main_layer="counts", assay="RNA", drop_single_values=FALSE)
adata_atac_act$obs$insert(adata_atac_act$obs$shape[1], "celltype", "Unknown")
adata_both <- adata_rna$concatenate(adata_atac_act)
sc$pp$highly_variable_genes(adata_both, flavor="seurat_v3", n_top_genes=r_to_py(3000), batch_key="batch", subset=TRUE)
scvi$model$SCVI$setup_anndata(adata_both, labels_key="celltype", batch_key="batch")
model <- scvi$model$SCVI(adata_both, gene_likelihood="nb", dispersion="gene-batch")
model$train()
lvae <- scvi$model$SCANVI$from_scvi_model(model, "Unknown", adata=adata_both)
lvae$train(max_epochs = as.integer(100), n_samples_per_label = as.integer(100))
adata_both$obs$insert(adata_both$obs$shape[1], "predicted.labels", lvae$predict())
df <- py_to_r(adata_both$obs)
df <- subset(df, batch == 1)[, c("predicted.labels")]
atac <- AddMetaData(object = atac, metadata = df, col.name="predicted.labels")
```

```r
# Step: differential accessibility between two predicted cell types
# Input: trained pvi, atac$predicted.labels
# Output: DA (R data frame, one row per peak)
adata$obs$insert(adata$obs$shape[1], "predicted_ct", atac[["predicted.labels"]][,1])
DA <- pvi$differential_accessibility(adata, groupby="predicted_ct", group1 = "CD4 Naive", group2 = "CD14+ Monocytes")
DA <- py_to_r(DA)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `pvi$get_latent_representation()` | 每个细胞的低维表示；`as.matrix()` 之后放回 Seurat | `atac[["peakvi"]]`（`CreateDimReducObject`） |
| `lvae$predict()` | 合并数据里每个细胞的预测标签 | `adata_both$obs` 的 `predicted.labels`；取 `batch == 1` 的部分写回 `atac` |
| `pvi$differential_accessibility(adata, groupby=..., group1=..., group2=...)` | 每个 peak 一行：`prob_da`、`is_da_fdr`、`bayes_factor`、`effect_size`、`est_prob1`、`est_prob2` 等 | `DA`；`py_to_r(DA)` 得到 R 的 data frame |
| `GeneActivity(atac)` | 基因活性矩阵（表达量的近似） | `atac[['RNA']]`（`CreateAssayObject`） |

## 要点

- 流程沿用 Signac 的 PBMC 教程，质控指标和阈值照用，只在合适的地方换成 scvi-tools：PeakVI 做降维和差异可及性，scVI / scANVI 把不配对的 ATAC 和 scRNA 数据整合起来（`tutorials/r/peakvi_in_R.md`）。
- PeakVI 直接用 peaks assay 的 count：转换时写 `assay="peaks"`，之后是标准流程 `setup_anndata(adata)`、`PEAKVI(adata)`、`train()`（`peakvi_in_R.md`）。
- 基因活性矩阵只是表达矩阵的近似，用来让不配对的 ATAC 数据能和 RNA 数据整合；页面只建议在不配对时这样做，有部分配对的数据时用 MultiVI 效果更好（`peakvi_in_R.md` 的 Important）。
- 标签迁移按 scANVI 的标准流程：先用 scVI 预训练，再 `SCANVI$from_scvi_model`。ATAC 细胞的 `celltype` 填 `"Unknown"`；合并后最后一列 `batch` 标明细胞来自哪份数据（`peakvi_in_R.md`）。
- 预测的标签只能作为起点，一定要进一步检查（`peakvi_in_R.md` 的 Important）。
- PeakVI 学到了观测数据的不确定性，所以可以做差异可及性；Bayes factor > 3 表示差异的概率高，也可以设 `fdr_target`（`peakvi_in_R.md`）。
- 这里只用了 scANVI 的预测功能；页面说也可以用 UMAP 看 ATAC 和 RNA 整合后的表示（`peakvi_in_R.md`）。

## 文档没说的

- 页面没有解释 `gene_likelihood="nb", dispersion="gene-batch"`、`n_top_genes=3000`，以及 scANVI 的 `max_epochs=100, n_samples_per_label=100`。
- PeakVI 用了全部 87561 个 peak 和默认参数。`PEAKVI` 的 `n_latent` 默认是 `None`（1.5.3 的签名），教程输出里潜空间是 17 维（`peakvi_1:17`），所以代码用 `ndims <- ncol(latent)` 而不是写死一个数。
- （实测，Python）教程的 `adata_rna$concatenate(adata_atac_act)` 调用的是 AnnData 的 `concatenate` 方法。`scvi_env` 的 anndata 0.11.4 里有这个方法；`scvi-new` 的 anndata 0.14.0 里已经没有，调用报 `AttributeError: 'AnnData' object has no attribute 'concatenate'`。在 Python 里用 `anndata.concat([a, b], label="batch", index_unique="-")` 得到同样的 `batch` 列（取值 `"0"`、`"1"`）；对应的 R 写法没有试过。
- `subset(df, batch == 1)` 取的是合并时排在第二位的数据，也就是 ATAC 细胞；页面没有明说。
- 数据用 `system("wget ...")` 下载，基因组是 hg19，注释用 `EnsDb.Hsapiens.v75`。
- `use_condaenv("base", required = TRUE)` 里的 `"base"` 是教程作者的环境。提醒：这台电脑上装 scvi-tools 1.5.3 的环境叫 `scvi-new`。
- 页面没有显示 scvi-tools 的版本；session info 里是 R 4.3.3、Signac 1.16.0、Seurat 5.3.1、reticulate 1.44.0、sceasy 0.0.7。
