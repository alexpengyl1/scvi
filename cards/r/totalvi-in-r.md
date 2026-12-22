---
id: totalvi-in-r
title: 在 R 里跑 totalVI：Bioconductor 的 CITE-seq 数据降维
category: r
class: scvi.model.TOTALVI
zh: CITE-seq 数据在 R 的 SingleCellExperiment 里（Bioconductor 流程），想用 totalVI 得到同时包含 RNA 和蛋白信息的低维表示，再回到 scater / scran 聚类和画图
en: CITE-seq data sit in a SingleCellExperiment (Bioconductor workflow) and totalVI provides a low-dimensional representation of RNA and protein that goes back into scater and scran
input: SingleCellExperiment，主实验是 RNA 的原始 count，altExp 是抗体（ADT）的原始 count，已做过细胞质控
version: 页面未注明
tested: "no | 按任务要求没有运行 R"
sources:
  - references/tutorials/r/totalvi_in_R.md
---

## 最小骨架

```r
# Step: load packages, bind the conda environment, import the Python modules
# Input: conda environment with scanpy and scvi-tools
# Output: sc, scvi (Python modules, no automatic conversion)
library(scater)
library(scran)
library(reticulate)
library(sceasy)
library(anndata)

use_condaenv("base", required = TRUE)
sc <- import("scanpy", convert = FALSE)
scvi <- import("scvi", convert = FALSE)
```

```r
# Step: convert RNA and protein counts to AnnData, protein counts go to obsm
# Input: sce (SingleCellExperiment) with RNA counts and an altExp of antibody counts
# Output: adata with obsm["protein"]
adata <- convertFormat(sce, from="sce", to="anndata", main_layer="counts", drop_single_values=FALSE)
adata_protein <- convertFormat(altExp(sce), from="sce", to="anndata", main_layer="counts", drop_single_values=FALSE)
adata$obsm["protein"] <- adata_protein$to_df()
```

```r
# Step: register the data, build and train totalVI
# Input: adata with obsm["protein"]
# Output: trained vae
scvi$model$TOTALVI$setup_anndata(adata, protein_expression_obsm_key="protein")
vae <- scvi$model$TOTALVI(adata)
vae$train()
```

```r
# Step: store the latent space in the SCE, then UMAP, t-SNE and clustering
# Input: trained vae
# Output: reducedDim "TOTALVI", UMAP, TSNE, colLabels(sce)
reducedDims(sce) <- list(TOTALVI=py_to_r(vae$get_latent_representation()))
sce <- runUMAP(sce, dimred="TOTALVI")
sce <- runTSNE(sce, dimred="TOTALVI")
g <- buildSNNGraph(sce, k=10, use.dimred = 'TOTALVI')
clust <- igraph::cluster_walktrap(g)$membership
colLabels(sce) <- factor(clust)
plotUMAP(sce, colour_by="label")
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `convertFormat(sce, from="sce", to="anndata", main_layer="counts", drop_single_values=FALSE)` | RNA count 的 AnnData | `adata` |
| `adata_protein$to_df()` | 蛋白 count 的 data frame | `adata$obsm["protein"]` |
| `py_to_r(vae$get_latent_representation())` | 每个细胞的低维表示（R 矩阵） | `reducedDims(sce)` 里的 `TOTALVI` |
| `runUMAP(sce, dimred="TOTALVI")`、`runTSNE(sce, dimred="TOTALVI")` | 用 totalVI 的表示算的二维坐标 | `reducedDims(sce)` |
| `buildSNNGraph(sce, k=10, use.dimred = 'TOTALVI')` | 用于聚类的近邻图 | `g`，聚类结果在 `colLabels(sce)` |

## 要点

- 做两个 AnnData，每个模态一个，然后把蛋白 count 放进 `adata$obsm["protein"]`，页面称之为 scvi-tools 的规范位置；`setup_anndata` 用 `protein_expression_obsm_key` 指向它（`tutorials/r/totalvi_in_R.md`）。
- 前面按 Bioconductor 的做法做了标准化（`logNormCounts`），但 totalVI 用的是 count（`totalvi_in_R.md`）。
- totalVI 给出的低维表示同时包含 RNA 和蛋白的信息。页面只演示降维，其他功能见 Python 的教程，本页的目的是给出在 R 里调用的例子（`totalvi_in_R.md`）。
- 流程沿用 Bioconductor 的 PBMC 教程，只在合适的地方换成 totalVI。质控是去掉线粒体比例异常高的细胞（`isOutlier(..., type="higher")`）和检出的抗体种类不到一半的细胞（`totalvi_in_R.md`）。
- 各类数据的预处理见 preprocessing 教程的 CITE-seq 部分（`totalvi_in_R.md` 的 Note）。
- 需要 reticulate；安装方法见安装页面的 R 部分（`totalvi_in_R.md`）。

## 文档没说的

- 全部 33538 个基因都送进了 totalVI（输出是 `6660 × 33538`），没有选高变基因；`setup_anndata` 没有写 `batch_key`；模型和训练都用默认参数。页面没有解释这些选择。
- `buildSNNGraph(k=10)` 和 `cluster_walktrap` 页面没有解释。
- `sys <- import("sys", convert = FALSE)` 导入之后没有用到。
- 提醒：`reducedDims(sce) <- list(TOTALVI=...)` 是整体赋值，sce 里原有的降维结果会被换掉。
- `use_condaenv("base", required = TRUE)` 里的 `"base"` 是教程作者的环境。提醒：这台电脑上装 scvi-tools 1.5.3 的环境叫 `scvi-new`。
- 页面没有显示 scvi-tools 的版本；session info 里是 R 4.3.3、reticulate 1.44.0、sceasy 0.0.7、scran 1.30.2、scater 1.30.1。
- Python 的 totalVI 教程在 `references/tutorials/multimodal/totalVI.md`。
