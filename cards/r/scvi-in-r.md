---
id: scvi-in-r
title: 在 R 里跑 scVI：Seurat 对象的整合、潜空间、差异表达
category: r
class: scvi.model.SCVI
zh: 分析主要在 R（Seurat）里做，只想借 scVI 做整合、取潜空间和差异表达，再把结果放回 Seurat 对象
en: The analysis lives in R (Seurat) and scVI is only needed for integration, the latent space and differential expression, with results put back into the Seurat object
input: Seurat 对象，counts 层是原始 count，meta.data 里有批次列；先在 Seurat 里选好高变基因并取子集
version: "api_overview_in_R 页面显示 1.4.0.post1；scvi_in_R 页面未注明"
tested: "no | 按任务要求没有运行 R"
sources:
  - references/tutorials/r/scvi_in_R.md
  - references/tutorials/r/api_overview_in_R.md
  - references/project/installation.md
---

## 最小骨架

```r
# Step: load packages, bind the conda environment, import the Python modules
# Input: conda environment with scanpy and scvi-tools
# Output: sc, scvi (Python modules, no automatic conversion)
library(Seurat)
library(reticulate)
library(sceasy)

BATCH_KEY <- "stim"    # meta.data column naming the batch
use_condaenv("base", required = TRUE)
sc <- import("scanpy", convert = FALSE)
scvi <- import("scvi", convert = FALSE)
```

```r
# Step: pick variable genes in Seurat, subset, convert to AnnData
# Input: seurat_obj (Seurat object with raw counts)
# Output: adata with the 2000 variable genes, counts in .X
seurat_obj <- NormalizeData(seurat_obj, normalization.method = "LogNormalize", scale.factor = 10000)
seurat_obj <- FindVariableFeatures(seurat_obj, selection.method = "vst", nfeatures = 2000)
top2000 <- head(VariableFeatures(seurat_obj), 2000)
seurat_obj <- seurat_obj[top2000]
adata <- convertFormat(seurat_obj, from="seurat", to="anndata", main_layer="counts", drop_single_values=FALSE)
```

```r
# Step: register the data, build and train scVI
# Input: adata, BATCH_KEY
# Output: trained model
scvi$model$SCVI$setup_anndata(adata, batch_key = BATCH_KEY)
model = scvi$model$SCVI(adata)
model$train()
# to specify the number of epochs when training:
# model$train(max_epochs = as.integer(400))
```

```r
# Step: put the latent space back into the Seurat object, then clusters and UMAP
# Input: trained model
# Output: seurat_obj[["scvi"]], clusters, UMAP
latent = model$get_latent_representation()
latent <- as.matrix(latent)
rownames(latent) = colnames(seurat_obj)
seurat_obj[["scvi"]] <- CreateDimReducObject(embeddings = latent, key = "scvi_", assay = DefaultAssay(seurat_obj))
seurat_obj <- FindNeighbors(seurat_obj, dims = 1:10, reduction = "scvi")
seurat_obj <- FindClusters(seurat_obj, resolution = 1)
seurat_obj <- RunUMAP(seurat_obj, dims = 1:10, reduction = "scvi", n.components = 2)
```

```r
# Step: differential expression between two Seurat clusters
# Input: trained model, seurat_obj with seurat_clusters
# Output: DE (pandas DataFrame); print(DE$head()) shows it
adata$obs$insert(adata$obs$shape[1], "seurat_clusters", seurat_obj[["seurat_clusters"]][,1])
DE <- model$differential_expression(adata, groupby="seurat_clusters", group1 = "1", group2 = "2")
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model$get_latent_representation()` | 每个细胞的 z；`as.matrix()` 之后是 细胞 × 10 的矩阵 | `seurat_obj[["scvi"]]`（`CreateDimReducObject`） |
| `model$differential_expression(adata, groupby=..., group1=..., group2=...)` | pandas DataFrame，含 `bayes_factor` | `DE`；`py_to_r(DE)` 得到 R 的 data frame |
| `py_to_r(model$get_normalized_expression(adata_subset, library_size=1e4))` | 模型给出的标准化表达 | R 对象；不转换时可以写进 `adata$layers["scvi_normalized"]` |
| `py_to_r(model$history[['elbo_train']])` | 训练曲线的 data frame | 用 ggplot2 画 |
| `model$save(model_dir, overwrite=TRUE)` | 模型权重 | `model_dir` |
| `scvi$model$SCVI$load(model_dir, adata=adata)` | 读回的模型 | `model` |

## 要点

- scvi-tools 需要原始表达量，所以转换时写 `main_layer="counts"`（`tutorials/r/scvi_in_R.md` 的 Note）。
- 官方只建议在 R 里做基础用法（潜空间、标准化表达、差异表达）；更复杂的分析建议直接用 Python（`scvi_in_R.md`；`project/installation.md`）。
- 传整数要写 `400L` 或 `as.integer(400)`；教程里还有 `n_top_genes=r_to_py(1200)`、`n_pcs=30L`、`scvi$settings$seed=42L`（`tutorials/r/api_overview_in_R.md`）。
- 不经过 Seurat 也可以：`api_overview_in_R.md` 是 Python 入门教程的 R 版，全程用 reticulate 调 scanpy 和 scvi，登记数据写成 `scvi$model$SCVI$setup_anndata(adata, layer="counts", categorical_covariate_keys=c("cell_source", "donor"), continuous_covariate_keys=c("percent_mito", "percent_ribo"))`，训练写成 `model$train(max_epochs = 400L)`。
- 差异表达的结果里，Bayes factor > 3 表示差异表达的概率高；也可以设 `fdr_target`，按后验期望 FDR 返回基因（`scvi_in_R.md`）。
- scanpy 的图在 R notebook 里可能不直接显示：教程用 `return_fig=TRUE, show=FALSE`，再 `fig$savefig(...)` 存成 png，用 `IRdisplay::display_png` 显示（`api_overview_in_R.md`）。
- 安装：最简单是在 conda 环境里 `conda install -c conda-forge r-base r-essentials r-reticulate`，然后 `library(reticulate)`（`installation.md`）。

## 文档没说的

- 两篇教程都用默认参数 `scvi$model$SCVI(adata)`，没有用 Python 整合教程的 `n_layers=2, n_latent=30, gene_likelihood="nb"`；页面没有解释。潜空间是 10 维（输出里是 `scvi_1:10`），所以代码写 `dims = 1:10`；提醒：改了 `n_latent` 这里要跟着改。
- `scvi_in_R.md` 在选基因之前先过滤细胞（`nFeature_RNA > 200 & nFeature_RNA < 2500 & percent.mt < 5`），阈值来自 Seurat 的教程，页面没有解释。
- 骨架把教程两段的写法合在了一起：`FindNeighbors`、`FindClusters` 和差异表达出自 pbmc3k 那一段（没有批次），`batch_key = 'stim'` 出自 ifnb 整合那一段（那一段只跑了 `RunUMAP`）。
- `use_condaenv("base", required = TRUE)` 里的 `"base"` 是教程作者的环境。提醒：这台电脑上装 scvi-tools 1.5.3 的环境叫 `scvi-new`。
- `api_overview_in_R.md` 写入 layer 的那一行用的是 `library_size=10e4`（即 1e5），它前一个代码块和 Python 教程用的是 `1e4`；页面没有说明。
- `py_to_r(model$differential_expression(groupby="cell_type", mode="change"))` 的输出带警告 “index contains duplicated values: row names not set”，转成 R 的 data frame 后行名里没有基因名；页面没有处理这个问题。
