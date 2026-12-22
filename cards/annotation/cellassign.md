---
id: cellassign
title: CellAssign：只有 marker 表、没有带标签的参考数据时的注释
category: annotation
class: scvi.external.CellAssign
zh: 没有带标签的单细胞参考数据，只知道每种细胞类型有哪些 marker 基因，要把细胞分到事先定好的几种类型里
en: No labelled single-cell reference is available, only which genes mark each cell type, and the cells must be assigned to a predefined set of types
input: 原始 count 在 .X；一张基因 × 细胞类型的 0/1 marker 表（行名是基因，列名是类型）；obs 里有每个细胞的 size factor，用全部基因算好
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，marker 表是随机造的 20 个基因 × 3 类，scvi-tools 1.5.3，训练 3 轮；算 size factor、取 marker 基因、登记、训练、看 elbo_validation、predict、取最大概率的类型、和另一列标签做 crosstab 全部跑通；下载原论文的数据和画 clustermap / UMAP 没有运行"
sources:
  - references/tutorials/scrna/cellassign_tutorial.md
  - references/user-guide/models/cellassign.md
  - references/api/scvi.external.CellAssign.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import numpy as np
import pandas as pd
import scvi
import seaborn as sns
from scvi.external import CellAssign

MARKER_CSV = "celltype_markers.csv"   # rows = genes, columns = cell types, values 0 / 1
```

```python
# Step: size factor from all genes, before any gene subsetting; not on the log scale
# Input: adata with raw counts in .X
# Output: adata.obs["size_factor"]
lib_size = adata.X.sum(1)
adata.obs["size_factor"] = lib_size / np.mean(lib_size)
```

```python
# Step: read the marker table and keep only its genes
# Input: MARKER_CSV, adata
# Output: cell_type_markers, bdata (cells x marker genes)
cell_type_markers = pd.read_csv(MARKER_CSV, index_col=0)
bdata = adata[:, cell_type_markers.index].copy()
```

```python
# Step: register the data, build and train CellAssign, check convergence
# Input: bdata with obs["size_factor"], cell_type_markers
# Output: trained model, plot of the validation ELBO per epoch
scvi.external.CellAssign.setup_anndata(bdata, size_factor_key="size_factor")
model = CellAssign(bdata, cell_type_markers)
model.train()
model.history["elbo_validation"].plot()
```

```python
# Step: assignment probabilities and the most probable type of each cell
# Input: trained model
# Output: predictions (cells x cell types), bdata.obs["cellassign_predictions"]
predictions = model.predict()
bdata.obs["cellassign_predictions"] = predictions.idxmax(axis=1).values
sns.clustermap(predictions, cmap="viridis")
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.predict()` | 每个细胞属于每种类型的概率（γ），DataFrame，列是类型名，每行的和是 1 | `predictions` |
| `predictions.idxmax(axis=1).values` | 每个细胞概率最大的类型 | `bdata.obs["cellassign_predictions"]` |
| `model.history["elbo_validation"]` | 每轮验证集的 ELBO，用来看是否收敛 | 不在 adata 里 |
| `sns.clustermap(predictions, cmap="viridis")` | 细胞 × 类型概率的热图 | 图 |
| `pd.crosstab(df["cellassign_predictions"], df["celltype"])` | 和另一套标注的对照表；页面用它和原始 R 实现的结果比较 | DataFrame |

## 要点

- CellAssign 不需要带标签的单细胞数据，只需要知道每个基因是不是每种类型的 marker（`tutorials/scrna/cellassign_tutorial.md`）。
- AnnData 和 marker 表要包含相同的基因，所以先把 adata 取成 marker 表里的基因（`cellassign_tutorial.md`）。
- size factor 可以自己定义为缩放后的文库大小（总 UMI 数除以均值），不要取 log，模型自己会取；文库大小要在取基因子集之前算（`cellassign_tutorial.md` 的 Note）。R 版用 scran 算 size factor，这里是近似做法（`api/scvi.external.CellAssign.md`）。
- 模型是负二项混合模型，均值里有基础表达、类型特有的过表达项、size factor 的偏移和协变量的线性组合；可以用 `batch_key` 和协变量控制批次、供者等干扰因素（`user-guide/models/cellassign.md`、`api/scvi.external.CellAssign.md`）。
- 和原实现的主要差别：scvi-tools 用每批 1,024 个细胞的小批量来算期望似然，并对留出的验证集做早停，所以能用于很大的数据（`user-guide/models/cellassign.md`）。
- 优点：模型轻、拟合快、能控制干扰因素。局限：必须有细胞类型 × 基因的二值 marker 矩阵；简单的线性模型可能处理不了非线性的批次效应（`user-guide/models/cellassign.md`）。
- 页面的结果：scvi-tools 的实现和原实现的预测高度一致（`cellassign_tutorial.md`）。

## 文档没说的

- 用户指南写的 `CellAssign(adata, marker_gene_matrix, size_factor_key='size_factor')` 在 1.5.3 报 `TypeError: CellAssignModule.__init__() got an unexpected keyword argument 'size_factor_key'`（实测）。`size_factor_key` 要像教程那样给 `setup_anndata`。
- 用户指南和 API 示例写的 `model.predict(adata)` 在 1.5.3 报 `TypeError: CellAssign.predict() takes 1 positional argument but 2 were given`（实测）。`predict()` 不接受参数，只对建模型时的数据预测。
- `predictions` 的行名是 0、1、2…，不是细胞名（实测），所以写回 obs 时要像页面那样加 `.values`。
- adata 没有取成 marker 基因时报 `KeyError: 'Anndata and cell type markers do not contain the same genes.'`；基因相同只是顺序不同时不报错，模型内部会把 marker 表按 `adata.var_names` 重排（实测）。
- `train()` 默认 `max_epochs=400`、`lr=0.003`、`batch_size=1024`、`early_stopping=True`、`early_stopping_patience=15`（`api/scvi.external.CellAssign.md`）；页面的两个数据集一个提前停了，一个跑满 400 轮。
- 页面的 marker 表里有一列 `other`；页面没有解释这一列怎么设。
- HGSC 部分画 clustermap 前把 Python 的递归上限调大了，页面代码注释里的理由是几千行接近 one-hot 的数据建树时会超过默认递归深度。
- 算 size factor 的两行在 `.X` 是稀疏矩阵时也能运行（实测 csr_matrix 和 csr_array）。
