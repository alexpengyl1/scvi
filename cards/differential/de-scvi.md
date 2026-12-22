---
id: de-scvi
title: scVI 差异表达（differential_expression）
category: differential
class: scvi.model.SCVI
zh: 已经有（或准备训练）scVI 模型，要比较两群细胞、每群对其余，或者在每个细胞类型内比较两个条件
en: An scVI model is trained (or about to be) and you want DE between two cell groups, each group versus the rest, or two conditions within each cell type
input: 原始 count 在 layers["counts"]，已选好基因（要比较的基因必须在其中），obs 里有批次列和分组列
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（600 细胞，poisson_gene_selection 选 100 个基因），scvi-tools 1.5.3，max_epochs 改成 3；训练和骨架里每个 differential_expression 调用都跑通，另外试了 delta=None 和 fdr_target=0.1"
sources:
  - references/tutorials/scrna/scVI_DE_worm.md
  - references/user-guide/background/differential_expression.md
  - references/user-guide/use-cases/downstream_analysis_tasks.md
  - references/tutorials/quick_start/api_overview.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import pandas as pd
import scvi

BATCH_KEY = "batch"
GROUP_KEY = "cell_type"            # obs column with the groups to compare
GROUP_1, GROUP_2 = "B cell", "T cell"
CONDITION_KEY = "condition"        # obs column with "treated" / "control"
```

```python
# Step: register the data and train scVI as in the DE tutorial
# Input: adata with layers["counts"] and obs[BATCH_KEY]
# Output: trained model
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
model = scvi.model.SCVI(adata, gene_likelihood="nb")
model.train(
    check_val_every_n_epoch=1, max_epochs=400,
    early_stopping=True, early_stopping_patience=20, early_stopping_monitor="elbo_validation",
)
```

```python
# Step: compare two groups; the second call adds batch correction and FDR calibration
# Input: trained model; idx can be a boolean mask, indices or a query string
# Output: one row per gene; lfc_mean > 0 means higher in idx1
cell_idx1 = adata.obs[GROUP_KEY] == GROUP_1
cell_idx2 = adata.obs[GROUP_KEY] == GROUP_2
de_change = model.differential_expression(idx1=cell_idx1, idx2=cell_idx2, mode="change")
de_change_importance = model.differential_expression(
    idx1=cell_idx1, idx2=cell_idx2,
    weights="importance", filter_outlier_cells=True, batch_correction=True, mode="change",
)
```

```python
# Step: each group versus all other cells
# Input: trained model
# Output: all tests stacked; column "comparison" reads "<group> vs Rest"
change_per_cluster_de = model.differential_expression(groupby=GROUP_KEY, mode="change")
```

```python
# Step: treated versus control inside each cell type
# Input: trained model, obs[GROUP_KEY], obs[CONDITION_KEY]
# Output: de_results with a column naming the cell type
de_results = []
for cell_type in adata.obs[GROUP_KEY].unique():
    idx1 = (adata.obs[GROUP_KEY] == cell_type) & (adata.obs[CONDITION_KEY] == "treated")
    idx2 = (adata.obs[GROUP_KEY] == cell_type) & (adata.obs[CONDITION_KEY] == "control")
    cell_type_de = model.differential_expression(idx1=idx1, idx2=idx2)
    cell_type_de[GROUP_KEY] = cell_type
    de_results.append(cell_type_de)
de_results = pd.concat(de_results)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.differential_expression(idx1=..., idx2=..., mode="change")` | 每个基因一行：`proba_de`、`lfc_mean`、`lfc_median`、`bayes_factor`、`is_de_fdr_0.05`、`scale1/2`、`raw_mean1/2`、`non_zeros_proportion1/2` | 返回的 DataFrame |
| `model.differential_expression(groupby=..., mode="change")` | 每群对其余的结果拼在一起，多出 `comparison`、`group1`、`group2` 三列 | 返回的 DataFrame |
| `model.differential_expression(groupby=..., group1=..., group2=...)` | 默认 `mode="vanilla"`：`proba_m1`、`proba_m2`、`bayes_factor`，没有 `lfc_*` 和 `is_de_fdr_*` | 返回的 DataFrame |
| `model.history["elbo_train"]`、`["elbo_validation"]` | 训练曲线，教程用来确认收敛 | 不在 adata 里 |

## 要点

- 推荐 `mode="change"`：检验 |LFC| 是否大于 `delta`，避免报出差别显著但很小的基因；`mode="vanilla"` 检验 LFC 是否等于 0（`user-guide/background/differential_expression.md`）。
- 最重要的三列：`proba_de` 接近 1 表示差异表达；`lfc_mean`、`lfc_median` 为正表示在 `idx1` 里上调；`is_de_fdr_0.05` 是按 FDR 0.05 判定的结果，用 `fdr_target` 改水平（`tutorials/scrna/scVI_DE_worm.md`）。
- `weights="importance"` 用来得到 FDR 校准的基因集，只想按 LFC 排序时没有必要；用它时要同时设 `filter_outlier_cells=True`（`scVI_DE_worm.md`）。
- `batch_correction=True` 用来考虑批次效应，只有两群细胞来自有重叠的批次时才有意义（`scVI_DE_worm.md`）。
- `delta` 默认 0.25，`delta=None` 时由数据估计；检出的基因很多是几乎不表达的基因时，把 `pseudocounts` 设成一个小值（例如 1e-6）（`scVI_DE_worm.md`、`api/scvi.model.SCVI.md`）。
- 教程用 `gene_likelihood="nb"`，理由是遵循 Boyeau et al., 2023（`scVI_DE_worm.md` 代码注释）。
- 教程选基因用 `scvi.data.poisson_gene_selection(adata)`，再取 `adata[:, adata.var["highly_variable"]]`。一般取排名前几千个基因；为了让更多基因进入差异分析可以多选，但训练更慢、占用更多 GPU 内存，可能还要调超参数；也可以用 scanpy 或 seurat 的方法（`scVI_DE_worm.md` 的 Note）。

## 文档没说的

- LFC 的方向两页写法相反：教程是 `idx1` 减 `idx2`，背景页的公式是 B 减 A。在 1.5.3 里 `lfc_mean` 的符号和 `log2(scale1) - log2(scale2)` 一致，即教程的说法对（实测）。
- 教程说 `pseudocounts` 默认是 0。1.5.3 里默认是 `None`，由数据估计，结果表的 `pseudocounts` 列不是 0（合成数据上是 1e-10，教程自己的输出是 1.8e-07）（实测）。
- “每个细胞类型内比较两个条件”那段代码（`downstream_analysis_tasks.md`）没有写 `mode`，走默认的 `"vanilla"`，返回的表里没有 `lfc_mean` 和 `is_de_fdr_0.05`；页面接着说用 LFC 和 p 值判断，要这些列需自己加 `mode="change"`（实测）。结果里没有 p 值，只有后验概率和 Bayes factor。
- `delta=None` 在合成数据上估计出 0.1（实测）；页面没有说明估计方法。
- 教程没有解释 `max_epochs=400`、`early_stopping_patience=20` 的取值。
- 提醒：`scvi.data.poisson_gene_selection` 默认读 `.X`、选 4000 个基因（`n_top_genes=4000`），所以 `.X` 必须是原始 count；`.X` 已经标准化时用 `integration/scvi` 卡的选基因写法。
- 提醒：背景页开头标着 “This page is under construction”；它参数表里的 `importance_sampling` 不在 1.5.3 的函数签名里，对应的是 `weights="importance"`。
