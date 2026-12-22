---
id: interpretability-ig
title: 解释 scANVI 的分类：Integrated Gradients 给出每个基因的贡献
category: annotation
class: scvi.model.SCANVI
zh: scANVI 已经能预测细胞类型，想知道模型是靠哪些基因做出判断的（全部细胞或某一类细胞）
en: scANVI already predicts cell types and the genes that drive its predictions are wanted, for all cells or for one class
input: layers["counts"] 里是原始 count，obs 里有批次列和细胞类型列；基因数要少（页面只留 200 个高变基因）；需要另外安装 captum
version: 1.5.2
tested: "no | 环境里没有 captum，model.predict(ig_interpretability=True) 报 ModuleNotFoundError，IG 归因和之后的作图都没有运行。能运行的部分已跑通：scvi.data.synthetic_iid(n_genes=300)，scvi-tools 1.5.3，过滤、选 200 个基因、SCANVI.setup_anndata、建模型、带早停训练 3 轮、取潜空间、UMAP"
sources:
  - references/tutorials/use_cases/interpretability.md
  - references/api/scvi.model.SCANVI.md
  - references/project/installation.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scvi
import seaborn as sns

BATCH_KEY = "batch"          # obs column naming the batch
LABEL_KEY = "str_labels"     # obs column with cell type labels
N_HVG = 200                  # small on purpose, so the attribution step is fast
N_PLOT = 15
```

```python
# Step: filter, then keep a small number of highly variable genes
# Input: adata with layers["counts"], obs[BATCH_KEY]
# Output: adata with N_HVG genes
sc.pp.filter_genes(adata, min_counts=3)
sc.pp.filter_cells(adata, min_counts=3)
sc.pp.highly_variable_genes(
    adata, n_top_genes=N_HVG, subset=True, layer="counts", flavor="seurat_v3", batch_key=BATCH_KEY
)
```

```python
# Step: register the data, build and train scANVI
# Input: adata with layers["counts"], obs[BATCH_KEY], obs[LABEL_KEY]
# Output: trained scANVI model
scvi.model.SCANVI.setup_anndata(
    adata,
    layer="counts",
    batch_key=BATCH_KEY,
    labels_key=LABEL_KEY,
    unlabeled_category="unknown",
)
model = scvi.model.SCANVI(adata)
model.train(
    max_epochs=100,
    early_stopping=True,
    check_val_every_n_epoch=1,
    train_size=0.8,
    validation_size=0.2,
)
```

```python
# Step: Integrated Gradients over all cells, and over the cells of one class
# Input: trained scANVI model (needs the captum package)
# Output: attributions and attributions_class, one row per gene
predictions, attributions = model.predict(ig_interpretability=True)
predictions_class, attributions_class = model.predict(
    indices=np.where(adata.obs[LABEL_KEY] == "Dendritic Cells")[0].tolist(),
    ig_interpretability=True,
)
```

```python
# Step: bar plot of the top genes with a 95% interval of the mean
# Input: attributions
# Output: one figure
df = attributions.head(N_PLOT)
ci = 1.96 * df["attribution_std"] / np.sqrt(df["cells"])
fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5, 2), dpi=200)
sns.barplot(ax=ax, data=df, x="feature", y="attribution_mean", hue="feature", dodge=False)
ax.errorbar(df["feature"].values, df["attribution_mean"].values, yerr=ci, ecolor="black", fmt="none")
plt.tick_params(axis="x", which="major", labelsize=8, labelrotation=90)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.predict(ig_interpretability=True)` | 两个值：预测的类型，和归因表 | `predictions`、`attributions` |
| `attributions` | 每个基因一行，列是 `feature`、`feature_idx`、`modality`、`attribution_mean`、`attribution_std`、`cells`；页面输出里按 `attribution_mean` 从大到小排 | DataFrame |
| `model.predict(indices=[...], ig_interpretability=True)` | 只对指定细胞算的归因表，`cells` 是这些细胞的数目 | `attributions_class` |
| `attributions_class.head(n)`、`.tail(n)` | 页面用前 n 个当正向贡献最大的基因，后 n 个当负向贡献最大的基因 | 用来作图 |
| `model.get_latent_representation()` | 细胞数 × 10 的潜空间（这一页用默认的 `n_latent=10`） | `adata.obsm["X_scANVI"]` |

## 要点

- Integrated Gradients 沿着从基线（通常是 0 或中性输入）到实际输入的路径累加梯度，把模型输出归因到每个输入特征（`tutorials/use_cases/interpretability.md`）。
- scvi-tools 里任何半监督模型都可以用：给 `predict` 传 `ig_interpretability=True`（`interpretability.md`）。`ig_args` 是传给 IntegratedGradients 的参数（`api/scvi.model.SCANVI.md`）。
- 页面特意只选 200 个基因，为了让之后的解释分析算得快（`interpretability.md` 的代码注释）。
- 用 `indices` 可以只对某一类细胞算，得到的重要基因和全部细胞的不同（`interpretability.md`）。
- 页面画误差线用的是 `1.96 * attribution_std / sqrt(cells)`（`interpretability.md`）。
- 页面还演示了两种汇总：每个类型各画前 5 个正向和后 5 个负向基因；把每个类型里 `attribution_mean > 0` 的基因按基因求和，画堆叠条形图（`interpretability.md`）。
- SHAP 归因目前没有在 scvi-tools 里实现，做特征归因用 Integrated Gradients（`interpretability.md`）。

## 文档没说的

- 这一步需要 captum。1.5.3 里没有装 captum 时 `predict(ig_interpretability=True)` 报 `ModuleNotFoundError: Please install captum to use this functionality.`（实测）。安装页把它归在可选依赖 `interpretability` 里（`project/installation.md`），教程页没有提安装。`scvi-new` 环境没有 captum，要先征得同意再装。
- 页面文字说只看 Dendritic Cells 时 S100A4 仍然贡献最大，但页面自己的输出里第一位是 HLA-DPB1，S100A4 排在第 13；全部细胞的表里第一位是 LTB。以输出的表为准。
- 这一页直接用 `SCANVI.setup_anndata` 和 `SCANVI(adata)` 建模型，没有先训练 scVI 再 `from_scvi_model`；页面没有说明原因。
- 页面没有解释 `max_epochs=100`、`early_stopping=True`、`train_size=0.8`、`validation_size=0.2`，也没有说明归因时实际用的基线是什么。
- API 的文档字符串把 `ig_interpretability` 写成 “integrated circuits interpretability”；源码里调用的是 `captum.attr.IntegratedGradients`（实测，读 1.5.3 源码），和教程的说法一致。
- 不传 `ig_interpretability` 时 `predict()` 只返回一个 numpy 数组（实测），传了才返回两个值，接收结果的写法不同。
- 提醒：归因表里的数值是模型分类时各基因的贡献，不是差异表达的效应量，两者不要混用。
