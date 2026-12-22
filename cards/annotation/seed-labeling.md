---
id: seed-labeling
title: 种子标注：只有少数确定的细胞，用 scANVI 标注其余细胞
category: annotation
class: scvi.model.SCANVI
zh: 没有带标签的参考数据，只能靠 marker 基因挑出每种类型里最有把握的少数细胞当种子，再让 scANVI 把标签传给全部细胞
en: No labelled reference is available; a few confident cells per type are picked with marker genes as seeds and scANVI transfers their labels to all other cells
input: 原始 count 在 .X；每种细胞类型有一组正向和负向 marker 基因；页面的数据批次效应很小，所以没有登记批次
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，marker 组用模拟基因名拼的，scvi-tools 1.5.3，scVI 训练 3 轮、scANVI 训练 2 轮；打分、取种子、登记、scVI、scANVI、predict、UMAP 全部跑通；下载 purified PBMC 数据没有运行"
sources:
  - references/tutorials/scrna/seed_labeling.md
  - references/api/scvi.model.SCANVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import numpy as np
import scanpy as sc
import scvi

N_SEED = 50                # seed cells taken per cell type
GENE_SETS = {              # later entries overwrite earlier ones when a cell is picked twice
    "CD8 Naive T cell": {"positive": ["CD8B", "CCR7"], "negative": ["CD4"]},
    "CD4 Memory T cell": {"positive": ["S100A4"], "negative": ["IL2RA", "FOXP3", "TNFRSF18", "CCR7"]},
}
gene_subset = sorted({g for s in GENE_SETS.values() for genes in s.values() for g in genes})
```

```python
# Step: normalised, scaled copy of the marker genes, used only for scoring
# Input: adata with raw counts in .X
# Output: normalized (cells x marker genes, mean 0 and sd 1 per gene); adata is unchanged
normalized = adata.copy()
sc.pp.normalize_total(normalized, target_sum=1e4)
sc.pp.log1p(normalized)
normalized = normalized[:, gene_subset].copy()
sc.pp.scale(normalized)
```

```python
# Step: score = sum of positive markers minus sum of negative markers; top N_SEED cells become seeds
# Input: normalized, GENE_SETS
# Output: adata.obs["seed_labels"], "Unknown" for all other cells
def get_cell_mask(normalized_adata, gene_set):
    score = np.zeros(normalized_adata.n_obs)
    for gene in gene_set["positive"]:
        score += np.array(normalized_adata[:, gene].X).flatten()
    for gene in gene_set["negative"]:
        score -= np.array(normalized_adata[:, gene].X).flatten()
    mask = np.zeros(normalized_adata.n_obs)
    mask[score.argsort()[-N_SEED:]] = 1
    return mask.astype(bool)

seed_labels = np.array(adata.n_obs * ["Unknown"], dtype=object)
for cell_type, gene_set in GENE_SETS.items():
    seed_labels[get_cell_mask(normalized, gene_set)] = cell_type
adata.obs["seed_labels"] = seed_labels
```

```python
# Step: scVI with the seed labels registered, then scANVI, then labels for every cell
# Input: adata with raw counts in .X and obs["seed_labels"]
# Output: obsm["X_scANVI"], obs["C_scANVI"]
scvi.model.SCVI.setup_anndata(adata, batch_key=None, labels_key="seed_labels")
scvi_model = scvi.model.SCVI(adata, n_latent=30, n_layers=2)
scvi_model.train(100)
scanvi_model = scvi.model.SCANVI.from_scvi_model(scvi_model, "Unknown")
scanvi_model.train(25)
adata.obsm["X_scANVI"] = scanvi_model.get_latent_representation(adata)
adata.obs["C_scANVI"] = scanvi_model.predict(adata)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `adata.obs.seed_labels.value_counts()` | 每种类型的种子细胞数和 `Unknown` 的数目，用来检查种子 | 打印 |
| `scanvi_model.get_latent_representation(adata)` | 细胞数 × 30 的潜空间 | `adata.obsm["X_scANVI"]` |
| `scanvi_model.predict(adata)` | 全部细胞预测的类型 | `adata.obs["C_scANVI"]` |
| `sc.pl.umap(adata, color=["labels", "C_scANVI"])` | 页面用数据自带的真实标签和预测并排看效果 | 图 |

## 要点

- 适用情况：只有少数细胞有可靠标签，要标注其余没有标签的细胞（`tutorials/scrna/seed_labeling.md`）。
- 打分需要标准化数据，scVI 和 scANVI 不需要，所以打分在数据的副本上做，原来的 adata 保持 count（`seed_labeling.md`）。
- 每种类型的得分是正向 marker 的表达之和减去负向 marker 的表达之和（log 标准化后再 scale 到均值 0、标准差 1），取全数据里得分最高的 50 个细胞当种子（`seed_labeling.md`）。
- 页面没有登记批次（`batch_key=None`），理由是这些细胞本来就没有多少批次效应；种子标签用 `labels_key` 登记（`seed_labeling.md`）。
- 登记 scVI 时已经给了 `labels_key`，所以 `from_scvi_model` 只需再给未标注类别的名字（`seed_labeling.md`、`api/scvi.model.SCANVI.md`）。
- 页面的结果：CD4 和 CD8 T 细胞容易分开；调节性 CD4 T 细胞有时被错分成 CD4 Naive，属于少数情况；页面认为仔细选择分类器的超参数可能得到更好的结果（`seed_labeling.md`）。

## 文档没说的

- 页面没有解释 `n_latent=30, n_layers=2`、scVI 训练 100 轮、scANVI 训练 25 轮、每类 50 个种子的理由。
- 页面建标签数组用的是 `np.array(n * ["Unknown"])`，数组的字符串宽度固定为 7，之后写入的类型名被截成 7 个字符；页面自己的输出里就是 `CD4 Reg`、`CD4 Nai`、`CD4 Mem`、`CD8 Nai`（实测复现）。骨架里加了 `dtype=object` 来避免，这是和页面唯一不同的一处；页面的两个函数在骨架里合成了一个，算法不变。
- 一个细胞被两种类型同时选中时，后写入的类型覆盖先写入的，被覆盖的类型种子数会少于 50（实测）。用 `value_counts()` 检查，顺序由 `GENE_SETS` 的先后决定。
- scVI 登记时没有给 `labels_key`，`from_scvi_model` 又不写 `labels_key` 时报 `ValueError: A labels_key is necessary as the scVI model was initialized without one.`（实测）。
- 这一页没有写 `layer`，模型直接用 `.X`，所以 `.X` 必须是原始 count；数据里 count 在 `layers["counts"]` 时加 `layer="counts"`（参数见 `api/scvi.model.SCVI.md`）。
- 骨架里的 `GENE_SETS` 只列了页面四组 marker 中的两组作例子，完整的四组在 `seed_labeling.md`。
- 提醒：有多个批次时把 `batch_key=None` 换成批次列，页面不登记批次只是因为那份数据批次效应小。
