---
id: contrastivevi
title: contrastiveVI：把处理组特有的变化和与对照共有的变化分开
category: differential
class: scvi.external.ContrastiveVI
zh: 有对照细胞和处理（扰动、疾病）细胞，处理细胞的分群被细胞周期这类两组共有的变化盖住时用
en: You have control and perturbed (or diseased) cells, and variation shared with controls such as cell cycle hides the perturbation-specific structure
input: 原始 count 在某个 layer（教程里叫 layers["count"]）；obs 里有一列能分出对照细胞和处理细胞
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（800 细胞，100 基因，把一个标签当作对照），scvi-tools 1.5.3，max_epochs 改成 3；骨架全部跑通（画图用 Agg 后端），另外试了用户指南里的 background 表示、get_normalized_expression、get_salient_normalized_expression、differential_expression。教程的 Norman 2019 数据（4.18 GB）没有下载"
sources:
  - references/tutorials/scrna/contrastiveVI_tutorial.md
  - references/user-guide/models/contrastivevi.md
  - references/api/scvi.external.ContrastiveVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import numpy as np
import scanpy as sc
import scvi

COUNT_LAYER = "count"
CONDITION_KEY = "gene_program"     # obs column separating control from perturbed cells
CONTROL = "Ctrl"
```

```python
# Step: register the data and build contrastiveVI
# Input: adata with raw counts in layers[COUNT_LAYER]
# Output: untrained model
scvi.external.ContrastiveVI.setup_anndata(adata, layer=COUNT_LAYER)
contrastive_vi_model = scvi.external.ContrastiveVI(
    adata, n_salient_latent=10, n_background_latent=10, use_observed_lib_size=False
)
```

```python
# Step: say which cells are background (control) and which are target, then train
# Input: obs[CONDITION_KEY]
# Output: trained model
background_indices = np.where(adata.obs[CONDITION_KEY] == CONTROL)[0]
target_indices = np.where(adata.obs[CONDITION_KEY] != CONTROL)[0]
contrastive_vi_model.train(
    background_indices=background_indices,
    target_indices=target_indices,
    early_stopping=True,
    max_epochs=500,
)
```

```python
# Step: salient representation of the perturbed cells, then UMAP
# Input: trained model
# Output: perturbed_adata.obsm["salient_rep"], obsm["X_umap"]
perturbed_adata = adata[adata.obs[CONDITION_KEY] != CONTROL].copy()
perturbed_adata.obsm["salient_rep"] = contrastive_vi_model.get_latent_representation(
    perturbed_adata, representation_kind="salient"
)
sc.pp.neighbors(perturbed_adata, use_rep="salient_rep")
sc.tl.umap(perturbed_adata)
sc.pl.umap(perturbed_adata, color=[CONDITION_KEY])
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | salient 表示（默认），处理细胞特有的变化 | `adata.obsm["X_cvi_salient"]` |
| `model.get_latent_representation(representation_kind="background")` | background 表示，对照和处理共有的变化 | `adata.obsm["X_cvi_background"]` |
| `model.get_normalized_expression()` | 字典，`"background"`（salient 置 0 后解码）和 `"salient"`（带上 salient 解码）各一张表 | 返回的 dict |
| `model.get_salient_normalized_expression()` | 只有 salient 那张表 | 返回的 DataFrame |
| `model.differential_expression(groupby=..., group1=..., group2=...)` | 差异表达表，默认用 salient 标准化表达 | 返回的 DataFrame |

## 要点

- 需要一个 target 群体（处理、扰动、疾病）和一个 background 群体（对照）；模型把 target 里富集的变化和两者共有的变化分开（`user-guide/models/contrastivevi.md`）。
- 两组潜变量：background 变量在所有细胞里都起作用；salient 变量只在处理细胞里起作用，对照细胞固定为 0。所有细胞共用一个 decoder，所以共有的模式进入 background，剩下的处理特有的变化进入 salient（`tutorials/scrna/contrastiveVI_tutorial.md`）。
- 训练前必须给出 `background_indices` 和 `target_indices`；两类细胞各自划分训练、验证、测试集，每个 minibatch 含一批 background 和一批 target（`contrastivevi.md`）。
- 教程里 salient 表示不受细胞周期影响，处理细胞按 gene program 分开；处理细胞的可视化和聚类通常用 salient 表示（`contrastiveVI_tutorial.md`、`contrastivevi.md`）。
- `differential_expression` 默认用 salient 标准化表达；给了 `target_idx` 时，完全在 target 内的比较用 salient，target 之外的比较退回 background 解码的表达（`contrastivevi.md`）。
- 局限：background 和 target 要自己事先定好；salient 空间是相对于所给 background 而言的，重要的 target 变化如果对照里也有，可能分不到 salient 里；单个潜变量维度不保证能单独解释（`contrastivevi.md`）。
- `wasserstein_penalty`（默认 0）是可选的惩罚项，用来进一步阻止对照细胞的变化进入 salient 空间（`contrastivevi.md`、`api/scvi.external.ContrastiveVI.md`）。

## 文档没说的

- 教程没有解释 `n_salient_latent=10, n_background_latent=10`（这两个就是 1.5.3 的默认值）、`use_observed_lib_size=False`（默认是 `True`）和 `max_epochs=500`。
- 对照细胞调用 `get_latent_representation()` 得到的 salient 值不是 0（实测）：用户指南说的置 0 发生在解码之前。教程只取处理细胞的 salient 表示，照这个做法用。
- `ContrastiveVI.differential_expression` 的默认 `mode` 是 `"change"`，和 `SCVI.differential_expression` 的默认 `"vanilla"` 不同（实测，1.5.3 的函数签名）。
- `model.history` 里除了常见的 ELBO 各项还有 `wasserstein_loss_sum_train`、`wasserstein_loss_sum_validation`（实测）。
- 提醒：教程数据的 count 层叫 `"count"`（单数），其他教程多用 `"counts"`；`.X` 是 log 标准化值，模型不用它。
- 提醒：教程里 `perturbed_adata` 是 adata 的视图，往视图的 `.obsm` 写入时 anndata 会把它变成副本并给出警告；骨架里直接加了 `.copy()`。
