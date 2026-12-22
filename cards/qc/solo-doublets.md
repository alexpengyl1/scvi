---
id: solo-doublets
title: Solo：用训练好的 scVI 模型检测双细胞
category: qc
class: scvi.external.SOLO
zh: 已经有（或反正要训练）scVI 模型，要给每个细胞一个双细胞概率；数据很大时也适用
en: An scVI model exists (or will be trained anyway) and you want a doublet probability for every cell; also suited to very large datasets
input: 一个训练好的 scVI 模型，它的 adata 只登记了原始 count，最多再加一个 batch_key（每个类别是一条 lane）
version: 页面未注明
tested: "yes | scvi.data.synthetic_iid（600 细胞，100 基因，2 个批次），scvi-tools 1.5.3，scVI 和 Solo 的 max_epochs 都改成 3；骨架全部跑通，另外试了没有批次的模型、不写 restrict_to_batch、登记了协变量的模型、用 layer 登记的模型、predict 的各个选项。合成数据上的分数本身没有意义"
sources:
  - references/user-guide/models/solo.md
  - references/api/scvi.external.SOLO.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import pandas as pd
import scvi

BATCH_KEY = "batch"                # one category per lane
```

```python
# Step: train scVI on counts, with the lane as batch
# Input: adata with raw counts in .X and obs[BATCH_KEY]
# Output: trained scVI model
scvi.model.SCVI.setup_anndata(adata, batch_key=BATCH_KEY)
vae = scvi.model.SCVI(adata)
vae.train()
```

```python
# Step: run Solo on one lane
# Input: trained scVI model
# Output: DataFrame with columns "doublet" and "singlet", one row per cell of that lane
solo_batch_1 = scvi.external.SOLO.from_scvi_model(vae, restrict_to_batch="batch 1")
solo_batch_1.train()
solo_batch_1.predict()
```

```python
# Step: run Solo once per lane and collect the scores
# Input: trained scVI model
# Output: obs["solo_doublet_score"], obs["solo_prediction"]
doublet_tables = []
for batch in adata.obs[BATCH_KEY].unique():
    solo = scvi.external.SOLO.from_scvi_model(vae, restrict_to_batch=batch)
    solo.train()
    doublet_tables.append(solo.predict())
doublets = pd.concat(doublet_tables)
adata.obs["solo_doublet_score"] = doublets.loc[adata.obs_names, "doublet"]
adata.obs["solo_prediction"] = doublets.loc[adata.obs_names].idxmax(axis=1)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `solo.predict()` | 每个细胞是 doublet、singlet 的概率（`soft=True`） | `adata.obs["solo_doublet_score"]` |
| `solo.predict(soft=False)` | 每个细胞的类别标签 | `adata.obs["solo_prediction"]` |
| `solo.predict(include_simulated_doublets=True)` | 连模拟出来的双细胞一起返回 | 返回的 DataFrame |
| `scvi.external.SOLO.from_scvi_model(vae, doublet_ratio=2)` | Solo 模型；`doublet_ratio` 是模拟双细胞数相对细胞数的倍数 | 变量 |

## 要点

- 流程：从训练好的 scVI 出发，把随机两个细胞的 count 相加模拟双细胞，用 scVI 的 encoder 把它们编码，再在潜空间上训练一个分类器；每个真实细胞的双细胞分数就是分类器给出的概率（`user-guide/models/solo.md`）。
- 优点：可以直接用已训练的 scVI 模型；能处理一百万以上细胞的数据。局限：如果只是为了检测双细胞，它比别的方法慢（`solo.md`）。
- Solo 应当一次只在一条 lane 的数据上训练。scVI 是多批次训练的也可以用，但要对每个批次各建一次、各跑一次，每次换一个 `restrict_to_batch`（`api/scvi.external.SOLO.md` 的 Notes）。
- 传入的 scVI 模型只能登记 count 数据和可选的 `batch_key`；额外的 categorical、continuous 协变量目前不支持（`api/scvi.external.SOLO.md`）。
- `doublet_ratio`（默认 2）控制模拟多少双细胞（`solo.md`、`api/scvi.external.SOLO.md`）。
- `SOLO.train` 的默认值：`max_epochs=400`、`lr=0.001`、`early_stopping=True`、`early_stopping_patience=30`，早停看 `validation_loss`（`api/scvi.external.SOLO.md`）。

## 文档没说的

- 用户指南的 Tutorials 一栏写着 “Work in progress”，没有教程；骨架的单批次写法来自 API 文档字符串里的例子，按批次循环那一块是照 Notes 的说法自己拼的。
- 文档没有给双细胞分数的阈值，也没有说该在 QC 的哪一步运行。
- `predict()` 返回的表有 `doublet`、`singlet` 两列，每行和为 1，行名是该批次细胞的 `obs_names`；`predict(soft=False)` 返回一个取值为 `"doublet"` 或 `"singlet"` 的 Series（实测）。
- 多批次模型不写 `restrict_to_batch` 不报错，只给警告 “Solo should only be trained on one lane of data using `restrict_to_batch`. Performance may suffer.”（实测）。
- scVI 登记了 `categorical_covariate_keys` 时，`from_scvi_model` 报 `ValueError: Initializing a SOLO model from SCVI with registered categorical covariates is currently unsupported.`（实测）。
- 用 `layer="counts"` 登记的 scVI 模型可以直接传给 `from_scvi_model`（实测）。
- `solo.history` 只有 `validation_loss`、`train_loss_epoch`、`train_loss_step`（实测）。
- 提醒：整合用的 scVI 模型如果登记了其他协变量，就不能拿来建 Solo，需要另训一个只有 count 和 `batch_key` 的 scVI。
- 提醒：`batch_key` 的每个类别应当对应一条 lane（一次上机捕获）；批次列是供者或条件而不是 lane 时，`restrict_to_batch` 就做不到“一次一条 lane”。
