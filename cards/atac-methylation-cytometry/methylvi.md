---
id: methylvi
title: methylVI：单细胞甲基化（scBS-seq）的整合，附 methylANVI
category: atac-methylation-cytometry
class: scvi.external.METHYLVI
zh: 单细胞亚硫酸氢盐测序数据来自不同的实验方案或批次，要整合到同一个潜空间；有部分细胞标签时可以用 methylANVI 预测其余细胞
en: Single-cell bisulfite sequencing data come from different protocols or batches and must be integrated into one latent space; with partial labels, methylANVI predicts the remaining cells
input: MuData，每种甲基化背景（如 mCG、mCH）一个模态，每个模态有 cov 层（区域内测到的胞嘧啶总数）和 mc 层（其中甲基化的个数）；批次或方案是模态 obs 里的一列
version: 1.5.2
tested: "yes | 自己按二项分布造的 mc 和 cov 计数（400 细胞，mCG 和 mCH 各 120 个区域，两种 Protocol），scvi-tools 1.5.3，训练 2 轮，骨架三块原样跑通；get_normalized_methylation、differential_methylation 和 METHYLANVI 另外试跑；教程的真实数据没有下载"
sources:
  - references/tutorials/scbs/MethylVI_batch.md
  - references/user-guide/models/methylvi.md
  - references/user-guide/models/methylanvi.md
  - references/api/scvi.external.METHYLVI.md
  - references/api/scvi.external.METHYLANVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi
from scvi.external import METHYLVI

CONTEXTS = ["mCG", "mCH"]      # one modality per methylation context
COVARIATE_KEY = "Protocol"     # obs column of the mCG modality: sequencing protocol
LABEL_KEY = "CoarseType"       # obs column used only to colour the UMAP
```

```python
# Step: register the MuData, build and train methylVI
# Input: mdata; every context has layers["mc"] and layers["cov"]
# Output: trained model
METHYLVI.setup_mudata(
    mdata,
    mc_layer="mc",
    cov_layer="cov",
    methylation_contexts=CONTEXTS,
    categorical_covariate_keys=[COVARIATE_KEY],
    modalities={"categorical_covariate_keys": "mCG"},
)
model = METHYLVI(
    mdata,
    n_latent=20,
)
model.train(max_epochs=500, early_stopping=True)
```

```python
# Step: latent space, neighbours and UMAP on the MuData
# Input: trained model
# Output: mdata.obsm["methylVI"], mdata.obsm["X_umap"]
mdata.obsm["methylVI"] = model.get_latent_representation()
sc.pp.neighbors(mdata, use_rep="methylVI")
sc.tl.umap(mdata)
sc.pl.umap(mdata, color=[f"mCG:{COVARIATE_KEY}", f"mCG:{LABEL_KEY}"])
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 细胞数 × `n_latent` 的 z（教程设 20） | `mdata.obsm["methylVI"]` |
| `model.get_normalized_methylation()` | 每个区域的甲基化水平估计；返回字典，每种背景一个 DataFrame | 变量 |
| `model.differential_methylation(groupby=..., group1=...)` | 差异甲基化；返回字典，每种背景一张表 | 变量 |
| `model.history["elbo_train"]`、`["elbo_validation"]` | 训练曲线 | 不在 mdata 里 |
| `METHYLANVI(...).predict()` | methylANVI 预测的细胞类型 | `mdata.obs["methylanvi_prediction"]` |

## 要点

- 输入是按预先定义的区域（例如 gene body）汇总的计数；CpG 和非 CpG（CpH）甲基化的调控作用不同，所以分成两个模态。教程数据用 ALLCools 从 ALLC 文件汇总（`tutorials/scbs/MethylVI_batch.md`）。
- methylVI 直接对“覆盖度”和“甲基化的胞嘧啶数”建模，所以每个模态都要有这两个层，用 `cov_layer` 和 `mc_layer` 指明；`methylation_contexts` 列出要一起建模的模态（`MethylVI_batch.md`）。
- 协变量所在的模态用 `modalities` 字典指明；两个模态的 obs 里都有这一列时任选一个（`MethylVI_batch.md` 的 Note）。
- 教程把测序方案作为 `categorical_covariate_keys` 交给模型，用来去掉 snmC-seq2 和 snm-3C-seq 两种方案之间的批次效应（`MethylVI_batch.md`）。
- `n_latent=20` 是照 methylVI 论文的设置（`MethylVI_batch.md`）；默认值是 10（`api/scvi.external.METHYLVI.md`）。
- 似然是 Beta-Binomial：给定覆盖度，甲基化个数由区域的甲基化水平和区域的离散度决定（`user-guide/models/methylvi.md`）。
- methylANVI 是 methylVI 的半监督版本（相当于 scANVI 对 scVI），多一个标签列和 `unlabeled_category`，训练后用 `predict()` 给未标注细胞预测类型；它还没有教程（`user-guide/models/methylanvi.md`）。

## 文档没说的

- 页面只说“用早停训练”，没有解释 `max_epochs=500`。`METHYLVI.train` 的 `early_stopping` 默认是 `False`（`api/scvi.external.METHYLVI.md`），所以要显式写出来。
- 教程登记的协变量列是 `Protocol`，画图用的却是 `mCG:Platform`；页面没有说明这两列的关系。
- `get_normalized_methylation()` 和 `differential_methylation()` 都返回按背景分开的字典；`groupby` 要写 `mdata.obs` 里带模态前缀的列名（如 `"mCG:CoarseType"`），之前先 `mdata.pull_obs()`（实测）。
- API 文档里 `setup_mudata` 示例写的 `methylation_modalities=` 报 `TypeError`，参数名是 `methylation_contexts`；示例里 `batch_key="Platform", modalities={"batch_key": "mCG"}` 这种用 `batch_key` 的写法可以训练（实测）。
- METHYLANVI 在 1.5.3：登记了 `categorical_covariate_keys` 时，`train()` 报 `AttributeError: 'METHYLANVAE' object has no attribute 'encode_covariates'`；改用 `batch_key` 或不加协变量时，训练和 `predict()` 都正常（实测）。
- `sc.pp.neighbors`、`sc.tl.umap`、`sc.pl.umap` 可以直接作用在 MuData 上（实测，scanpy 1.13.1，mudata 0.4.2）。
- 提醒：试跑用的是模拟计数，只说明代码能运行，不说明整合效果。
