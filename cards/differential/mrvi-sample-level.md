---
id: mrvi-sample-level
title: MrVI：样本层面的比较（样本距离、差异表达、差异丰度）
category: differential
class: scvi.external.MRVI
zh: 有很多样本或供者，要在单细胞分辨率上看样本怎样分组、某个样本层面的协变量（疾病状态、处理）在哪些细胞里改变了表达或丰度
en: Many samples or donors, and you want single-cell-resolution sample stratification plus differential expression and abundance linked to a sample-level covariate
input: 原始 count（在 .X 或某个 layer），obs 里有样本 ID 列；用来比较的协变量在同一个样本内取值必须相同
version: 1.5.2（Tahoe 教程为 1.5.0）
tested: "yes | scvi.data.synthetic_iid（800 细胞，100 基因，自己加 8 个样本和一个两水平的样本协变量），scvi-tools 1.5.3，max_epochs 改成 3；骨架全部跑通。Tahoe 教程只在合成数据上跑了 MRVI 的 setup_anndata 和 train 那几行，下载数据、rapids_singlecell、模型库、scib-metrics 的部分没有运行（这个环境没有这些包）"
sources:
  - references/tutorials/scrna/MrVI_tutorial.md
  - references/tutorials/scrna/Tahoe100_mrVI.md
  - references/user-guide/models/mrvi.md
  - references/user-guide/background/differential_abundance.md
  - references/api/scvi.external.MRVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
from scvi.external import MRVI

SAMPLE_KEY = "patient_id"          # target covariate: sample or donor ID
GROUP_KEY = "cell_type"            # obs column used to average the distances
COV_KEY = "Status"                 # sample-level covariate to compare
CONTROL, CASE = "Healthy", "Covid"
```

```python
# Step: register the data, train MrVI, store the sample-unaware latent space u
# Input: adata with raw counts in .X and obs[SAMPLE_KEY]
# Output: trained model, obsm["u"]
# with a nuisance covariate: MRVI.setup_anndata(adata, sample_key=SAMPLE_KEY, batch_key=BATCH_KEY, layer="counts")
MRVI.setup_anndata(adata, sample_key=SAMPLE_KEY)
model = MRVI(adata)
model.train(max_epochs=400)
adata.obsm["u"] = model.get_latent_representation()
```

```python
# Step: sample-by-sample distances, per cell and averaged within each group
# Input: trained model
# Output: xarray Dataset; dists["cell"] and dists[GROUP_KEY]
dists = model.get_local_sample_distances(groupby=GROUP_KEY)
```

```python
# Step: differential expression linked to the sample covariate, for every cell
# Input: trained model; model.sample_info holds one row per sample
# Output: de_res (xarray Dataset), obs["DE_eff_size"]
sample_cov_keys = [COV_KEY]
model.sample_info[COV_KEY] = model.sample_info[COV_KEY].cat.reorder_categories([CONTROL, CASE])
de_res = model.differential_expression(
    sample_cov_keys=sample_cov_keys, store_lfc=True, use_vmap=False
)
adata.obs["DE_eff_size"] = de_res.effect_size.sel(covariate=f"{COV_KEY}_{CASE}").values
```

```python
# Step: differential abundance between the two groups of samples, for every cell
# Input: trained model
# Output: obs["DA_lfc"]; positive means the cell state is enriched in CASE
da_res = model.differential_abundance(sample_cov_keys=sample_cov_keys)
case_log_probs = da_res[f"{COV_KEY}_log_probs"].loc[{COV_KEY: CASE}]
control_log_probs = da_res[f"{COV_KEY}_log_probs"].loc[{COV_KEY: CONTROL}]
adata.obs["DA_lfc"] = (case_log_probs - control_log_probs).values
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | `u`：不含样本和干扰因素的细胞状态；加 `give_z=True` 得到 `z`（含样本效应） | `adata.obsm["u"]` |
| `model.get_local_sample_distances(groupby=...)` | xarray Dataset：`cell`（细胞 × 样本 × 样本）和按组平均的距离矩阵 | 返回的 Dataset |
| `model.differential_expression(sample_cov_keys=..., store_lfc=True)` | 每个细胞的 `beta`、`effect_size`、`pvalue`、`padj`；`store_lfc=True` 时还有 `lfc`、`lfc_std`、`pde`（细胞 × 协变量 × 基因） | `adata.obs[...]`（effect size） |
| `model.differential_abundance(sample_cov_keys=...)` | `log_probs`（细胞 × 样本）和 `<协变量>_log_probs`（细胞 × 协变量取值） | `adata.obs[...]`（两组相减） |
| `model.sample_info` | 每个样本一行的元数据表，差异分析从这里取协变量 | 模型属性 |
| `model.history["elbo_validation"]`、`["elbo_train"]` | 训练曲线，教程用来看是否收敛 | 不在 adata 里 |

## 要点

- 适用于多样本、且各样本之间观测可比（同一种组织或同一个细胞系）的 scRNA-seq 数据，这样单细胞分辨率的估计才准确（`tutorials/scrna/MrVI_tutorial.md`）。
- `sample_key` 是要比较的对象（样本 ID），`batch_key` 是干扰因素（测序批次、处理日期、站点）。COVID 教程数据只来自一个站点，所以没有设 `batch_key`；Tahoe 教程用 `sample_key="sample"`、`batch_key="plate"`、`layer="counts"`（`MrVI_tutorial.md`、`tutorials/scrna/Tahoe100_mrVI.md`、`user-guide/models/mrvi.md`）。
- `u` 对样本和干扰因素都不变；`z` 在 `u` 上加了样本效应，但仍去掉了干扰因素（`MrVI_tutorial.md`）。
- `get_local_sample_distances`：`keep_cell=True` 返回每个细胞自己的样本距离矩阵，`groupby` 返回组内平均；样本很多时用 `keep_cell=False` 省内存（`MrVI_tutorial.md`）。
- 差异表达：对每个细胞，把它在各样本下的 counterfactual 状态对样本协变量做线性回归，返回每个细胞的 effect size 和 p 值；先把类别顺序调成对照在前，系数才对应病例组（`user-guide/models/mrvi.md`、`MrVI_tutorial.md`）。
- `store_lfc=True` 很占内存，必要时通过 `adata` 只分析一部分细胞；多站点数据建议 `add_batch_specific_offsets=True`（`api/scvi.external.MRVI.md`）。
- 差异丰度是两组样本在 `u` 空间的 aggregated posterior 的对数比，正值表示该细胞状态在前一组更多；`sample_cov_keys` 目前只支持离散协变量（`user-guide/models/mrvi.md`、`api/scvi.external.MRVI.md`）。

## 文档没说的

- COVID 教程没有解释 `max_epochs=400`、`use_vmap=False`，也没有解释选 10,000 个高变基因（`flavor="seurat_v3"`）。
- Tahoe 教程的训练写法是 `model.train(max_epochs=400, early_stopping=True, plan_kwargs={"lr": 1e-3, "n_epochs_kl_warmup": 40}, batch_size=512, early_stopping_patience=5, check_val_every_n_epoch=1, datasplitter_kwargs={"external_indexing": [...]})`，页面没有解释任何一个取值；它的 `train_test_split(..., test_size=0.9)` 把 90% 的细胞放进验证集，也没有解释。这段写法在 1.5.3 的合成数据上能跑（实测）。
- 默认 `u` 是 10 维、`z` 是 30 维（实测；`n_latent_u`、`n_latent` 的默认值）。
- 不写 `store_lfc=True` 时，`differential_expression` 的结果只有 `beta`、`effect_size`、`pvalue`、`padj`（实测，和 API 说明一致）。
- 提醒：`model.sample_info` 取每个样本第一个细胞的那一行（读 1.5.3 源码）；协变量在样本内不一致时不会报错，所以先确认它是样本层面的。训练后才加进 `adata.obs` 的协变量，用 `model.update_sample_info(adata)` 更新（`api/scvi.external.MRVI.md`）。
- 提醒：API 说明写着 JAX 版本从 v1.5 起弃用，`scvi.external.MRVI` 现在是 PyTorch 实现；教程里说的 “pytorch backend” 就是直接写 `MRVI(adata)`，没有额外参数。
