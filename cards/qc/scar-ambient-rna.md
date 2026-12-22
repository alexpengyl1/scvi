---
id: scar-ambient-rna
title: scAR：去除环境 RNA（ambient RNA）
category: qc
class: scvi.external.SCAR
zh: 液滴法数据里要去掉环境 RNA 的信号，得到去噪后的 count 矩阵；手上有未过滤的全部液滴（raw_feature_bc_matrix）
en: Droplet-based data where ambient RNA must be removed to obtain denoised counts, and the unfiltered droplets (raw_feature_bc_matrix) are available
input: 过滤后的细胞 adata 和未过滤的全部液滴 raw_adata，两者的 .X 都是原始 count，基因名一致
version: 页面未注明
tested: "yes | 细胞用 scvi.data.synthetic_iid（600 细胞，2000 基因），另外自己生成 3000 个每个 2 到 4 个 count 的空液滴，写成 h5ad 再读入；scvi-tools 1.5.3，训练 3 轮，骨架全部跑通。两处和卡片不同：prob 用 0.99（0.995 在这份合成数据上报 Too few emptydroplets），max_epochs=3。用户指南的 Option 2（kneeplot）没有运行"
sources:
  - references/user-guide/models/scar.md
  - references/api/scvi.external.SCAR.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import anndata
import scvi

BATCH_KEY = "batch"
FILTERED_H5AD = "filtered.h5ad"    # cells, from filtered_feature_bc_matrix
RAW_H5AD = "raw.h5ad"              # all droplets, from raw_feature_bc_matrix
```

```python
# Step: read the cells and all droplets
# Input: the two files
# Output: adata (cells), raw_adata (all droplets)
adata = anndata.read_h5ad(FILTERED_H5AD)
raw_adata = anndata.read_h5ad(RAW_H5AD)
```

```python
# Step: register the data and estimate the ambient profile from cell-free droplets
# Input: adata, raw_adata
# Output: adata.varm["ambient_profile"], genes x 1
scvi.external.SCAR.setup_anndata(adata, batch_key=BATCH_KEY)
scvi.external.SCAR.get_ambient_profile(adata, raw_adata=raw_adata, prob=0.995)
```

```python
# Step: build scAR with that profile and train
# Input: adata.varm["ambient_profile"]
# Output: trained model
vae = scvi.external.SCAR(adata, ambient_profile="ambient_profile")
vae.train()
```

```python
# Step: store the latent space and the denoised counts
# Input: trained model
# Output: obsm["X_scAR"], layers["denoised"]
adata.obsm["X_scAR"] = vae.get_latent_representation()
adata.layers["denoised"] = vae.get_denoised_counts()
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `scvi.external.SCAR.get_ambient_profile(adata, raw_adata=..., prob=0.995)` | 每个基因在环境 RNA 里的比例，基因数 × 1 | `adata.varm["ambient_profile"]` |
| `vae.get_denoised_counts()` | 去掉环境信号后的 count，细胞 × 基因的 ndarray | `adata.layers["denoised"]` |
| `vae.get_latent_representation()` | 潜空间，默认 15 维 | `adata.obsm["X_scAR"]` |

## 要点

- scAR（single-cell Ambient Remover）用来去除液滴法单细胞组学数据里的环境信号，移植自 Novartis 的原始实现，结构和参数与之对应（`user-guide/models/scar.md`、`api/scvi.external.SCAR.md`）。
- 环境谱的估计方法一 `get_ambient_profile`：思路来自 EmptyDrops，假设无细胞液滴服从多项分布。先用 raw_adata 的全部液滴求平均得到初始谱，检验每个液滴是否符合这个分布（概率高的视为无细胞液滴），用找到的无细胞液滴重新算谱，这样重复若干轮（`iterations`，默认 3），结果存在 `adata.varm`（`scar.md`）。
- 方法二是画 kneeplot：按液滴总 count 自己定阈值分出 “cell-free droplets”，对这些液滴求和并归一化得到环境谱，再作为 DataFrame 或数组传给 `ambient_profile`（`scar.md`）。
- `adata` 用 filtered_feature_bc_matrix，`raw_adata` 用 raw_feature_bc_matrix；建议先过滤基因以节省内存；内存不够时调大 `n_batch`；`min_raw_counts`（默认 2）会先去掉总 count 太低的液滴（`api/scvi.external.SCAR.md`）。
- `sparsity`（默认 0.9）是预期真实信号的稀疏程度，因数据而异：只用高变基因时应设低一些，用未过滤的全部基因时设高一些（`api/scvi.external.SCAR.md`）。
- 默认参数和 scVI 不同：`gene_likelihood="b"`（binomial）、`n_hidden=150`、`n_latent=15`、`n_layers=2`、`dropout_rate=0.0`（`api/scvi.external.SCAR.md`）。

## 文档没说的

- 文档里的写法 `get_ambient_profile(adata=adata, raw_adata=raw_adata, prob=0.995)` 在 1.5.3 报 `TypeError: SCAR.get_ambient_profile() got an unexpected keyword argument 'adata'`：第一个参数现在叫 `self_or_adata`。把 adata 作为位置参数传入就可以，骨架已经这样改（实测）。
- 两处文档的例子不一样：用户指南写 `SCAR(adata, ambient_profile="ambient_profile")`，API 文档字符串写 `SCAR(adata)`。不传 `ambient_profile` 时模型用 `adata.X` 各基因的总和占比当环境谱，不会去读 `varm["ambient_profile"]`（实测）。要用估计出来的谱必须按用户指南的写法传入。
- 找到的无细胞液滴少于 50 个时报 `Exception: Too few emptydroplets. Lower the prob parameter`（实测，合成数据在 `prob=0.995` 时出现，降到 0.99 通过）。页面没有说 `prob` 该怎么选。
- `get_denoised_counts()` 返回整数值的 float32 矩阵，带随机取整，两次调用结果不完全相同；没有细胞的去噪后总 count 超过原来的总 count（实测）。
- 默认的 `vae.train()` 不记录验证集指标，`vae.history` 只有 `train_loss`、`elbo_train` 等训练项（实测）。
- 用户指南的 Tutorials 一栏写着 “Work in progress”；页面没有解释 `prob=0.995` 以及 `batch_key` 在这个模型里的作用。
- 提醒：不传 `ambient_profile` 的那条路径读的是 `adata.X` 而不是登记的 layer（读 1.5.3 源码 `scvi/external/scar/_model.py`），`.X` 不是原始 count 时结果会不对。
- 提醒：`get_ambient_profile` 读 `raw_adata.X`，并且只保留 `adata.var_names` 里有的基因；先确认两个对象的基因名一致、`.X` 都是原始 count。
