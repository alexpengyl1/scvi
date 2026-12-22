---
id: minification
title: Minification：用潜变量后验参数代替 count，缩小数据
category: saving-sharing
class: scvi.model.SCVI
zh: 模型已经训练好，想把随模型保存或分享的数据变小（例如上传模型库之前），之后只做不需要原始 count 的分析
en: After training, to shrink the data saved or shared with a model (for example before uploading to a hub) when later analyses do not need the raw counts
input: 训练好的模型和它的完整 adata（骨架从 save_anndata=True 保存的模型文件夹读起）
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid(n_genes=1000, batch_size=2000)，scvi-tools 1.5.3，训练 2 轮，骨架四块全部跑通，adata.h5ad 从 67 MB 降到 7 MB（数据带 .raw 时是 98 MB 降到 7 MB）；另外逐个试了 minified 模型上哪些方法能用"
sources:
  - references/tutorials/use_cases/minification.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scvi

MODEL_DIR = "scvi_model"                  # saved earlier with save_anndata=True
MINIFIED_DIR = "scvi_model_minified"
```

```python
# Step: load the model together with its saved data
# Input: MODEL_DIR containing model.pt and adata.h5ad
# Output: model with the full data in model.adata
model = scvi.model.SCVI.load(MODEL_DIR)
```

```python
# Step: store the latent posterior parameters, then minify
# Input: trained model with full data
# Output: model.adata is a new, minified AnnData (counts emptied); the original object is unchanged
qzm, qzv = model.get_latent_representation(give_mean=False, return_dist=True)
model.adata.obsm["X_latent_qzm"] = qzm
model.adata.obsm["X_latent_qzv"] = qzv
model.minify_adata()
```

```python
# Step: save the model with its minified data and load it back
# Input: minified model
# Output: MINIFIED_DIR/model.pt and a much smaller MINIFIED_DIR/adata.h5ad
model.save(MINIFIED_DIR, overwrite=True, save_anndata=True)
loaded_model = scvi.model.SCVI.load(MINIFIED_DIR)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.minify_adata()` | 新的 minified AnnData，细胞数和基因数不变，`.X`、`layers["counts"]` 清空，`.raw` 为 `None` | `model.adata` |
| `model.minified_data_type` | `"latent_posterior_parameters"`；没有 minify 时是 `None` | 同时写在 `model.adata.uns["_scvi_adata_minify_type"]` |
| `scvi.data._utils._is_minified(model.adata)` | 数据是否 minified | 返回布尔值 |
| `model.adata.obsm["scvi_latent_qzm"]`、`["scvi_latent_qzv"]` | 缓存的潜变量后验均值和方差 | minified 的 adata 里 |
| `model.adata.obs["observed_lib_size"]` | 预先算好的每个细胞的总 count，推断时代替 count 使用 | minified 的 adata 里 |
| `scvi.model.SCVI.load(MODEL_DIR, adata=full_adata)` | 用完整数据读回模型，相当于撤销 minification | 变量 |

## 要点

- Minification 是用训练好的模型估计出的潜变量后验参数代替 count。好处：数据在硬盘和内存里更小；传输、上传、下载更顺；可以跳过编码器，省计算（`tutorials/use_cases/minification.md`）。
- 训练之后的多数分析并不需要完整的 count，只需要模型权重和预先算好的 embedding；个别需要 count 的方法在 minified 数据上调用时会给出提示（`minification.md`）。
- 也可以用潜变量后验和解码器估计原始 count，这是近似，不等于真实 count（`minification.md`）。
- 不是原地修改：`model.adata` 被换成一个新的对象，原来的 AnnData 不变（`minification.md`；`api/scvi.model.SCVI.md` 的 Notes）。
- 教程数据（18,641 个细胞 × 1,200 个基因）的 `adata.h5ad` 从 212 MB 变成 8 MB；`get_likelihood_parameters` 的耗时是 186 ms 对 180 ms，教程自己说速度差别不大（`minification.md`）。
- 撤销的办法是用没有 minify 的数据重新读模型，或者用任何与模型兼容的完整数据（`minification.md`）。
- 不是所有模型都支持：只有继承 `BaseMinifiedModeModelClass` 的模型有 `minify_adata()`；不支持的模型用 minified 数据读取时报 `The MyModel model currently does not support minified data.`（`minification.md`）。

## 文档没说的

- 教程正文写缓存的键是 `_scvi_latent_qzm`、`_scvi_latent_qzv`，文库大小列是 `_scvi_observed_lib_size`；1.5.3 里实际是 `scvi_latent_qzm`、`scvi_latent_qzv` 和 `observed_lib_size`（实测，和教程自己打印出来的输出一致）。
- 教程正文说目前只支持一种 minification，API 里 `minify_adata` 有两个取值：默认的 `"latent_posterior_parameters"` 和 `"latent_posterior_parameters_with_counts"`（后者把原始 count 留在 `.X`；实测 `.X` 仍有非零值）。
- minified 模型上能用的：`get_latent_representation`（结果和 minify 前相同）、`get_normalized_expression`、`get_likelihood_parameters`、`differential_expression`、`posterior_predictive_sample`。报 `ValueError: ... currently does not support minified data` 的：`get_elbo`、`get_reconstruction_error`、`get_marginal_ll`、`train`（均为实测，SCVI）。
- 没有先把 `X_latent_qzm`、`X_latent_qzv` 写进 `obsm` 就调用 `minify_adata()`，报 `KeyError: 'X_latent_qzm'`（实测）。
- 教程训练用的是 `model.train(max_epochs=20)`，页面没有解释为什么是 20 轮。
- 提醒：minification 只清空 count，`obs` 里的样本和病人信息、`var`、`obsm` 都还在；要对外分享时这些列需要另外检查。
- 提醒：完整的 adata 要另外留着。继续训练、需要 count 的指标都要用它。
