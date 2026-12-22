---
id: decipher
title: Decipher：可直接作图的二维潜空间 v 加上更细的潜空间 z
category: other-scrna
class: scvi.external.Decipher
zh: 要把不同条件（如正常对扰动）的样本放在一起分析，想要一个能直接画出来、可解释的二维表示，再配一个保留更多细胞状态信息的表示时用
en: You analyse samples from distinct conditions (e.g. normal vs perturbed) together and want a directly plottable, interpretable 2-D representation plus a richer one for cell-state detail
input: 原始 count 在 .X，或者在一个 layer 里（用 layer 参数指明）；不需要批次或其他协变量
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（600 细胞，100 基因），scvi-tools 1.5.3，max_epochs 改成 3；骨架全部跑通（画图用 Agg 后端），另外试了 Decipher.load、layer=counts 的登记方式和 compute_imputed_gene_expression。教程的 AML 数据没有下载；Trajectory、compute_decipher_time、compute_gene_patterns 没有运行（文档没有给代码）"
sources:
  - references/tutorials/scrna/decipher_tutorial.md
  - references/user-guide/models/decipher.md
  - references/api/scvi.external.Decipher.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
from scvi.external import Decipher

MODEL_DIR = "decipher_model"
```

```python
# Step: register the data, build, train and save Decipher
# Input: adata with raw counts in .X (or Decipher.setup_anndata(adata, layer="counts"))
# Output: trained model, saved in MODEL_DIR
Decipher.setup_anndata(adata)
model = Decipher(adata)
model.train(
    max_epochs=100,
    batch_size=64,
    early_stopping=True,
    early_stopping_patience=10,
)
model.save(MODEL_DIR, overwrite=True)
```

```python
# Step: the 2-D representation v, meant to be plotted directly
# Input: trained model
# Output: obsm["X_decipher_v"], cells x 2
v = model.get_latent_representation()
adata.obsm["X_decipher_v"] = v
```

```python
# Step: the higher-dimensional representation z, then neighbours and UMAP
# Input: trained model
# Output: obsm["z"], obsm["X_umap"]
z = model.get_latent_representation(give_z=True)
adata.obsm["z"] = z
sc.pp.neighbors(adata, use_rep="z")
sc.tl.umap(adata, min_dist=0.3)
sc.pl.umap(adata, color=["cell_type"], frameon=True, palette="tab10", ncols=1)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | `v`，默认 2 维，直接当坐标画散点图 | `adata.obsm["X_decipher_v"]` |
| `model.get_latent_representation(give_z=True)` | `z`，默认 10 维，用来算近邻和 UMAP | `adata.obsm["X_decipher_z"]`（教程里叫 `"z"`） |
| `model.compute_imputed_gene_expression(adata)` | 填补后的表达，尺度是每个细胞的观测文库大小 | 返回的 ndarray |
| `model.history_["elbo_train"]`、`["elbo_validation"]`、`["nll_validation"]` | 训练曲线，教程用来确认收敛 | 不在 adata 里 |
| `model.save(MODEL_DIR)`；`Decipher.load(MODEL_DIR, adata)` | 保存和读回模型 | `MODEL_DIR` |

## 要点

- Decipher 用来联合分析不同条件（如正常对扰动）的单细胞样本，学习可解释的表示（`tutorials/scrna/decipher_tutorial.md`、`user-guide/models/decipher.md`）。
- 教程目前只展示基础版的 Decipher；和原始实现对齐的完整版还在开发中（`decipher_tutorial.md` 的 Note、`decipher.md`）。
- 不需要任何额外协变量，只有一个可选的 `layer` 指明原始 count 在哪里；当前实现还不能通过 `setup_anndata` 登记条件协变量（`decipher_tutorial.md`、`decipher.md`）。
- 两个潜表示：`v` 是二维的（`dim_v=2`），可以直接可视化；`z` 维度更高（`dim_z=10`），用来保留更细的细胞状态信息，例如过渡中的中间状态（`decipher_tutorial.md`、`decipher.md`）。
- 模型是 Pyro 实现，用随机变分推断训练；`beta` 缩放 `v` 的 KL 项，控制这个可解释潜空间的正则强度；开启早停时默认监控验证集的预测对数似然（`decipher.md`；教程输出里监控的是 `nll_validation`）。
- 辅助方法：`compute_imputed_gene_expression`（`compute_covariances=True` 时还返回和 `v`、`z` 的协方差）、`compute_decipher_time`（给定轨迹和聚类，用 K 近邻回归估计 Decipher time）、`compute_gene_patterns`（沿轨迹解码，给出基因表达的均值和分位数）（`decipher.md`）。
- 轨迹的解释取决于学到的潜表示的质量和自己指定的轨迹（`decipher.md`）。

## 文档没说的

- 教程没有解释 `max_epochs=100, batch_size=64, early_stopping_patience=10`。
- 教程开头说模型用于比较不同条件的样本，但代码里没有任何地方传入条件列；用户指南的局限一栏也说明当前实现不登记条件协变量。
- 教程用 `model.history_`；1.5.3 里 `model.history_` 和 `model.history` 都能用，键是 `elbo_train`、`elbo_validation`、`nll_validation`，保存再读回之后还在（实测）。
- 默认 `v` 的形状是（细胞数，2），`z` 是（细胞数，10）；`compute_imputed_gene_expression(adata)` 返回细胞 × 基因的 ndarray（实测）。
- `Trajectory`、`compute_decipher_time`、`compute_gene_patterns` 只有用户指南里的文字说明，教程没有代码，这里也没有运行。
- 提醒：教程的 `Decipher.setup_anndata(adata)` 不带 `layer`，用的是 `.X`，所以 `.X` 必须是原始 count；`.X` 已经标准化时写 `Decipher.setup_anndata(adata, layer="counts")`（这个写法来自用户指南，实测可用）。
