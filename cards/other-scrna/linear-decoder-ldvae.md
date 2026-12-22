---
id: linear-decoder-ldvae
title: LDVAE（LinearSCVI）：线性 decoder，潜变量直接对应基因权重
category: other-scrna
class: scvi.model.LinearSCVI
zh: 想知道每个潜变量维度和哪些基因一起变化，需要一个可解释的因子载荷矩阵时用
en: You want to know which genes covary along each latent dimension and need an interpretable factor loading matrix
input: 原始 count 在 layers["counts"]；教程先选 1000 个高变基因
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（600 细胞，300 基因里选 100 个高变基因），scvi-tools 1.5.3，max_epochs 改成 3；骨架全部跑通（画图用 Agg 后端）。另外用 max_epochs=20 确认了 elbo_validation 每 10 轮记录一次，并试了带 batch_key 的模型"
sources:
  - references/tutorials/scrna/linear_decoder.md
  - references/user-guide/models/linearscvi.md
  - references/api/scvi.model.LinearSCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

N_HVG = 1000
N_LATENT = 10
SCVI_LATENT_KEY = "X_scVI"
```

```python
# Step: select highly variable genes on counts
# Input: adata with layers["counts"]
# Output: adata subset to N_HVG genes
sc.pp.highly_variable_genes(
    adata, flavor="seurat_v3", layer="counts", n_top_genes=N_HVG, subset=True
)
```

```python
# Step: register the data, build and train the linearly decoded VAE
# Input: adata with layers["counts"]
# Output: trained model
scvi.model.LinearSCVI.setup_anndata(adata, layer="counts")
model = scvi.model.LinearSCVI(adata, n_latent=N_LATENT)
model.train(max_epochs=250, plan_kwargs={"lr": 5e-3}, check_val_every_n_epoch=10)
```

```python
# Step: latent coordinates of the cells and gene loadings of each latent dimension
# Input: trained model
# Output: obs["Z_0"] ... obs["Z_9"], obsm[SCVI_LATENT_KEY], loadings (genes x N_LATENT)
Z_hat = model.get_latent_representation()
for i, z in enumerate(Z_hat.T):
    adata.obs[f"Z_{i}"] = z
adata.obsm[SCVI_LATENT_KEY] = Z_hat
loadings = model.get_loadings()
```

```python
# Step: UMAP on the latent space, coloured by each latent dimension
# Input: obsm[SCVI_LATENT_KEY]
# Output: obsm["X_umap"]
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY, n_neighbors=20)
sc.tl.umap(adata, min_dist=0.3)
zs = [f"Z_{i}" for i in range(model.n_latent)]
sc.pl.umap(adata, color=zs, ncols=3)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_loadings()` | DataFrame，基因 × 潜变量（列名 `Z_0`、`Z_1`…），线性 decoder 里每个基因的权重 | 返回的 DataFrame，或 `adata.var` |
| `model.get_latent_representation()` | 每个细胞在各潜变量上的值（均值） | `adata.obs["Z_i"]`、`adata.obsm["X_scVI"]` |
| `loadings[col].sort_values()` | 某个潜变量上权重最负和最正的基因 | 自己取 `head(5)`、`tail(5)` |
| `model.history["elbo_train"]`、`["elbo_validation"]` | 训练曲线 | 不在 adata 里 |

## 要点

- 标准 scVI 的 decoder 是神经网络，潜变量和基因之间没有直接对应；LDVAE 把它换成线性函数，某个潜变量值越高，在该维度权重高的基因表达就越高。模型类似 probabilistic PCA 或因子分析，但生成的是 count（`tutorials/scrna/linear_decoder.md`）。
- 基因 g 的表达正比于 `w_(0,g) * z_0 + ... + w_(9,g) * z_9`；权重用 `get_loadings()` 取出，对每个潜变量看绝对值最大的基因，并把正负两个方向分开看（`linear_decoder.md`）。
- 和 PCA 不同，这些潜变量没有顺序，`Z_0` 解释的方差不一定比 `Z_1` 多（`linear_decoder.md`）。
- `LinearSCVI` 支持和 `SCVI` 相同的功能，所有后验相关的方法用法一样（`linear_decoder.md`）。
- 优点：可以用因子载荷矩阵解释潜变量；能处理一百万以上细胞。局限：表达能力不如用神经网络 decoder 的 scVI；整合批次效应复杂的数据时能力较弱；目前不支持迁移学习（`user-guide/models/linearscvi.md`）。

## 文档没说的

- 教程没有解释 `max_epochs=250`、`plan_kwargs={"lr": 5e-3}`、`check_val_every_n_epoch=10`，也没有解释 `n_latent=10`（它就是默认值）和选 1000 个基因。
- `check_val_every_n_epoch=10` 时 `model.history["elbo_validation"]` 每 10 轮才有一行（实测，20 轮得到 2 行）；训练不满 10 轮时这个键不存在。
- 用户指南说权重矩阵 W 的维度是基因 × (潜变量维数 + 协变量类别数)；登记了 `batch_key` 的模型 `get_loadings()` 返回的仍然只有 `Z_0`…`Z_9` 这些列（实测）。
- `LinearSCVI` 的默认 `gene_likelihood` 是 `"nb"`、`use_observed_lib_size` 是 `False`，和 `SCVI` 的默认值（`"zinb"`、`True`）不同（`api/scvi.model.LinearSCVI.md`、`api/scvi.model.SCVI.md`；页面没有解释）。
- 教程在选基因之前用了 `sc.pp.normalize_total(adata, target_sum=10e4)`（即 100,000）和 `log1p`，这些值存在 `.X` 和 `.raw`，模型不用它们；页面没有解释为什么是 10e4。
- 提醒：载荷的正负号和大小只在同一个模型内有意义，重新训练后潜变量的编号和方向会变。
