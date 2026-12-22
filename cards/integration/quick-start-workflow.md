---
id: quick-start-workflow
title: 入门流程：协变量、验证集曲线、保存读取、标准化表达、差异表达
category: integration
class: scvi.model.SCVI
zh: 第一次用 scvi-tools，或者要一份从预处理到差异表达的完整基本流程；所有模型的接口都是这一套
en: First use of scvi-tools, or a complete basic workflow from preprocessing to differential expression is needed; every model follows the same API
input: 原始 count 在 .X（流程里会存到 layers["counts"]）；obs 里有要校正的类别协变量和连续协变量，做差异表达还要一列分组
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid(n_genes=1500) 加上自己造的协变量列，scvi-tools 1.5.3，训练 3 轮，从过滤基因到 1-vs-all 差异表达和取 marker 全部跑通；下载 heart cell atlas 数据和画 dotplot / heatmap 没有运行"
sources:
  - references/tutorials/quick_start/api_overview.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import matplotlib.pyplot as plt
import scanpy as sc
import scvi

CAT_COVS = ["cell_source", "donor"]            # categorical nuisance covariates in obs
CONT_COVS = ["percent_mito", "percent_ribo"]   # continuous nuisance covariates in obs
LABEL_KEY = "cell_type"                        # obs column with the groups for DE
MODEL_DIR = "scvi_model"
```

```python
# Step: filter genes, keep counts, normalise, select highly variable genes
# Input: adata with raw counts in .X
# Output: adata with 1200 genes and layers["counts"]; normalised values of all genes in adata.raw
sc.pp.filter_genes(adata, min_counts=3)
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # freeze the state in `.raw`
sc.pp.highly_variable_genes(
    adata, n_top_genes=1200, subset=True, layer="counts", flavor="seurat_v3", batch_key=CAT_COVS[0]
)
```

```python
# Step: register with covariates, build, train with a validation set, save and reload
# Input: adata with layers["counts"] and the covariate columns
# Output: trained model in MODEL_DIR
scvi.model.SCVI.setup_anndata(
    adata, layer="counts", categorical_covariate_keys=CAT_COVS, continuous_covariate_keys=CONT_COVS
)
model = scvi.model.SCVI(adata)
model.train(train_size=0.8, check_val_every_n_epoch=1)
model.save(MODEL_DIR, overwrite=True)
model = scvi.model.SCVI.load(MODEL_DIR, adata=adata)
```

```python
# Step: loss curves, train against validation
# Input: trained model
# Output: one plot each for ELBO, reconstruction loss, local KL
hist = model.history
for key in ["elbo", "reconstruction_loss", "kl_local"]:
    plt.figure(figsize=(6, 4))
    plt.plot(hist[f"{key}_train"], label="train")
    plt.plot(hist[f"{key}_validation"], label="validation")
    plt.title(key)
    plt.legend()
    plt.show()
```

```python
# Step: latent space, normalised expression, UMAP and clusters on the latent space
# Input: trained model
# Output: obsm["X_scVI"], layers["scvi_normalized"], obsm["X_umap"], obs["leiden_scVI"]
SCVI_LATENT_KEY = "X_scVI"
adata.obsm[SCVI_LATENT_KEY] = model.get_latent_representation()
adata.layers["scvi_normalized"] = model.get_normalized_expression(library_size=10e4)
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.3)
sc.tl.leiden(adata, key_added="leiden_scVI", resolution=0.5)
```

```python
# Step: differential expression, one group against another and each group against the rest
# Input: trained model, obs[LABEL_KEY]
# Output: de_1v1 and de_df, one row per gene and comparison
de_1v1 = model.differential_expression(groupby=LABEL_KEY, group1="Endothelial", group2="Fibroblast")
de_df = model.differential_expression(groupby=LABEL_KEY, mode="change")
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.history` | 每轮的 `elbo_`、`reconstruction_loss_`、`kl_local_` 加 `train` / `validation` | 不在 adata 里；`save` / `load` 之后还在 |
| `model.get_latent_representation()` | 细胞数 × 10 的潜空间（默认 `n_latent=10`）；可以传 adata 的子集 | `adata.obsm["X_scVI"]` |
| `model.get_normalized_expression(library_size=...)` | 模型估计的表达，DataFrame，每个细胞的和等于 `library_size` | `adata.layers["scvi_normalized"]` |
| `differential_expression(groupby=, group1=, group2=)` | 默认 `mode="vanilla"`：`proba_m1`、`proba_m2`、`bayes_factor` 等列 | 返回的 DataFrame |
| `differential_expression(groupby=, mode="change")` | 每组对其余细胞：`proba_de`、`lfc_mean`、`bayes_factor`、`is_de_fdr_0.05`，`comparison` 列是 `"<组名> vs Rest"` | 返回的 DataFrame |

## 要点

- 模型要原始 count，不是 log 标准化值；非整数只有确实是伪 count（如 SoupX 校正后）时才可以（`tutorials/quick_start/api_overview.md` 的 Important）。
- 只有一个类别协变量时可以用 `batch_key`；多个时用 `categorical_covariate_keys`，连续的用 `continuous_covariate_keys`。登记了批次，模型才会校正批次（`api_overview.md`）。它们都被当作要去掉的干扰因素，不能放想保留的生物学因素（`api/scvi.model.SCVI.md`）。
- `train_size=0.8` 表示 80% 的细胞训练、20% 验证；`check_val_every_n_epoch=1` 表示每轮记录验证集损失，早停等回调也用它（`api_overview.md`）。
- ELBO 由重构损失和 KL 散度两部分组成。过拟合的表现：验证集 ELBO 上升、KL 不稳定、重构损失暴涨；欠拟合的表现：训练集 ELBO 没有收敛（`api_overview.md`）。
- `get_normalized_expression` 不写 `transform_batch` 时每个细胞按自己的批次解码，没有去批次；要去批次的基因表达矩阵必须写 `transform_batch=<参考批次>`（`api_overview.md`）。
- UMAP 只用来定性观察；scVI 的潜空间用来代替 PCA（`api_overview.md` 的 Warning）。
- 页面从 1-vs-all 结果里取 marker 的条件：`lfc_mean > 0`、`bayes_factor > 3`、`non_zeros_proportion1 > 0.1`，每组取前 3 个（`api_overview.md`）。

## 文档没说的

- 页面没有解释 `n_top_genes=1200`、取 marker 的三个阈值、`resolution=0.5`；只说 scVI 建议 1,000 到 10,000 个高变基因。
- 页面里 `library_size` 有两个写法：看子集时是 `1e4`，存进 `layers["scvi_normalized"]` 时是 `10e4`（等于 100,000），页面没有说明。每个细胞的和就是这个数（实测 9999.99 和 99999.9），用哪个要自己定并保持一致。
- 按这一页的登记方式（只有 `categorical_covariate_keys`，没有 `batch_key`）时，登记的批次只有一类 `0`，`transform_batch="batch_0"` 这类写法报 `ValueError: ... not a valid batch category`（实测）。提醒：要用 `transform_batch` 得到去批次的表达，先把那个因素登记成 `batch_key`。
- 不写 `train_size` 和 `check_val_every_n_epoch` 直接 `model.train()` 时，`model.history` 里只有 `_train` 的键，没有 `_validation` 的键（实测），上面画曲线的代码用不了。
- 页面输出里 scanpy 提示 `layer`、`batch_key`、`use_rep`、`key_added` 这些参数名以后会改；scanpy 1.13.1 里仍然可用（实测）。
- 这一页用的是默认模型（`n_layers=1`、`n_latent=10`、`gene_likelihood="zinb"`）；整合教程用的非默认参数见 `scvi` 这张卡。
