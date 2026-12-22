---
id: tahoe100m-hub-model
title: Tahoe-100M 的预训练 scVI 模型（约 1 亿细胞的药物扰动数据）
category: saving-sharing
class: scvi.hub.HubModel
zh: 想在 Tahoe-100M 药物扰动数据上直接用已发布的 scVI 模型看潜空间、比较药物处理与对照，不自己处理 1 亿细胞
en: To use the published scVI model of the Tahoe-100M drug-perturbation dataset for latent space and drug-versus-control comparisons, without processing 100 million cells yourself
input: 不需要自己的数据；要能联网并装了 scvi-tools[hub]；模型带的 minified 数据有 95,624,334 个细胞 × 62,710 个基因，下载和内存开销都很大
version: 1.3.2
tested: "no | 需要 huggingface_hub 并下载非常大的模型，没有运行。下载之后的各步用本地替代品跑通：synthetic_iid 上训练并 minify 的小 SCVI，scvi-tools 1.5.3，抽样降到 500 个细胞，包括潜空间、聚类、重新保存读回、from_scvi_model、predict 和差异表达"
sources:
  - references/tutorials/hub/Tahoe100.md
  - references/tutorials/hub/scvi_hub_intro_and_download.md
  - references/api/scvi.hub.HubModel.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import numpy as np
import scanpy as sc
import scvi
import scvi.hub

REPO_NAME = "vevotx/Tahoe-100M-SCVI-v1"
CACHE_DIR = "."               # the download is written here
N_SUBSET = 1_000_000          # cells drawn for plotting
CELL_LINE = "CVCL_0459"
DRUG_1 = "Harringtonine"
DRUG_2 = "DMSO_TF"            # the control
```

```python
# Step: download the model and load it with its minified data
# Input: REPO_NAME on the Hugging Face Model Hub
# Output: tahoe, an SCVI model whose adata is minified
tahoe_hubmodel = scvi.hub.HubModel.pull_from_huggingface_hub(
    repo_name=REPO_NAME, cache_dir=CACHE_DIR
)
tahoe = tahoe_hubmodel.model
tahoe.view_anndata_setup()
```

```python
# Step: latent space for all cells, then a random subset for neighbours, UMAP and clusters
# Input: tahoe
# Output: tahoe.adata.obsm["X_scVI"]; subset_adata with obsm["X_umap"] and obs["leiden_scVI"]
SCVI_LATENT_KEY = "X_scVI"
latent = tahoe.get_latent_representation()
tahoe.adata.obsm[SCVI_LATENT_KEY] = latent
subset_adata = tahoe.adata[np.random.randint(0, tahoe.adata.shape[0], (N_SUBSET,))]
sc.pp.neighbors(subset_adata, use_rep=SCVI_LATENT_KEY)
sc.tl.umap(subset_adata, min_dist=0.3)
sc.tl.leiden(subset_adata, key_added="leiden_scVI", resolution=0.5)
```

```python
# Step: differential expression, one drug against the control within one cell line
# Input: tahoe
# Output: de_change, one row per gene
cell_idx1 = np.logical_and(
    tahoe.adata.obs["Cell_ID_Cellosaur"] == CELL_LINE,
    tahoe.adata.obs["drug"] == DRUG_1,
)
cell_idx2 = np.logical_and(
    tahoe.adata.obs["Cell_ID_Cellosaur"] == CELL_LINE,
    tahoe.adata.obs["drug"] == DRUG_2,
)
de_change = tahoe.differential_expression(
    idx1=cell_idx1, idx2=cell_idx2, all_stats=True, batch_correction=True,
    mode="change", delta=0.05, pseudocounts=1e-12,
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `tahoe_hubmodel.model` | SCVI 模型（`n_latent: 10`、`n_layers: 1`、`gene_likelihood: nb`），数据是 minified 的 | 变量 `tahoe` |
| `tahoe.adata` | 95,624,334 × 62,710；`obs` 里有 `drug`、`Cell_ID_Cellosaur`、`plate`、`phase`、`sample` 等；`layers["counts"]` 是空的 | 模型对象上 |
| `tahoe.get_latent_representation()` | 全部细胞的潜空间，(95624334, 10) | `tahoe.adata.obsm["X_scVI"]` |
| `tahoe.differential_expression(idx1=..., idx2=..., mode="change", ...)` | 差异表达表 | `de_change` |
| `tahoe.save("tahoe_tmp", save_anndata=True, overwrite=True)` | 把模型和 minified 数据另存一份 | 本地文件夹 |

## 要点

- 这篇教程演示的是：对一个已经 minify 并放在模型库里的预训练 SCVI 模型做下游分析。模型在 Tahoe-100M 数据集上训练，由 Vevo Therapeutics 发布（`tutorials/hub/Tahoe100.md`）。
- 模型非常大，下载要花不少时间（`Tahoe100.md`）。
- 模型登记数据时用的是 `layer="counts"`、`batch_key=None`、`labels_key=None`、`size_factor_key="tscp_count"`（`Tahoe100.md` 里 `view_anndata_setup()` 的输出）。
- 画图只用随机抽出的 100 万个细胞，避免点太多互相遮盖；在 minified 数据上跑 PCA 得不到结果，因为没有原始 count（`Tahoe100.md`）。
- 从这个 scVI 模型训练 scANVI 需要原始 count，而 count 矩阵全是 0，所以做不了；教程里 `tahoe_scanvi.train(...)` 那一行被注释掉了，注明在工作站上会失败（`Tahoe100.md`）。
- 只有 minified 数据也能做下游分析，靠的是模型的生成部分；例子是细胞系 CVCL_0459 里 Harringtonine 对 DMSO_TF 对照的差异表达（`Tahoe100.md`）。
- 对全部细胞调用 `get_normalized_expression` 会非常慢，教程把它注释掉了；后续打算用数据的子集，并用 AnnCollection 的 dataloader 跑 scANVI、MrVI 等模型（`Tahoe100.md`）。

## 文档没说的

- 这张卡在这台电脑上没有下载过模型。页面没有给出下载文件的大小和需要多少内存；95,624,334 × 10 的潜空间按 float32 算约 3.8 GB（自己的估算），`obs` 和其余 `obsm` 另算。
- 教程最后一次运行是 scvi-tools 1.3.2。骨架里下载之后的调用用本地替代品在 1.5.3 上跑通（实测，替代数据）。
- 正文链接的 repo 是 `tahoebio/Tahoe-100M-SCVI-v1`，代码里是 `vevotx/Tahoe-100M-SCVI-v1`，两处不一致；哪个现在可用没有核对。教程也没有给 `revision`。
- 教程的 `np.logical_and` 里传了三个条件（细胞系、药物、`phase == "G2M"`）。numpy 把第三个参数当作 `out`，所以细胞周期这个条件实际没有生效（实测：三参数的结果等于只用前两个条件）。骨架里只写了前两个条件，和教程实际算的一致；要真的限定细胞周期，用 `&` 把三个条件连起来。
- `all_stats=True` 时教程输出里有警告 `Count statistics make no sense for minified model. Consider disabling all_stats`；用替代品试，`raw_mean1`、`raw_mean2` 等 count 统计量全是 0（实测，替代数据）。
- 模型的 `batch_key=None`。页面没有解释这种情况下 `batch_correction=True` 起什么作用，也没有解释 `delta=0.05`、`pseudocounts=1e-12` 的理由；教程里“Visualization with batch correction”这个标题下也没有说明校正的是哪个批次。
- 教程里 `SCANVI.from_scvi_model(...)` 之后没有训练就调用了 `predict`；用替代品试，这时 `is_trained` 是 `False`，所有细胞被预测成同一类（实测，替代数据）。教程报告的 0.63 是按列归一化的混淆表的对角线之和，不是通常定义的准确率（自己的判断）。
- `np.random.randint` 是有放回抽样，子集里会有重复的细胞，教程输出里也有 `Observation names are not unique` 的警告（替代品实测同样如此）。
