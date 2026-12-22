---
id: scvi
title: scVI：整合与去批次
category: integration
class: scvi.model.SCVI
zh: 所有数据都在手上，要把多个样本或批次整合到同一个潜空间，再聚类、画 UMAP
en: All data are at hand and several samples or batches need to be integrated into one latent space before clustering and UMAP
input: 原始 count 在 layers["counts"]，obs 里有一列批次；.X 可以是 log 标准化后的值，模型不用它
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3，训练 3 轮，从选基因到保存模型全部跑通"
sources:
  - references/tutorials/scrna/harmonization.md
  - references/tutorials/use_cases/preprocessing.md
  - references/tutorials/quick_start/api_overview.md
  - references/user-guide/models/scvi.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

BATCH_KEY = "batch"        # obs column naming the batch (sample, donor, technology)
N_HVG = 2000
MODEL_DIR = "scvi_model"
```

```python
# Step: select highly variable genes on counts, per batch
# Input: adata with layers["counts"] and obs[BATCH_KEY]
# Output: adata subset to N_HVG genes
sc.pp.highly_variable_genes(
    adata,
    n_top_genes=N_HVG,
    flavor="seurat_v3",
    layer="counts",
    subset=True,
    batch_key=BATCH_KEY,
)
```

```python
# Step: register the data, build and train scVI
# Input: adata with layers["counts"] and obs[BATCH_KEY]
# Output: trained model, saved in MODEL_DIR
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")
model.train()
model.save(MODEL_DIR, overwrite=True)
```

```python
# Step: store the latent space, then neighbours, clusters and UMAP
# Input: trained model
# Output: obsm["X_scVI"], obs["leiden"], obsm["X_umap"]
SCVI_LATENT_KEY = "X_scVI"
adata.obsm[SCVI_LATENT_KEY] = model.get_latent_representation()
sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
sc.tl.leiden(adata)
sc.tl.umap(adata, min_dist=0.3)
sc.pl.umap(adata, color=[BATCH_KEY, "leiden"], frameon=False, ncols=1)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 每个细胞的 z（后验均值），细胞数 × `n_latent` | `adata.obsm["X_scVI"]` |
| `model.get_normalized_expression(transform_batch=...)` | 模型给出的标准化表达 | `adata.layers["scvi_normalized"]` |
| `model.differential_expression(groupby=..., mode="change")` | 差异表达的表 | 返回的 DataFrame |
| `model.history["elbo_train"]` 等 | 训练曲线 | 不在 adata 里 |
| `model.save(MODEL_DIR)` | 模型权重 | `MODEL_DIR/model.pt` |

## 要点

- 输入必须是原始 count；非整数只有确实是伪 count（如 SoupX 校正后）时才可以（`tutorials/quick_start/api_overview.md` 的 Important）。
- 改动 adata 之后要重新 `setup_anndata` 再建模型（`api_overview.md` 的 Warning）。
- 教程用 `n_layers=2, n_latent=30, gene_likelihood="nb"`，并说明这些非默认参数经验证在整合任务上普遍效果好（`tutorials/scrna/harmonization.md`）。默认值是 1、10、`"zinb"`（`api/scvi.model.SCVI.md`）。
- 高变基因建议 1,000 到 10,000 个，视数据而定（`api_overview.md`）。
- `get_normalized_expression` 不加 `transform_batch` 时每个细胞按自己的批次解码，结果没有去批次（`api_overview.md`）。
- UMAP 只用于定性观察；scVI 的潜空间用来代替 PCA（`api_overview.md` 的 Warning）。
- `batch_key` 放最主要的技术因素，其余技术因素放 `categorical_covariate_keys`；它们都会被当作要去掉的干扰（`project/faq.md`、`api/scvi.model.SCVI.md`）。

## 文档没说的

- 教程没有逐个解释 `n_layers=2, n_latent=30, gene_likelihood="nb"` 的理由。
- 负二项要写 `"nb"`。用户指南正文里的 `"negative_binomial"` 在 1.5.3 建模型时不报错，到 `train()` 报 `UnboundLocalError`（实测）。
- 直接 `model.train()` 不记录验证集指标；要看验证集曲线写 `model.train(train_size=0.8, check_val_every_n_epoch=1)`（实测，写法来自 `api_overview.md`）。
- 提醒：批次和要比较的条件不能完全重合，否则模型分不清差别来自批次还是条件。
- 以后要映射新样本时，参考模型要按 `reference-mapping-scarches` 这张卡的参数训练，否则之后要重训。
