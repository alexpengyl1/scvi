---
id: reference-mapping-scarches
title: 参考映射（scArches）：把新样本映射到已训练的 scVI / scANVI 参考模型
category: integration
class: scvi.model.SCVI
zh: 已经有一个在参考数据上训练的模型，之后拿到新样本，要把它们放进同一个潜空间而不改动参考细胞的位置；用 scANVI 时还能预测新样本的细胞类型
en: A model has been trained on reference data and new query samples must be placed in the same latent space without moving the reference cells; with scANVI the query cell types are predicted as well
input: 参考和 query 都有 layers["counts"] 和同名的批次列；query 的基因要和参考模型的基因一致（prepare_query_anndata 会排序并用 0 补缺）；做标签迁移时参考数据的 obs 里有细胞类型
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid(n_genes=2500, n_batches=4)，3 个批次当参考、1 个当 query，scvi-tools 1.5.3，每个模型训练 2 到 3 轮；scVI 参考、query 映射、合并取潜空间、scANVI 参考、query 映射和 predict 全部跑通；TOTALVI 部分没有运行（需要下载数据和 scrublet）"
sources:
  - references/tutorials/multimodal/scarches_scvi_tools.md
  - references/user-guide/background/transfer_learning.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import anndata
import scanpy as sc
import scvi

BATCH_KEY = "tech"          # obs column naming the batch, in reference and query
LABEL_KEY = "celltype"      # obs column with cell types, needed in the reference only
REF_DIR = "scvi_ref"
SCANVI_REF_DIR = "scanvi_ref"
```

```python
# Step: select genes on the reference only, give the query the same genes
# Input: adata_ref, adata_query with layers["counts"]; .X log-normalised
# Output: both objects restricted to the reference's 2000 genes
sc.pp.highly_variable_genes(adata_ref, n_top_genes=2000, batch_key=BATCH_KEY, subset=True)
adata_query = adata_query[:, adata_ref.var_names].copy()
```

```python
# Step: train and save the reference model
# Input: adata_ref
# Output: scvi_ref, saved in REF_DIR
scvi.model.SCVI.setup_anndata(adata_ref, batch_key=BATCH_KEY, layer="counts")
scvi_ref = scvi.model.SCVI(
    adata_ref,
    use_layer_norm="both",
    use_batch_norm="none",
    encode_covariates=True,
    dropout_rate=0.2,
    n_layers=2,
)
scvi_ref.train()
scvi_ref.save(REF_DIR, overwrite=True)
```

```python
# Step: add the query to the reference model, then one latent space for all cells
# Input: adata_query, REF_DIR (or the scvi_ref object)
# Output: scvi_query; adata_full.obsm["X_scVI"] for query and reference
scvi.model.SCVI.prepare_query_anndata(adata_query, REF_DIR)
scvi_query = scvi.model.SCVI.load_query_data(adata_query, REF_DIR)
scvi_query.train(max_epochs=200, plan_kwargs={"weight_decay": 0.0})
adata_full = anndata.concat([adata_query, adata_ref])
adata_full.obsm["X_scVI"] = scvi_query.get_latent_representation(adata_full)
```

```python
# Step: scANVI reference from the scVI reference, map the query, predict its cell types
# Input: scvi_ref, adata_ref.obs[LABEL_KEY]; the query needs no labels
# Output: adata_query.obsm["X_scANVI"], adata_query.obs["predictions_scanvi"]
SCANVI_LABELS_KEY = "labels_scanvi"
adata_ref.obs[SCANVI_LABELS_KEY] = adata_ref.obs[LABEL_KEY].values
scanvi_ref = scvi.model.SCANVI.from_scvi_model(
    scvi_ref,
    unlabeled_category="Unknown",
    labels_key=SCANVI_LABELS_KEY,
)
scanvi_ref.train(max_epochs=20, n_samples_per_label=100)
scanvi_ref.save(SCANVI_REF_DIR, overwrite=True)
scvi.model.SCANVI.prepare_query_anndata(adata_query, SCANVI_REF_DIR)
scanvi_query = scvi.model.SCANVI.load_query_data(adata_query, SCANVI_REF_DIR)
scanvi_query.train(max_epochs=100, plan_kwargs={"weight_decay": 0.0}, check_val_every_n_epoch=10)
adata_query.obsm["X_scANVI"] = scanvi_query.get_latent_representation()
adata_query.obs["predictions_scanvi"] = scanvi_query.predict()
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `SCVI.prepare_query_anndata(adata_query, REF_DIR)` | 原地修改 query：基因按参考模型排序，缺的基因补 0；打印找到了百分之几的参考基因 | `adata_query` 本身 |
| `SCVI.load_query_data(adata_query, REF_DIR)` | 新的模型对象，带有 query 批次的新参数；第二个参数给路径或模型对象都可以 | `scvi_query` |
| `scvi_query.get_latent_representation(adata_full)` | 参考和 query 所有细胞的潜空间 | `adata_full.obsm["X_scVI"]` |
| `scanvi_query.predict()` | query 每个细胞预测的类型 | `adata_query.obs["predictions_scanvi"]` |
| `scanvi_query.predict(adata_full)` | 参考和 query 所有细胞的预测，页面用它和 `celltype` 比较算准确率 | `adata_full.obs["predictions_scanvi"]` |

## 要点

- 参考模型在标准 scVI 流程上加了几个非默认参数，页面说它们是为 scArches 找到的效果好的参数；其中 `encode_covariates=True` 是必须的，因为这样 scArches 才能在编码器里把新批次映射到已有数据，从而整合批次（`tutorials/multimodal/scarches_scvi_tools.md`）。
- 高变基因只在参考数据上选，query 用同一批基因（`scarches_scvi_tools.md`）。
- 映射之前一般都应先运行 `prepare_query_anndata`，保证数据正确；页面的例子里 query 已经符合要求，所以它什么都没改（`scarches_scvi_tools.md`）。
- 训练 query 时建议 `weight_decay=0.0`，这样参考细胞经过新模型得到的潜空间和原来完全一样（`scarches_scvi_tools.md`）。默认只训练 query 新类别对应的新参数，参考阶段的参数全部冻结（`user-guide/background/transfer_learning.md`）。
- scANVI 的好处是可以直接预测 query 的细胞类型；只用 scVI 时要另外在参考潜空间上训练分类器（最近邻、随机森林等）。scANVI 用预训练的 scVI 模型初始化时效果往往更好（`scarches_scvi_tools.md`）。
- `from_scvi_model` 会自己运行 `setup_anndata`，沿用 scVI 的 `batch_key` 和 `layer`，只需加 `labels_key`。query 里没有 `labels_scanvi` 这一列时，`load_query_data` 自动用未标注类别（`"Unknown"`）填上（`scarches_scvi_tools.md`）。
- 同一页还有 TOTALVI 的做法：CITE-seq 当参考，只有 RNA 的数据当 query，query 的蛋白矩阵填 0（被当作缺失），再用 `transform_batch` 插补蛋白（`scarches_scvi_tools.md`）。

## 文档没说的

- 页面没有逐个解释 `use_layer_norm="both"`、`use_batch_norm="none"`、`dropout_rate=0.2`、`n_layers=2`，也没有解释 `max_epochs=200`、`max_epochs=100`、`check_val_every_n_epoch=10`。
- 这一页选高变基因没有写 `flavor` 和 `layer`，用的是 scanpy 的默认方法，作用在 `.X` 上；页面没有说明为什么和其他教程（`seurat_v3` 加 `layer="counts"`）不同。
- 参考细胞的潜空间在 query 训练前后完全相同：scVI 和 scANVI 的最大差值都是 0.0（实测）。
- 参考模型用默认参数训练（没有 `encode_covariates=True`）时，`load_query_data` 和之后的训练不报错，也没有相关提示（实测）。所以参考模型的参数要自己在训练前确认。
- query 缺 100 个参考基因时，`prepare_query_anndata` 提示 `Found 95.0% reference vars in query data.`，补上的基因 count 全是 0，基因顺序和参考一致（实测）。
- query 全部没有标签时，`scanvi_query.history` 里没有 accuracy 一类的键，只有 ELBO、重构损失、KL 的训练和验证值（实测）。
- 提醒：合并时写的是 `[adata_query, adata_ref]`，query 在前；页面后面用 `adata_full[: adata_query.n_obs]` 取 query，顺序不能换。
