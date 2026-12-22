---
id: query-hlca
title: 把自己的肺样本映射到 Human Lung Cell Atlas（scANVI + kNN 标签迁移）
category: saving-sharing
class: scvi.model.SCANVI
zh: 有新的肺单细胞样本，想映射到 HLCA 公开图谱上，并借图谱的各级注释给自己的细胞打标签
en: To map new lung single-cell samples onto the public Human Lung Cell Atlas and transfer its multi-level annotations to the query cells
input: query_adata 的原始 count 在 .X，var_names 是 Ensembl 基因 ID，obs 里有批次列 dataset；要能联网并装了 scvi-tools[hub] 和 pynndescent
version: 1.4.2
tested: "no | 下载 HLCA 模型需要 huggingface_hub 和联网，这里没有运行。下载之后的各块用本地替代品跑通：synthetic_iid 上训练并 minify 的小 SCANVI 参考模型，scvi-tools 1.5.3，surgery 训练降到 3 轮，直到 kNN 标签迁移和合并 embedding"
sources:
  - references/tutorials/hub/query_hlca_knn.md
  - references/tutorials/hub/scvi_hub_intro_and_download.md
  - references/api/scvi.model.SCANVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import anndata
import pynndescent
import scvi
from scvi.hub import HubModel

REPO_NAME = "scvi-tools/human-lung-cell-atlas-scanvi"
CACHE_DIR = "hub_cache"
QUERY_DATASET = "my_query_dataset"   # written to obs["dataset"], the batch column the atlas model expects
QUERY_DIR = "hlca_query_model"
```

```python
# Step: download the pretrained scANVI atlas model and its minified data
# Input: REPO_NAME on the Hugging Face Model Hub
# Output: adata (reference, minified) and model (reference scANVI)
hubmodel = HubModel.pull_from_huggingface_hub(REPO_NAME, cache_dir=CACHE_DIR)
adata = hubmodel.adata
model = hubmodel.model
model.view_anndata_setup()
```

```python
# Step: arrange the query like the reference and attach it to the model
# Input: query_adata with raw counts in .X and Ensembl gene IDs as var_names
# Output: query_model, not yet trained
query_adata.obs["dataset"] = QUERY_DATASET
scvi.model.SCANVI.prepare_query_anndata(query_adata, model)
query_adata.obs["scanvi_label"] = "unlabeled"
query_model = scvi.model.SCANVI.load_query_data(query_adata, model)
```

```python
# Step: train the query model with the scArches/scANVI settings of the tutorial, then save
# Input: query_model
# Output: trained query model in QUERY_DIR
surgery_epochs = 500
train_kwargs_surgery = {
    "early_stopping": True,
    "early_stopping_monitor": "elbo_train",
    "early_stopping_patience": 10,
    "early_stopping_min_delta": 0.001,
    "plan_kwargs": {"weight_decay": 0.0},
}
query_model.train(max_epochs=surgery_epochs, **train_kwargs_surgery)
query_model.save(QUERY_DIR, overwrite=True)
```

```python
# Step: latent space of the query and its nearest reference cells
# Input: trained query_model, adata.obsm["scanvi_latent_qzm"] of the reference
# Output: query_emb, ref_neighbors, ref_distances (input of the label transfer, see 要点)
X_train = adata.obsm["scanvi_latent_qzm"]
ref_nn_index = pynndescent.NNDescent(X_train)
ref_nn_index.prepare()
query_emb = anndata.AnnData(query_model.get_latent_representation())
query_emb.obs_names = query_adata.obs_names
ref_neighbors, ref_distances = ref_nn_index.query(query_emb.X)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `hubmodel.adata` | 图谱的 minified 数据，584,944 个细胞 × 2,000 个基因，`obs` 里有 `ann_level_1` 到 `ann_level_5` 和 `ann_finest_level` | 变量 `adata` |
| `adata.obsm["scanvi_latent_qzm"]` | 图谱细胞的潜空间均值，30 维 | 变量 `X_train` |
| `query_model.get_latent_representation()` | query 细胞在同一个潜空间里的坐标 | `query_emb.X` |
| `ref_nn_index.query(query_emb.X)` | 每个 query 细胞的近邻参考细胞及距离 | `ref_neighbors`、`ref_distances` |
| 教程的 `weighted_prediction(weights, ref_cats)` | 每一级注释的预测标签和不确定度 | `query_emb.obs["<level>_pred"]`、`["<level>_uncertainty"]` |
| `anndata.concat([ref_emb, query_emb], join="outer", label="batch", index_unique="-")` | 参考和 query 合在一起的 embedding，用来画 UMAP | `combined_emb` |

## 要点

- 使用 HLCA 对 query 的要求：基因用 Gene ID；批次写在 `query_data.obs["dataset"]`；必须先运行 `query_data.obs["scanvi_label"] = "unlabeled"`，scvi-tools 才能正确登记 query 数据（`tutorials/hub/query_hlca_knn.md`）。
- `prepare_query_anndata` 会把基因按参考模型的顺序重排，缺失的基因补 0；做 scArches 参考映射前一般都应该先跑它（`query_hlca_knn.md`）。教程的 query 找到了 99.65% 的参考基因。
- 图谱模型的数据是 minified 的：对象里没有 count，只有潜变量参数，所以近邻索引直接建在 `obsm["scanvi_latent_qzm"]` 上（`query_hlca_knn.md`）。
- 标签迁移沿用 HLCA 的做法：取近邻参考细胞，把距离换成权重，对每一级注释取权重最大的类别，`不确定度 = 1 - 该类别的权重和`；不确定度大于 0.2 的标成 `"Unknown"`，这个阈值出自 HLCA 论文。完整代码（`weighted_prediction` 和其后的循环）在 `query_hlca_knn.md`，要用时整段读。
- 教程的例子里，1,786 个 query 细胞在 `ann_level_1` 有 0.3% 是 Unknown，`ann_level_4` 有 35%，`ann_finest_level` 有 38%（`query_hlca_knn.md` 的输出）。
- 发表时除了 scANVI、scArches、scvi-tools，还要引用 HLCA（`query_hlca_knn.md`）。

## 文档没说的

- 下载 HLCA 模型这一块在这台电脑上没有运行过。其余各块用本地替代的参考模型在 1.5.3 上跑通，说明这些调用在 1.5.3 里仍然可用；教程本身最后一次运行是 1.4.2。
- 教程在下载模型之后、处理 query 之前就建了近邻索引；骨架把它挪到了最后一块，调用本身没有改。
- 教程的 Important 说这里要用下载下来的模型路径而不是模型对象，因为参考模型的数据是 minified 的；但它的代码传的是模型对象 `model`。API 写的是 `reference_model` 可以是模型对象或保存路径（`api/scvi.model.SCANVI.md`）；用本地替代品试，两种都能跑通（实测）。
- 教程没有给 `revision`（输出里有 `No revision was passed` 的警告），而 `scvi_hub_intro_and_download.md` 建议每次都指定。
- 页面没有解释 surgery 训练参数的理由：`max_epochs=500`、监控 `elbo_train`、`patience=10`、`min_delta=0.001`、`weight_decay=0.0`，只说这些是 scArches/scANVI 专用的 query 训练参数。
- 教程定义了 `uncertainty_threshold = 0.2`，但循环里写死的是 `0.2`，改这个变量不起作用；要改阈值得改循环里的数。
- 教程把 gene symbol 换成 Gene ID 的那几行是针对它那份 10x 文件写的（从 `var.gene_ids` 取），自己的数据要按实际列名改。
- 提醒：这是 scANVI 模型，按 `SCANVI` 的 API 也可以用 `query_model.predict()` 直接得到 `scanvi_label` 那一级的预测；教程没有这样做，而是用 kNN 迁移全部六级注释。
- 提醒：query 的批次列只有一个取值也可以；有多个样本时把样本或数据集名写进 `obs["dataset"]`。
