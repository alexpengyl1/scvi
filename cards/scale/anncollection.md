---
id: anncollection
title: AnnCollection：把几个磁盘上的 h5ad 当成一个 AnnData 来训练
category: scale
class: scvi.dataloaders.CollectionAdapter
zh: 有几个 h5ad 文件，想用 backed 模式留在磁盘上，照平常的 setup_anndata 流程训练（教程用 scANVI）
en: Several h5ad files stay on disk in backed mode and are trained through the usual setup_anndata workflow with a wrapper (the tutorial uses scANVI)
input: 每个文件的基因一致（或取交集）；count 是稀疏矩阵（csr），放在同名的 layer 里；obs 里有标签列，没有标签的数据集整列填 Unknown
version: 1.5.2
tested: "yes | 两份 scvi.data.synthetic_iid()（count 转成 csr，写成 h5ad 再用 backed 模式读回），scvi-tools 1.5.3，训练 2 轮；建 AnnCollection、CollectionAdapter、setup_anndata、训练、取 latent 和预测、保存、读回后再训练 1 轮全部跑通"
sources:
  - references/tutorials/custom_dl/ann_collection.md
  - references/user-guide/use-cases/custom_dataloaders.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi
from anndata.experimental import AnnCollection
from scvi.dataloaders import CollectionAdapter

PATHS = ["covid_subset.h5ad", "pbmc_subset.h5ad"]   # files already subset to the same HVGs
COUNTS_LAYER = "counts"    # sparse (csr) raw counts; the tutorial calls this layer "test"
BATCH_KEY = "dataset"
LABEL_KEY = "celltype.l1"
UNLABELED = "Unknown"
MODEL_DIR = "model_scanvi_anncollection"
```

```python
# Step: open the files in backed mode, build the collection and wrap it
# Input: h5ad files in PATHS
# Output: collection_adapter, used wherever adata is expected
adatas_backed = [sc.read(path, backed="r") for path in PATHS]
collection = AnnCollection(
    adatas_backed,
    join_vars="inner",
    join_obs="inner",
    label=BATCH_KEY,
)
collection_adapter = CollectionAdapter(collection)
```

```python
# Step: register, build and train scANVI on the wrapped collection
# Input: collection_adapter
# Output: trained model
scvi.model.SCANVI.setup_anndata(
    collection_adapter,
    layer=COUNTS_LAYER,
    batch_key=BATCH_KEY,
    labels_key=LABEL_KEY,
    unlabeled_category=UNLABELED,
)
model = scvi.model.SCANVI(collection_adapter, n_latent=10)
model.train(max_epochs=25, early_stopping=True)
```

```python
# Step: latent space and predicted labels, then save and load
# Input: trained model
# Output: latent, predictions, model in MODEL_DIR
latent = model.get_latent_representation()
predictions = model.predict(collection_adapter)
collection_adapter.obs["predictions_scanvi"] = predictions
model.save(MODEL_DIR, save_anndata=False, overwrite=True)
loaded_model = scvi.model.SCANVI.load(MODEL_DIR, adata=collection_adapter)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 全部细胞的 z，顺序和 collection 一致 | 教程放进内存里的合并对象：`adatas.obsm["X_scanVI"]` |
| `model.predict(collection_adapter)` | 预测的标签，原来是 Unknown 的细胞也有 | `collection_adapter.obs["predictions_scanvi"]` |
| `model.history["elbo_train"]` 等 | 训练曲线 | 不在 adata 里 |
| `model.save(MODEL_DIR, save_anndata=False, overwrite=True)` | 模型权重 | `MODEL_DIR/model.pt` |
| `scvi.model.SCANVI.load(MODEL_DIR, adata=collection_adapter)` | 读回的模型，可以接着 `train` | 变量 |

## 要点

- `CollectionAdapter` 是 scvi-tools 给 anndata 的 `AnnCollection` 做的包装，模仿标准接口：包一层之后照常 `setup_anndata`、建模型、训练，不用 datamodule 那一套写法（`user-guide/use-cases/custom_dataloaders.md`）。
- 这个接口用来在一组 AnnData 文件上训练：`AnnCollection` 把磁盘上的几个文件拼接起来（文档原话是 layer concatenation of disk-backed files），加载器沿细胞这一轴对它们一起取子集（`custom_dataloaders.md`）。
- count 必须是稀疏矩阵（`sparse.csr_matrix`），这是目前唯一支持的形式（`tutorials/custom_dl/ann_collection.md`；`custom_dataloaders.md`）。
- 教程的顺序：先把两份数据读进内存、`anndata.concat` 合并，在合并对象上 `filter_genes`、标准化，用 `highly_variable_genes(n_top_genes=1000, flavor="seurat_v3", layer=..., batch_key="dataset", subset=True)` 选基因，再按数据集拆开写成 h5ad，最后用 `backed="r"` 读回建 AnnCollection（`ann_collection.md`）。
- 没有标签的数据集把标签列整列写成 `"Unknown"`，scANVI 预测时这些细胞得到预测标签（`ann_collection.md`）。
- 保存时 `save_anndata=False`，读回时把 `collection_adapter` 作为 `adata` 传入；读回的模型可以继续训练（`ann_collection.md`）。
- `max_epochs=25` 按代码注释只是为了演示能跑通（`ann_collection.md`）。

## 文档没说的

- 教程选高变基因那一步是把全部数据读进内存做的。数据大到放不下内存时怎么选基因，页面没有说。
- 页面没有解释 `n_latent=10`（等于默认值）和 `early_stopping=True`。
- UMAP、聚类和 scib 指标都是在内存里的合并对象 `adatas` 上算的，不是在 collection 上。
- `AnnCollection(..., label="dataset")` 的同时 obs 里已经有 `dataset` 列；页面没有说明 `label` 起什么作用。
- （实测，1.5.3）count 是稠密矩阵时，`setup_anndata` 报 `TypeError: ArrayFakerNDarray is not yet implemented`。
- （实测，scanpy 1.13.1）`sc.read(path, backed="r")` 能用，但给出 `FutureWarning: Import from scanpy.io instead`，教程自己的输出里也有；换成 `anndata.read_h5ad(path, backed="r")` 没有这个警告，后面的步骤同样跑通。
- （实测）`early_stopping=True` 时 `model.history` 里有 `validation_*` 指标。
