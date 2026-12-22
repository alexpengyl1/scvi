---
id: data-registration
title: 数据登记：setup_anndata 做了什么、registry、迁移到新数据、AnnDataLoader
category: dev
class: scvi.data.AnnDataManager
zh: 想知道 setup_anndata 往 adata 里写了什么、registry 里存了什么、新数据怎样沿用已有的登记，或者要给自己的模型写 setup_anndata、单独使用数据加载器
en: To see what setup_anndata writes into adata, what the registry holds and how new data reuse an existing registration, or to write setup_anndata for a custom model and use the data loader on its own
input: 任意 AnnData，count 在 .X 或某个 layer，obs 里有要登记的列；例子用 scvi.data.synthetic_iid()
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3：骨架各块按顺序跑通；另外按页面原样跑了 data_and_attributes 的两个例子，线性回归的小例子跑了 2 轮"
sources:
  - references/tutorials/dev/data_tutorial.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scvi
from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField
from scvi.dataloaders import AnnDataLoader

BATCH_KEY = "batch"
```

```python
# Step: register fields by hand (what a setup_anndata method does inside)
# Input: adata with counts in .X and obs[BATCH_KEY]
# Output: adata_manager; adata gains obs["_scvi_batch"]
anndata_fields = [
    LayerField(registry_key="x", layer=None, is_count_data=True),
    CategoricalObsField(registry_key="batch", attr_key=BATCH_KEY),
]
adata_manager = AnnDataManager(fields=anndata_fields)
adata_manager.register_fields(adata)
adata_manager.view_registry()
```

```python
# Step: read the three parts of the registry
# Input: adata_manager
# Output: data locations, category mapping, summary statistics
data_registry = adata_manager.data_registry
batch_state_registry = adata_manager.get_state_registry("batch")
print(f"Categorical mapping: {batch_state_registry.categorical_mapping}")
print(f"Original key: {batch_state_registry.original_key}")
adata_manager.summary_stats
```

```python
# Step: transfer the registration to new data that has an extra batch
# Input: adata_manager, adata_new
# Output: adata_new_manager with the batch categories extended
adata_new_manager = adata_manager.transfer_fields(adata_target=adata_new, extend_categories=True)
adata_new_manager.view_registry()
```

```python
# Step: iterate over the registered data in minibatches
# Input: adata_manager
# Output: data_batch, a dict of tensors with the keys of the data registry
adl = AnnDataLoader(adata_manager, shuffle=False, batch_size=10)
data_batch = next(iter(adl))
print(data_batch["x"].shape)  # shape is batch_size x n_genes
print(data_batch["batch"].shape)  # shape is batch_size x 1
```

```python
# Step: see what a model's own setup_anndata registered
# Input: adata_2, a separate AnnData with layers["raw_counts"] and the obs columns named below
# Output: printed summary of the registry
scvi.model.SCVI.setup_anndata(
    adata_2,
    batch_key="batch",
    labels_key="labels",
    layer="raw_counts",
    categorical_covariate_keys=["my_categorical_covariate"],
    continuous_covariate_keys=["my_continuous_covariate"],
)
model = scvi.model.SCVI(adata_2)
model.view_anndata_setup()
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `adata_manager.register_fields(adata)` | 完成登记；分类字段在 adata 里加一列整数编码 | `adata.obs["_scvi_batch"]` |
| `adata_manager.data_registry` | 每个 registry key 对应 adata 的哪个位置（`attr_name`、`attr_key`），可以用点号访问 | manager 里 |
| `adata_manager.get_state_registry("batch")` | `categorical_mapping`（类别的顺序就是整数编码）和 `original_key` | manager 里 |
| `adata_manager.summary_stats` | `n_batch`、`n_x` 这类常用的数 | manager 里 |
| `adata_manager.transfer_fields(adata_target=..., extend_categories=True)` | 新数据的 manager，结构和原数据相同 | 新的 manager |
| `next(iter(AnnDataLoader(adata_manager, shuffle=False, batch_size=10)))` | 张量的字典，键和 data registry 相同 | `data_batch` |

## 要点

- registry 是嵌套字典，存在 `adata_manager.registry`。顶层有 `scvi_version`、`model_name`、`setup_args`、`field_registries`；每个字段下面有 `data_registry`（数据在哪，DataLoader 靠它取数）、`state_registry`（登记时的状态，如类别映射）、`summary_stats`（`tutorials/dev/data_tutorial.md`）。
- 每种字段是一个 `AnnDataField` 类，实现 `register_field`、`validate_field`、`transfer_field`、`get_summary_stats`。`setup_anndata` 本身很简单：列出字段，建 `AnnDataManager`，`register_fields`，最后 `cls.register_manager`；复杂的预处理都在字段类里（`data_tutorial.md`）。
- 大多数字段不往 adata 里加东西。分类数据例外：就地加一列整数编码，因为这比加载数据时现算要快（`data_tutorial.md` 的 Important）。
- `SCVI.setup_anndata` 的写入位置：`batch_key` 的整数编码在 `obs["_scvi_batch"]`，`labels_key` 在 `obs["_scvi_labels"]`，分类协变量合成一个 DataFrame 放在 `obsm["_scvi_extra_categorical_covs"]`，连续协变量在 `obsm["_scvi_extra_continuous_covs"]`（`data_tutorial.md`）。
- `transfer_fields` 给新的 AnnData 建一个结构相同的 manager，用于模型训练好之后在新的查询数据上做预测。不写 `extend_categories=True` 时，新数据里有没见过的类别会报 `ValueError`；需要保证查询数据没有新批次时，这正是想要的行为（`data_tutorial.md`）。
- `AnnDataLoader` 的 `data_and_attributes` 是 `{registry key: 数据类型}`；用了它，就只加载字典里列出的键（`data_tutorial.md`）。
- DataLoader 不会把数据移到 GPU 等设备上，这要用户自己做，或者交给 PyTorch Lightning（`data_tutorial.md` 的 Important）。自定义数据加载器是 `LightningDataModule` 的子类，要自己提供 `registry` 这个字典；页面写明目前只支持 SCVI 和 SCANVI。

## 文档没说的

- 页面说 `AnnDataLoader` 默认把所有数据作为 `np.float32` 加载；页面自己的输出和实测（1.5.3）都是 `x` 为 `torch.float32`、`batch` 为 `torch.int64`。
- `data_and_attributes` 那一段的正文说把连续数据设成 `np.float64`、整数数据设成 `np.long32`，还提到 `cat_covs`；代码实际是 `x` 设成 `np.int64`、其余 `np.float32`，例子里也没有 `cat_covs` 这个键。
- 页面把写入位置写成 `scvi.obs['_scvi_batch']`；实测是 `adata.obs['_scvi_batch']`。
- （实测，1.5.3）登记之后 `adata.uns` 里多了 `_scvi_uuid` 和 `_scvi_manager_uuid`；这一页没有提，解释在 `tutorials/dev/model_user_guide.md`。
- 页面没有解释 `is_count_data=True`。线性回归例子里的注释 “drop a minibatch if it has 3 or fewer observations” 没有对应的代码。
- 提醒：页面手写的 registry key 是小写的 `"x"`；自带模型的 `setup_anndata` 用 `REGISTRY_KEYS.X_KEY`，它的值是 `"X"`（实测），自带的 module 按这个键取数。
