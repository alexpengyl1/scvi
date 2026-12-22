---
id: lamin
title: LaminDB：用 MappedCollectionDataModule 在一组 h5ad 上训练
category: scale
class: scvi.dataloaders.MappedCollectionDataModule
zh: 数据是多个 AnnData 文件，登记成 LaminDB 的 Collection，要不合并读进内存就训练 scVI 或 scANVI
en: The data are several AnnData files registered as a LaminDB Collection, and scVI or scANVI is trained without concatenating them in memory
input: 一个 lamindb Collection，每个 artifact 是一个 AnnData，.X 是原始 count；各文件有同名的批次列（字符串）；基因用 join 取交集
version: 页面未注明
tested: "no | 环境里没有 lamindb；只在 1.5.3 上核对了 MappedCollectionDataModule 的参数名和没装依赖时的报错"
sources:
  - references/tutorials/custom_dl/lamin.md
  - references/user-guide/use-cases/custom_dataloaders.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import lamindb as ln
import scvi
from scvi.dataloaders import MappedCollectionDataModule

BATCH_KEY = "batch"        # obs column present in every file, stored as str
MODEL_DIR = "lamin_model"
```

```python
# Step: start a local lamindb instance and register the AnnData objects as one collection
# Input: adata_1, adata_2 with raw counts in .X, the same genes and obs[BATCH_KEY]
# Output: collection
ln.setup.init(storage="./lamindb_collection")
ln.track()
artifact1 = ln.Artifact.from_anndata(adata_1, key="part_one1.h5ad").save()
artifact2 = ln.Artifact.from_anndata(adata_2, key="part_two1.h5ad").save()
collection = ln.Collection([artifact1, artifact2], key="gather")
collection.save()
```

```python
# Step: datamodule, model, training, saving
# Input: collection
# Output: trained model in MODEL_DIR
datamodule = MappedCollectionDataModule(
    collection,
    batch_key=BATCH_KEY,
    batch_size=1024,
    shuffle=True,
    join="inner",
)
model = scvi.model.SCVI(registry=datamodule.registry)
model.train(
    max_epochs=100,
    batch_size=1024,
    plan_kwargs={"lr": 0.003, "compile": False},
    early_stopping=False,
    datamodule=datamodule.inference_dataloader(),
)
model.save(MODEL_DIR, save_anndata=False, overwrite=True, datamodule=datamodule)
```

```python
# Step: latent space, then load the collection as one AnnData to hold it
# Input: trained model, datamodule
# Output: adata.obsm["scvi"]
inference_dataloader = datamodule.inference_dataloader()
latent = model.get_latent_representation(dataloader=inference_dataloader)
adata = collection.load(join="inner")
adata.obsm["scvi"] = latent
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `datamodule.n_obs, datamodule.n_vars, datamodule.n_batch` | 细胞数、基因数、批次数（教程是 164084、3315、5） | 打印出来核对 |
| `datamodule.registry` | 代替 AnnDataManager 的登记信息 | 建模型时传给 `registry=` |
| `model.get_latent_representation(dataloader=datamodule.inference_dataloader())` | 每个细胞的 z | `adata.obsm["scvi"]`，adata 来自 `collection.load(join="inner")` |
| `model_scanvi.predict(dataloader=inference_scanvi_dataloader, batch_size=1024)` | scANVI 预测的标签 | `adata.obs["predictions_scanvi"]` |
| `model.history["elbo_train"]` | 训练曲线；教程的 history 里只有训练集指标 | 不在 adata 里 |
| `model.save(MODEL_DIR, save_anndata=False, overwrite=True, datamodule=datamodule)` | 模型权重 | `MODEL_DIR` |

## 要点

- artifact 和 collection 是 lamindb 管理数据的方式；建好之后不再直接用 adata，模型用 `registry=datamodule.registry` 来建，不经过 AnnDataManager（`tutorials/custom_dl/lamin.md`）。
- 所有下游函数都要传 dataloader：`datamodule.inference_dataloader()`（`lamin.md` 的代码注释）。
- 两份数据先取基因交集、把细胞类型的名字对齐，批次列转成 `str`（`lamin.md`）。
- anndata >= 0.13 不接受 h5ad 的键里有 `/`，教程把蛋白名里的 `/` 换成 `_`（`lamin.md` 的代码注释）。
- scANVI：datamodule 加 `label_key="cell_type"`、`model_name="SCANVI"`；先 `datamodule_scanvi.setup(stage="train")`，再 `scvi.model.SCANVI(adata=None, registry=..., datamodule=datamodule_scanvi)`；`train` 传 `datamodule=datamodule_scanvi` 和 `n_samples_per_label=100`（`lamin.md`）。
- 页面的比较：同样条件下 lamin 的训练比 AnnDataLoader 快约 10%；整合指标是 AnnDataLoader 高约 5%（`lamin.md`）。
- 用户指南：LaminDB 面向表格型数据，接入比 TileDB 简单；处理复杂的多维数据不如 TileDB 灵活。安装 `pip install scvi-tools[dataloaders]`；自定义数据加载器从 v1.3.0 起是实验性功能（`user-guide/use-cases/custom_dataloaders.md`）。

## 文档没说的

- scVI 训练时传的是 `datamodule=datamodule.inference_dataloader()`，scANVI 传的是 datamodule 本身，并且先调用了 `setup(stage="train")`。页面没有解释这两种写法的差别。
- 页面没有解释 `plan_kwargs={"lr": 0.003, "compile": False}`、`early_stopping=False`、`batch_size=1024`。scANVI 那一段是 `lr=0.01`、`max_epochs=20`，同样没有解释。
- scVI 的训练输出里有 Lightning 的提示 “You defined a `validation_step` but have no `val_dataloader`. Skipping val loop.”，也就是这种写法没有做验证；页面没有讨论。1.5.3 的签名里有 `collection_val` 参数（实测），教程没有用。
- 教程里第二份数据的批次列取的是 `Phase` 列（`obs["batch"] = obs.Phase`）；页面没有说明原因。
- 用户指南的例子和教程不同：`ln.setup.init(name=..., storage=...)`，collection 取自 `ln.Collection.using("laminlabs/cellxgene").get(name="covid_normal_lung")`，`batch_key="assay"`，`max_epochs=1`。
- （实测，1.5.3）没装 lamindb 时一建对象就报 `ModuleNotFoundError: Please install ['lamindb'] to use this functionality`。1.5.3 的 `dataloaders` 这个 extra 要求 `lamindb>=1.12.1`。
- 页面有打印版本的语句，但输出没有保留，所以不知道最后运行的版本。
