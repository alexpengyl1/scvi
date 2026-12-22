---
id: census-tiledb
title: TileDB-SOMA：直接在 CELLxGENE Census 上训练 scVI / scANVI
category: scale
class: scvi.dataloaders.TileDBDataModule
zh: 数据在 CELLxGENE Census（TileDB-SOMA 格式）里，细胞数超过内存，要一边从查询里取 minibatch 一边训练 scVI 或 scANVI
en: The data live in CELLxGENE Census (TileDB-SOMA) and exceed memory, so scVI or scANVI is trained by streaming minibatches from a query
input: 一个 SOMA ExperimentAxisQuery（obs 过滤条件加选好的基因）；count 在 Census 的 raw 层；批次由一个或几个 obs 列组成
version: 页面未注明
tested: "no | 环境里没有 cellxgene_census、tiledbsoma、tiledbsoma_ml，而且要联网读 Census；只在 1.5.3 上核对了 TileDBDataModule 的参数名和没装依赖时的报错"
sources:
  - references/tutorials/custom_dl/tiledb.md
  - references/user-guide/use-cases/custom_dataloaders.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import cellxgene_census
import scvi
import tiledbsoma as soma
from cellxgene_census.experimental.pp import highly_variable_genes
from scvi.dataloaders import TileDBDataModule

EXPERIMENT_NAME = "mus_musculus"
OBS_VALUE_FILTER = 'is_primary_data == True and tissue_general in ["kidney"] and nnz >= 3000'
BATCH_KEYS = ["dataset_id", "donor_id", "assay", "tissue_general"]   # together they define the batch
N_HVG = 5000
MODEL_DIR = "census_model"
```

```python
# Step: open Census, pick HVGs in constant memory, build the query for those genes
# Input: OBS_VALUE_FILTER, BATCH_KEYS
# Output: hvg_query (a SOMA ExperimentAxisQuery)
census = cellxgene_census.open_soma(census_version="2023-12-15")
hvgs_df = highly_variable_genes(
    census["census_data"][EXPERIMENT_NAME].axis_query(
        measurement_name="RNA", obs_query=soma.AxisQuery(value_filter=OBS_VALUE_FILTER)
    ),
    n_top_genes=N_HVG,
    batch_key=BATCH_KEYS,
)
hv = hvgs_df.highly_variable
hv_idx = hv[hv].index
hvg_query = census["census_data"][EXPERIMENT_NAME].axis_query(
    measurement_name="RNA",
    obs_query=soma.AxisQuery(value_filter=OBS_VALUE_FILTER),
    var_query=soma.AxisQuery(coords=(list(hv_idx),)),
)
```

```python
# Step: datamodule, model, training, saving
# Input: hvg_query
# Output: trained model in MODEL_DIR
datamodule = TileDBDataModule(
    hvg_query, layer_name="raw", batch_size=1024, shuffle=True, seed=42,
    batch_column_names=BATCH_KEYS,
    dataloader_kwargs={"num_workers": 0, "persistent_workers": False},
    accelerator="gpu", device=1, return_sparse_X=False,
)
datamodule.setup()
model = scvi.model.SCVI(adata=None, registry=datamodule.registry, n_layers=1, n_latent=10)
model.train(
    datamodule=datamodule, max_epochs=40, batch_size=1024,
    plan_kwargs={"lr": 2e-2}, early_stopping=False,
)
model.save(MODEL_DIR, save_anndata=False, overwrite=True, datamodule=datamodule)
```

```python
# Step: latent space for every cell, in query order
# Input: trained model, hvg_query
# Output: latent (cells x n_latent)
inference_datamodule = TileDBDataModule(
    hvg_query, layer_name="raw", batch_labels=datamodule.batch_labels,
    batch_size=1024, shuffle=False, batch_column_names=BATCH_KEYS,
    dataloader_kwargs={"num_workers": 0, "persistent_workers": False},
)
inference_datamodule.setup()
latent = model.get_latent_representation(dataloader=inference_datamodule.inference_dataloader())
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `datamodule.n_obs, datamodule.n_vars, datamodule.n_batch` | 查询到的细胞数、基因数、批次组合数（教程是 99861、5000、148） | 打印出来核对 |
| `datamodule.registry` | 代替 AnnDataManager 的登记信息 | 建模型时传给 `registry=` |
| `model.get_latent_representation(dataloader=inference_datamodule.inference_dataloader())` | 每个细胞的 z，顺序和查询一致 | `adata.obsm["scvi"]`；adata 用 `cellxgene_census.get_anndata(census, organism=..., obs_value_filter=...)` 取，先核对 `soma_joinid` 顺序 |
| `model.history["elbo_train"]` | 训练曲线；教程的 history 里只有训练集指标 | 不在 adata 里 |
| `model_scanvi.predict(dataloader=...)` | scANVI 预测的标签 | `adata.obs["predictions_scanvi"]` |
| `model.save(MODEL_DIR, save_anndata=False, overwrite=True, datamodule=datamodule)` | 模型权重 | `MODEL_DIR` |

## 要点

- 批次标签是几个 obs 列组成的元组（`batch_column_names`）。这里的 batch 指 scVI 要整合的批次，不是 DataLoader 给出的 minibatch（`tutorials/custom_dl/tiledb.md`）。
- `TileDBDataModule` 的大多数参数原样传给 `tiledbsoma_ml.ExperimentDataset`。页面点名三个：`shuffle`（打乱细胞顺序，训练时通常建议）、`batch_size`（每个 minibatch 的细胞数，决定内存占用）、`dataloader_kwargs`（PyTorch `DataLoader` 的设置，例如并行）（`tiledb.md`）。
- 取 latent 时另建一个 `shuffle=False` 的 datamodule，这样结果容易拼回去；同时传 `batch_labels=datamodule.batch_labels`，保证批次到编号的对应和训练时一样（`tiledb.md`）。
- 模型不是用 AnnData 训练的，保存时要写 `save_anndata=False, datamodule=datamodule`（`tiledb.md`）。
- scANVI：datamodule 加 `label_keys=["cell_type"]`、`unlabeled_category="label_0"`、`model_name="SCANVI"`；建模型写 `scvi.model.SCANVI(adata=None, registry=..., datamodule=datamodule_scanvi)`；`train` 加 `n_samples_per_label=100`（`tiledb.md`）。
- 页面说这套做法在整个 Census 上测试过，内存不到 30G。页面结尾的比较：同一批细胞读进内存、用普通的 AnnDataLoader 训练，整合指标比 Census dataloader 高约 5%（`tiledb.md`）。
- 用 TileDB 时分类协变量必须是非整数；安装 `pip install scvi-tools[dataloaders]`；自定义数据加载器从 v1.3.0 起是实验性功能（`user-guide/use-cases/custom_dataloaders.md`）。

## 文档没说的

- 页面没有解释这些设置：`accelerator="gpu", device=1, return_sparse_X=False, seed=42`，`plan_kwargs={"lr": 2e-2}`，`early_stopping=False`，`n_layers=1, n_latent=10`（后两个等于默认值）。scANVI 那一段的 `batch_size=8192`、`lr=1e-3`、`gene_likelihood="nb"`、`encode_covariates=False` 同样没有解释。
- 骨架里的 `OBS_VALUE_FILTER` 取自用户指南的例子；教程用的是一个更长的条件（限定细胞类型、两个 `dataset_id`、排除几种组织、`nnz >= 300`），目的是让笔记本电脑跑得动。
- 页面正文说批次由 `dataset_id`、`donor_id` 两列得到，代码里的 `batch_keys` 是四列。
- 读回模型：页面只有一行被注释掉的 `# scvi.model.SCVI.load("census_model", adata=False)`，没有演示。
- 页面的运行记录：99,861 个细胞，datamodule 训练 40 轮用了 11299.79 秒；同样的细胞读进内存训练 100 轮用了 315.05 秒。页面没有评论这个差别。
- 用户指南的例子和教程写法不同：`census_version="stable"`，datamodule 和 `train` 都写了 `train_size=0.9`，`datamodule.setup()` 放在建模型之后。页面没有说明哪种顺序是必须的。
- （实测，1.5.3 的签名）`TileDBDataModule` 的 `accelerator` 和 `device` 默认是 `"auto"`，`train_size` 默认 `1.0`。没装 tiledbsoma 时一建对象就报 `ModuleNotFoundError: Please install ['tiledbsoma'] to use this functionality`。
- 提醒：`accelerator="gpu", device=1` 是教程作者那台机器上的值（输出里是 NVIDIA RTX 6000 Ada）。换机器要按自己的设备改，页面没有说怎么改。
- 页面有打印版本的语句，但输出没有保留，所以不知道最后运行的版本。
