---
id: annbatch
title: annbatch：用 setup_annbatch 从磁盘上的 h5ad 流式训练
category: scale
class: scvi.dataloaders.AnnbatchDataModule
zh: 数据已经是一个或多个 h5ad 文件，想留在磁盘上训练（文档说可到 TB 级），又想保持和 setup_anndata 一样的写法
en: The data are already one or more h5ad files that should stay on disk during training (terabyte scale according to the docs) while keeping a setup_anndata-style call
input: 一个或多个 h5ad 文件的路径；原始 count 在一个 layer 里；obs 里有要登记的列（批次、标签、协变量）
version: 1.4.3
tested: "no | 环境里没有 annbatch 和 rapids-singlecell；只在 1.5.3 上核对了 setup_annbatch 的签名、docstring 和没装 annbatch 时的报错"
sources:
  - references/tutorials/custom_dl/api_overview_annbatch.md
  - references/api/scvi.model.SCVI.md
  - references/user-guide/use-cases/custom_dataloaders.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scvi

H5AD_PATH = "hca_subsampled_20k_filtered.h5ad"   # written after filtering and HVG selection
LABEL_KEY = "cell_type"
CAT_COVS = ["cell_source", "donor"]
CONT_COVS = ["percent_mito", "percent_ribo"]
MODEL_DIR = "scvi_model"
```

```python
# Step: write the preprocessed data to disk and register the file with annbatch
# Input: adata with layers["counts"], already subset to HVGs
# Output: dm (AnnbatchDataModule) with dm.registry
adata.write_h5ad(H5AD_PATH)
dm = scvi.model.SCVI.setup_annbatch(
    paths=[H5AD_PATH],
    layer="counts",
    labels_key=LABEL_KEY,
    categorical_covariate_keys=CAT_COVS,
    continuous_covariate_keys=CONT_COVS,
)
```

```python
# Step: build, train, save and load the model
# Input: dm
# Output: trained model in MODEL_DIR
model = scvi.model.SCVI(registry=dm.registry)
model.train(
    datamodule=dm,
)
model.save(MODEL_DIR, overwrite=True, datamodule=dm)
model = scvi.model.SCVI.load(MODEL_DIR, adata=False)
```

```python
# Step: model outputs through the inference dataloader
# Input: trained model, dm
# Output: obsm["X_scVI"], layers["scvi_normalized"], de_df
inference_dl = dm.inference_dataloader()
SCVI_LATENT_KEY = "X_scVI"
latent = model.get_latent_representation(dataloader=inference_dl)
adata.obsm[SCVI_LATENT_KEY] = latent
SCVI_NORMALIZED_KEY = "scvi_normalized"
denoised = model.get_normalized_expression(dataloader=inference_dl, library_size=1e4)
adata.layers[SCVI_NORMALIZED_KEY] = denoised
de_df = model.differential_expression(
    groupby=LABEL_KEY, mode="change", dataloader=dm.inference_dataloader()
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `scvi.model.SCVI.setup_annbatch(paths=[...], ...)` | `AnnbatchDataModule`；它的 `registry` 用来建模型 | `dm` |
| `model.get_latent_representation(dataloader=inference_dl)` | 每个细胞的 z | `adata.obsm["X_scVI"]` |
| `model.get_normalized_expression(dataloader=inference_dl, library_size=1e4)` | 标准化表达（数组） | `adata.layers["scvi_normalized"]` |
| `model.differential_expression(groupby=..., group1=..., group2=..., dataloader=dm.inference_dataloader())` | 差异表达的表 | 返回的 DataFrame |
| `model.save(MODEL_DIR, overwrite=True, datamodule=dm)` | 模型权重 | `MODEL_DIR` |
| `scvi.model.SCVI.load(MODEL_DIR, adata=False)` | 不带 AnnData 读回的模型 | 变量 |

## 要点

- `setup_annbatch()` 的接口和 `setup_anndata()` 相同，返回 `AnnbatchDataModule`；它的 `registry` 直接传给模型的构造函数（`tutorials/custom_dl/api_overview_annbatch.md`）。
- annbatch 从一个或多个 AnnData 文件建一个 zarr 格式的 `DatasetCollection`，再由 `annbatch.Loader` 给模型送数据，不把整个数据集放进内存（`api_overview_annbatch.md`；`user-guide/use-cases/custom_dataloaders.md`）。
- 安装要求 `annbatch[zarrs]>=0.2.0`。页面用 rapids-singlecell 算 PCA、邻居、UMAP、leiden，需要装 `scvi-tools[rapids]`；它用 CuPy 和 NVIDIA RAPIDS 在 GPU 上计算，接口和 scanpy 大体兼容（`api_overview_annbatch.md`）。
- 取结果的函数都要加 `dataloader=`：`get_latent_representation`、`get_normalized_expression`、`differential_expression`（`api_overview_annbatch.md`）。
- 保存时加 `datamodule=dm`；读回用 `adata=False`（`api_overview_annbatch.md`）。
- 只有一个分类协变量时可以用 `batch_key` 代替 `categorical_covariate_keys`（`api_overview_annbatch.md`）。
- 签名里的默认值：`batch_size=4096`、`chunk_size=256`、`preload_nchunks=32`、`preload_to_gpu=True`、`dataset_size="20GB"`、`shuffle=False`、`rebuild=True`、`unlabeled_category="Unknown"`（`api/scvi.model.SCVI.md`）。

## 文档没说的

- 教程写的是 `model.train(datamodule=dm)`，没有给 `max_epochs`（输出显示跑了 400 轮），页面没有解释。
- 教程的预处理（`filter_genes`、标准化、选 1200 个高变基因）仍然是把数据读进内存做的，之后才写成 h5ad。数据放不下内存时怎么预处理，页面没有说。
- 页面只演示了 rapids-singlecell 的写法（`rsc.tl.pca`、`rsc.pp.neighbors`、`rsc.tl.umap`、`rsc.tl.leiden`），没有说没有 NVIDIA GPU 时怎么办。提醒：这台 Mac 上这几步要换回 scanpy 的同名函数，写法见 `tutorials/quick_start/api_overview.md`。
- （实测，1.5.3 的 docstring；`references/api/` 里只有签名）`collection_path` 不写时，zarr 集合写到当前目录的 `./{ModelName}_annbatch.zarr`；`paths=None` 时打开已有的集合、不重建。docstring 把 `rebuild=False` 称为默认值，签名里的默认值是 `True`，两处不一致。docstring 还说读回模型时要重新构造 datamodule 并通过 `load(..., datamodule=...)` 传入，教程用的是 `adata=False`。
- （实测，1.5.3）没装 annbatch 时调用报 `ModuleNotFoundError: Please install ['annbatch'] to use this functionality`。1.5.3 的 `dataloaders` 这个 extra 要求的是 `annbatch[zarrs]>=0.3`，教程写的是 `>=0.2.0`。
- （实测）1.5.3 里 `SCVI`、`SCANVI`、`TOTALVI`、`PEAKVI`、`MULTIVI` 都有 `setup_annbatch`；1.3.3 没有这个方法，也没有 `AnnbatchDataModule`。
