---
id: load-and-register
title: 读入、合并、登记数据
category: data-prep
class: -
zh: 手上有几个数据集，要读成 AnnData 或 MuData、合并、保留 count，再用 setup_anndata / setup_mudata 登记给模型
en: Several datasets need to be read into AnnData or MuData, concatenated with counts kept, and registered with setup_anndata / setup_mudata before any model is built
input: 每个数据集的 .X 是原始 count；CITE-seq 的蛋白 count 在 MuData 的另一个 modality 或 obsm 里
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()（AnnData 和 MuData 两种），scvi-tools 1.5.3，合并、过滤、保留 count、SCVI.setup_anndata、TOTALVI.setup_mudata、TOTALVI.setup_anndata、view_anndata_setup 全部跑通；muon 没有装，muon.read_10x_h5 和下载数据没有运行，MuData 用 mudata 0.4.2 建"
sources:
  - references/tutorials/quick_start/data_loading.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import anndata
import numpy as np
import scanpy as sc
import scvi

BATCH_KEY = "batch"        # obs column created by concat, one value per dataset
```

```python
# Step: combine the datasets, filter, keep raw counts
# Input: adata_1, adata_2 with raw counts in .X
# Output: adata with obs[BATCH_KEY] and layers["counts"]; .X is log-normalised
adata = anndata.concat([adata_1, adata_2], join="inner", label=BATCH_KEY)
sc.pp.filter_genes(adata, min_counts=3)
sc.pp.filter_cells(adata, min_counts=3)
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
adata.raw = adata
```

```python
# Step: register the data, basic case (use the setup method of the model you will train)
# Input: adata with layers["counts"] and obs[BATCH_KEY]
# Output: adata registered for SCVI
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
```

```python
# Step: register CITE-seq data held in a MuData object
# Input: mdata with modalities "rna" and "prot", counts in each .X (sparse, as read from a 10x h5)
# Output: mdata registered for TOTALVI
mdata.var_names_make_unique()
mdata.mod["prot"].X = (     # totalVI requires dense protein data
    np.asarray(mdata.mod["prot"].X.A)
    if hasattr(mdata.mod["prot"].X, "A")
    else np.asarray(mdata.mod["prot"].X.toarray())
)
scvi.model.TOTALVI.setup_mudata(
    mdata,
    protein_layer=None,
    rna_layer=None,
    modalities={"protein_layer": "prot", "rna_layer": "rna"},
)
```

```python
# Step: the same CITE-seq data in one AnnData, then print what was registered
# Input: mdata as above
# Output: adata_cite registered for TOTALVI; setup summary on screen
adata_cite = mdata.mod["rna"]
adata_cite.obsm["prot"] = mdata.mod["prot"].to_df()
scvi.model.TOTALVI.setup_anndata(adata_cite, protein_expression_obsm_key="prot")
model = scvi.model.TOTALVI(adata_cite)
model.view_anndata_setup(adata_cite)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `sc.read(filename=path, backup_url=url)` | h5ad 读成 AnnData；本地没有文件时从 `backup_url` 下载 | 变量 |
| `muon.read_10x_h5(h5_path)` | 10x 的 h5 读成 MuData，RNA 在 `mod["rna"]`，蛋白在 `mod["prot"]` | 变量 |
| `anndata.concat([...], join="inner", label="batch")` | 合并后的 AnnData，只留共有基因 | `adata.obs["batch"]`，值是 `"0"`、`"1"`（列表顺序） |
| `SCVI.setup_anndata(adata, layer=..., batch_key=...)` | 不返回值，登记信息写进 adata | `adata.uns["_scvi_uuid"]`、`adata.obs["_scvi_batch"]`、`adata.obs["_scvi_labels"]` |
| `model.view_anndata_setup(adata)` | 登记时的参数、统计量、每项数据的位置 | 打印到屏幕 |

## 要点

- Cell Ranger 的输出用 Scanpy 的读取函数；scvi-tools 自带读 `.csv`、`.loom`、`.h5ad` 的函数（`tutorials/quick_start/data_loading.md`）。
- 标准化之前先把 count 存到 `adata.layers["counts"]`，scvi-tools 的模型要用 count（`data_loading.md`）。
- `adata.raw = adata` 是为了按基因取子集之后还留着标准化值。页面给了另一种做法：建一个 MuData，把 log 标准化数据当作另一个 modality，并说以后更推荐这样做，因为 `.raw` 的接口不好用；建的时候写 `axis=-1`，表示 obs 和 var 在各 modality 之间都对齐（`data_loading.md`）。
- 登记通常放在用模型之前，用那个模型自己的 `setup_anndata`；登记的内容怎么用由模型决定（`data_loading.md`）。
- `setup_mudata` 的 `modalities` 指明 RNA 和蛋白各在哪个 modality；`rna_layer=None`、`protein_layer=None` 表示用各自的 `.X`（`data_loading.md`）。
- 登记之后不要再改 adata；改了就重新登记，再重新建模型（`data_loading.md` 的 Warning）。
- 页面输出里 `TOTALVI.setup_anndata` 给出 DeprecationWarning：多模态数据建议用 `setup_mudata`，对模型表现没有影响（`data_loading.md` 的输出）。

## 文档没说的

- 页面没有解释 `min_counts=3`。
- 这一页的 `sc.pp.normalize_total(adata)` 没有写 `target_sum`，`api_overview.md` 和 `preprocessing.md` 写的是 `target_sum=1e4`；页面没有说明差别。标准化后的值模型不用（`api_overview.md`），差别只影响画图和别的工具。
- 转 dense 的那几行只对稀疏矩阵有效；`.X` 已经是 numpy 数组时报 `AttributeError: 'numpy.ndarray' object has no attribute 'toarray'`（实测），这时跳过这几行。
- 页面对 pbmc5k 没有做预处理就登记，并说明他们建议先做预处理；CITE-seq 的预处理见 `preprocess-by-data-type` 这张卡。
- `scvi-new` 环境没有 muon。`mudata.MuData` 可以代替 `muon.MuData` 建对象（实测 mudata 0.4.2）；`muon.read_10x_h5` 要装 muon 才能用。
- 提醒：合并后细胞名有重复时先 `adata.obs_names_make_unique()`（`preprocessing.md` 的 CITE-seq 部分是这样做的）。
