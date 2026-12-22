---
id: cellxgene-census-model
title: CELLxGENE Census 的预训练 scVI 模型（minified 数据上做分析）
category: saving-sharing
class: scvi.hub.HubModel
zh: 想用 CELLxGENE Census 上训练好的 scVI 模型和它的 minified 数据，直接看潜空间、做差异表达，不自己下载全部 count 重新训练
en: To use the scVI model pretrained on CELLxGENE Census with its minified data for latent space and differential expression, without downloading all counts or retraining
input: 不需要自己的数据；要能联网，并装了 scvi-tools[hub]、boto3/botocore，取原始 count 时还要 cellxgene_census
version: 1.5.2
tested: "no | 需要联网下载 S3 上的数据和模型，这个环境也没有 boto3 和 cellxgene_census，没有运行。读入模型之后的各步用本地替代品跑通：synthetic_iid 上训练的小 SCVI 和手工做的 minified h5ad，scvi-tools 1.5.3，用 SCVI.load 代替 model.load_model，直到两种差异表达和 get_normalized_expression"
sources:
  - references/tutorials/hub/cellxgene_census_model.md
  - references/api/scvi.hub.HubModel.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import botocore
import numpy as np
import scanpy as sc
import scvi
from scvi.hub import HubModel

ADATA_PATH = "adata-spinal-cord-minified.h5ad"      # toy subset: all spinal cord cells
ADATA_URL = "https://cellxgene-contrib-public.s3.amazonaws.com/models/scvi/2024-02-12/homo_sapiens/adata-spinal-cord-minified.h5ad"
S3_BUCKET = "cellxgene-contrib-public"
S3_PATH = "models/scvi/2024-02-12/homo_sapiens/modelhub"
CELL_TYPE = "oligodendrocyte"
TISSUE_1 = "spinal cord"
TISSUE_2 = "cervical spinal cord white matter"
```

```python
# Step: download the minified data and the model
# Input: the public CELLxGENE S3 bucket
# Output: adata (minified) and model (a HubModel, nothing loaded yet)
adata = sc.read(ADATA_PATH, backup_url=ADATA_URL)
model = HubModel.pull_from_s3(
    s3_bucket=S3_BUCKET,
    s3_path=S3_PATH,
    pull_anndata=False,
    config=botocore.config.Config(signature_version=botocore.UNSIGNED),
)
```

```python
# Step: load the model on the primary cells, then minify it with the stored latent parameters
# Input: adata, model
# Output: census_model (primary cells, minified) and census_model_all (all cells)
del adata.uns["_scvi_adata_minify_type"]
model.load_model(adata=adata[adata.obs["is_primary_data"]].copy())
census_model = model.model
census_model_all = scvi.model.SCVI.load_query_data(adata, census_model)
census_model.minify_adata(
    use_latent_qzm_key="_scvi_latent_qzm", use_latent_qzv_key="_scvi_latent_qzv"
)
```

```python
# Step: differential expression between two groups of cells
# Input: census_model
# Output: de_change, one row per gene
cell_idx1 = np.logical_and(
    census_model.adata.obs["cell_type"] == CELL_TYPE,
    census_model.adata.obs["tissue"] == TISSUE_1,
)
cell_idx2 = np.logical_and(
    census_model.adata.obs["cell_type"] == CELL_TYPE,
    census_model.adata.obs["tissue"] == TISSUE_2,
)
de_change = census_model.differential_expression(
    idx1=cell_idx1, idx2=cell_idx2, all_stats=False, mode="change"
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `census_model.adata.obsm["_scvi_latent_qzm"]` | 潜空间均值；教程用 `sc.pp.neighbors(..., n_neighbors=20, use_rep="_scvi_latent_qzm")` 再画 UMAP | minified 的 adata 里 |
| `census_model.differential_expression(idx1=..., idx2=..., all_stats=False, mode="change")` | 两群细胞的差异表达表：`proba_de`、`lfc_mean`、`lfc_median`、`is_de_fdr_0.05` 等 | `de_change` |
| `census_model.differential_expression(adata=..., groupby="cell_type", all_stats=False, mode="change")` | 每个细胞类型对其余细胞的差异表达 | `change_per_cluster_de` |
| `census_model.get_normalized_expression(gene_list=..., n_samples=10)` | 模型生成的标准化表达，只取指定基因 | 教程写进 `census_model.adata.obs` 用来画图 |
| `cellxgene_census.get_anndata(census=..., var_coords=..., obs_coords=...)` | 只下载指定细胞和基因的原始 count | 新的 `adata` |

## 要点

- 骨架下载的是玩具例子（脊髓的全部细胞）。完整 census 的数据在同一目录下的 `adata_minified.h5ad`，带宽高时下载约 30 分钟；小鼠的模型在 `mus_musculus` 目录，结构相同（`tutorials/hub/cellxgene_census_model.md`）。
- Census 模型是在所有 primary 细胞上训练的。教程说：模型没有 encode covariates，所以对这些批次推断、取潜变量不需要重新训练；读模型时要取训练用到的批次，也就是 `is_primary_data` 为真的细胞。它还说这套 setup 将来会优化（`cellxgene_census_model.md`）。
- `census_model_all` 用 `load_query_data` 得到，包含全部细胞；`census_model` 只含 primary 细胞。脊髓数据里不到一半是 primary（49,756 对 67,707），其余是重复收录的细胞（`cellxgene_census_model.md`）。
- scvi-tools 默认把模型读成非 minified 状态，所以读入后要用 `obsm` 里已有的两个字段调用 `minify_adata`（`cellxgene_census_model.md`）。
- 只有 minified 数据也能做下游分析，靠的是模型的生成部分；`all_stats=False` 是因为 count 统计量对 minified 模型没有意义（`cellxgene_census_model.md` 及其输出里的警告）。
- 差异表达表里：`proba_de` 接近 1 表示有差异；`lfc_mean`、`lfc_median` 为正表示在 `idx1` 里上调；`is_de_fdr_0.05` 是按 FDR 0.05 判定的结果，目标水平用 `fdr_target` 改（`cellxgene_census_model.md`）。
- 需要原始 count 时只下载感兴趣的细胞和基因，快得多；census 的版本要和训练模型时用的一致，教程用 `cellxgene_census.open_soma(census_version="2023-12-15")`（`cellxgene_census_model.md`）。

## 文档没说的

- 这张卡在这台电脑上没有连过 S3。用本地替代品在 1.5.3 上确认了第三、四块的调用顺序能跑通（实测，替代数据）。
- 页面没有解释为什么要 `del adata.uns["_scvi_adata_minify_type"]`。用替代数据试：不删这一行，读模型时报 `KeyError: 'scvi_latent_qzm not found in adata.obsm.'`，因为文件里的键是 `_scvi_latent_qzm`（实测，替代数据）。
- 页面没有演示把自己的数据接到 census 模型上；它只对同一份数据里的非 primary 细胞用了 `load_query_data`，并且没有再训练。
- 教程筛基因用的 `scale1`、`scale2` 最大值大于 `1e-4`，页面没有给出这个阈值的理由。
- 教程开头写用 Plotly 画交互式火山图和热图，代码实际用的是 plotnine 和 scanpy 的 dotplot。
- 教程里 `cellxgene_census.get_anndata(column_names=...)` 的输出有 FutureWarning，提示改用 `obs_column_names`、`var_column_names`。
- 教程的 `adata, model` 之后又把 `adata` 重新赋值成从 census 下载的 count；照抄时注意变量被覆盖。
- 提醒：`sc.read(..., backup_url=...)` 会把文件下载到 `ADATA_PATH`（玩具例子 47 MB）；教程没有给 `pull_from_s3` 的 `cache_dir`，输出里模型落在一个临时目录。
