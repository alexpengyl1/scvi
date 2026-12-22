---
id: preprocess-by-data-type
title: 各类数据的预处理：scRNA、scATAC、CITE-seq、multiome
category: data-prep
class: -
zh: 训练模型之前，按数据类型做选基因、过滤 peak、合并蛋白 panel、给单模态数据补空 modality
en: Before training, do the preprocessing each data type needs - gene selection, peak filtering, combining protein panels, padding single-modality data with an empty modality
input: scRNA 和 CITE-seq 是原始 count；scATAC 是细胞 × peak 矩阵（10x 的 peak 矩阵文件夹）；multiome 的各数据集要用同一套 peak
version: 1.4.2
tested: "yes | scvi-tools 1.5.3。四段都跑通：scRNA、CITE-seq、multiome 用 scvi.data.synthetic_iid() 建的 AnnData / MuData；scATAC 用自己写的小 10x 文件夹（matrix.mtx、peaks.bed、barcodes.tsv）测 read_10x_atac。muon 没有装，muon.read_10x_mtx / read_10x_h5 和下载真实数据没有运行"
sources:
  - references/tutorials/use_cases/preprocessing.md
  - references/api/scvi.data.read_10x_atac.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import anndata as ad
import mudata as md
import numpy as np
import scanpy as sc
import scvi

BATCH_KEY = "batch"        # obs column naming the batch
```

```python
# Step: scRNA-seq - keep counts, normalise, select highly variable genes per batch
# Input: adata with raw counts in .X and obs[BATCH_KEY]
# Output: adata with 2000 genes, layers["counts"]; all genes kept in adata.raw
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # keep full dimension safe
sc.pp.highly_variable_genes(
    adata, n_top_genes=2000, flavor="seurat_v3", layer="counts", subset=True, batch_key=BATCH_KEY
)
```

```python
# Step: scATAC-seq - read a 10x peak matrix, drop peaks detected in under 5% of cells
# Input: data_path, folder with matrix.mtx, peaks.bed, barcodes.tsv
# Output: adata_atac (cells x peaks), var has chr / start / end
adata_atac = scvi.data.read_10x_atac(data_path)
min_cells = int(adata_atac.shape[0] * 0.05)
sc.pp.filter_genes(adata_atac, min_cells=min_cells)
```

```python
# Step: CITE-seq - combine two datasets, keep shared proteins, put 4000 selected genes in a new modality
# Input: mdata1, mdata2 with modalities "rna" and "prot", obs["batch"] set in each "rna"
# Output: mdata with "rna" (all genes), "prot", "rna_subset" (4000 genes, layers["counts"])
rna_c = ad.concat([mdata1.mod["rna"], mdata2.mod["rna"]])
rna_c.obs_names_make_unique()
prot_c = ad.concat([mdata1.mod["prot"], mdata2.mod["prot"]])
prot_c.obs_names_make_unique()
mdata = md.MuData({"rna": rna_c, "prot": prot_c})
mdata.mod["rna"].layers["counts"] = mdata.mod["rna"].X.copy()
sc.pp.normalize_total(mdata.mod["rna"])
sc.pp.log1p(mdata.mod["rna"])
sc.pp.highly_variable_genes(mdata.mod["rna"], n_top_genes=4000, flavor="seurat_v3", layer="counts")
mdata.mod["rna_subset"] = mdata.mod["rna"][:, mdata.mod["rna"].var["highly_variable"]].copy()
mdata = md.MuData(mdata.mod)
```

```python
# Step: multiome + RNA-only - pad the RNA-only data with an all-zero ATAC modality, combine, filter
# Input: mdata_multiome ("rna" + "atac"), mdata_expr ("rna" only), var names already unique
# Output: mdata_mo with obs["dataset"]; features detected in under 10% of cells removed
empty_atac = ad.AnnData(
    X=np.zeros((mdata_expr.n_obs, mdata_multiome.mod["atac"].n_vars)),
    var=mdata_multiome.mod["atac"].var.copy(),
    obs=mdata_expr.obs.copy(),
)
mdata_expr.mod["atac"] = empty_atac
mdata_mo = md.concat([mdata_multiome, mdata_expr], label="dataset")
sc.pp.filter_genes(mdata_mo.mod["rna"], min_cells=int(mdata_mo.mod["rna"].shape[0] * 0.1))
sc.pp.filter_genes(mdata_mo.mod["atac"], min_cells=int(mdata_mo.mod["atac"].shape[0] * 0.1))
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `sc.pp.highly_variable_genes(..., subset=True, batch_key=...)` | adata 只剩选中的基因；`var` 多出 `highly_variable_nbatches` 等列 | `adata`，全部基因留在 `adata.raw` |
| `scvi.data.read_10x_atac(data_path)` | 细胞 × peak 的 AnnData，`obs["batch_id"]`，`var` 有 `chr`、`start`、`end` | `adata_atac` |
| `ad.concat([...])`（CITE-seq） | 默认只留两边共有的基因和蛋白 | `rna_c`、`prot_c` |
| `mdata.mod["rna_subset"]` | 4000 个高变基因的 count 和标准化值 | MuData 的新 modality |
| `md.concat([...], label="dataset")` | 合并后的 MuData，来源记在 `obs["dataset"]`（`"0"`、`"1"`） | `mdata_mo` |
| `adata.write_h5ad(...)` / `mdata.write(...)` | 预处理后的文件，供对应教程直接读入 | `.h5ad` / `.h5mu` |

## 要点

- 模型要求的数据和 Scanpy / Seurat 流程里过滤、汇总之后的数据一样（`tutorials/use_cases/preprocessing.md`）。
- scVI 和 scANVI 在运行时间上可以用全部基因，但为了整合效果通常建议选高变基因，页面给的理由是这样能去掉批次特有基因带来的批次特有变异（`preprocessing.md`）。
- `seurat_v3` 提示数据不是 count 时：页面的数据里有 SoupX 校正过的 count。模型可以跑非负实数，但要确认这些值确实是伪 count，不是别的标准化结果（`preprocessing.md` 的 Important）。
- PeakVI 的输入是细胞 × 区域矩阵；10x 数据用 `scvi.data.read_10x_atac`，SnapATAC、ArchR 也能生成这种矩阵。过滤很少检测到的 peak 是为了训练更快（`preprocessing.md`）。
- MultiVI 要求各数据集用同一套特征；scATAC 数据要先处理成同一套 peak，可以用 SnapATAC、ArchR、CellRanger（`preprocessing.md` 的 Important）。
- MultiVI 要求所有 modality 的细胞完全配对，所以只有 RNA 的数据要先补一个全 0 的 `atac` modality 再合并（`preprocessing.md`）。
- 空间转录组的模型和教程（DestVI、resolVI、gimVI、Tangram、Stereoscope、Cell2location、scVIVA）已经移到 scviva-tools，预处理看那边的教程（`preprocessing.md`）。

## 文档没说的

- 页面没有解释这些数值：scRNA 的 `n_top_genes=2000`，CITE-seq 的 `n_top_genes=4000`，scATAC 的 5%，multiome 的 10%。
- CITE-seq 部分选高变基因时没有写 `batch_key`，标准化没有写 `target_sum`，页面没有说明原因。
- 页面说 `batch_key` 的做法是“每个数据集各自选高变基因再取交集”，这是页面的说法，没有给出细节。
- 过滤 modality 之后 MuData 自己显示的 `n_vars` 不变（页面输出里仍是 135155）；调用 `mdata.update()` 之后才更新（实测 mudata 0.4.2）。各 modality 的形状以 `mdata.mod[...]` 为准。
- `scvi-new` 环境没有 muon：`muon.read_10x_mtx`、`muon.read_10x_h5` 不能用；`mudata`（0.4.2）已装，`md.MuData`、`md.concat` 可以用（实测）。
- 提醒：两批 CITE-seq 的 RNA 和蛋白分开合并，各自做了 `obs_names_make_unique()`；两个 modality 的细胞顺序要一致，合并后可以检查 `mdata.mod["rna"].obs_names` 和 `mdata.mod["prot"].obs_names` 是否相同。
