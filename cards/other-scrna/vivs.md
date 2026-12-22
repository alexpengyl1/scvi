---
id: vivs
title: VIVS：找出表达和某个外部响应（如 niche 组成）条件相关的基因
category: other-scrna
class: scvi.external.VIVS
zh: 想知道哪些基因在扣除其他所有基因的信息之后，仍然和一个外部量（空间邻域的细胞组成、蛋白表达等）有关，并且要有 FDR 控制的 p 值时用
en: You want FDR-controlled p-values for which genes remain dependent on an external response (niche composition, protein expression, ...) after conditioning on all other genes
input: 原始 count 在 layers["counts"]；obsm 里有响应矩阵 Y（细胞 × 特征）；教程的 Y 由 obsm["spatial"]、样本列和细胞类型列算出
version: 1.5.0.post1
tested: "yes | scvi.data.synthetic_iid（800 细胞，40 基因，自己加随机空间坐标），scvi-tools 1.5.3，两个模型的 max_epochs 都改成 3，n_clusters_list 改成 5、10、20，n_mc_samples 改成 20；骨架全部跑通，另外试了不传 x_model 的写法和 get_cell_scores。plot_hier_importance 没有运行（这个环境没有 plotnine）；教程的 Xenium 数据（1.11 GB）没有下载"
sources:
  - references/tutorials/use_cases/VIVS_niche_gene_selection.md
  - references/user-guide/models/vivs.md
  - references/api/scvi.external.VIVS.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import numpy as np
import pandas as pd
import scvi
from scvi.external import VIVS
from sklearn.neighbors import NearestNeighbors

SAMPLE_KEY, LABELS_KEY, Y_KEY = "sample", "cell_type", "niche_composition"
```

```python
# Step: response Y = cell-type composition of each cell's k nearest spatial neighbours, per slide
# Input: obsm["spatial"], obs[SAMPLE_KEY], obs[LABELS_KEY]
# Output: obsm[Y_KEY], cells x cell types
def compute_niche_composition(adata, k_nn=20, sample_key="sample", labels_key="cell_type",
                              cell_coordinates_key="spatial", niche_composition_key="niche_composition"):
    cell_types = adata.obs[labels_key].astype("category")
    one_hot = pd.get_dummies(cell_types).values.astype(np.float32)
    niche_composition = np.zeros((adata.n_obs, one_hot.shape[1]), dtype=np.float32)
    for sample in adata.obs[sample_key].unique():
        mask = (adata.obs[sample_key] == sample).values
        coords = adata.obsm[cell_coordinates_key][mask]
        n_neighbors = min(k_nn + 1, mask.sum())
        _, indices = NearestNeighbors(n_neighbors=n_neighbors).fit(coords).kneighbors(coords)
        niche_composition[mask] = one_hot[mask][indices[:, 1:]].mean(axis=1)  # column 0 is the cell itself
    adata.obsm[niche_composition_key] = niche_composition

compute_niche_composition(adata, k_nn=20, sample_key=SAMPLE_KEY, labels_key=LABELS_KEY, niche_composition_key=Y_KEY)
```

```python
# Step: train a plain scVI model (the knockoff sampler), then VIVS on top of it
# Input: adata with layers["counts"], obs[SAMPLE_KEY], obsm[Y_KEY]
# Output: trained vivs_model
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=SAMPLE_KEY)
scvi_model = scvi.model.SCVI(adata)
scvi_model.train(
    max_epochs=200, early_stopping=True, check_val_every_n_epoch=1,
    batch_size=512, plan_kwargs={"lr": 5e-4},
)
VIVS.setup_anndata(adata, y_obsm_key=Y_KEY, layer="counts", batch_key=SAMPLE_KEY)
vivs_model = VIVS(adata, x_model=scvi_model)
vivs_model.train(max_epochs=200)
```

```python
# Step: p-values per gene cluster at several resolutions, and per gene on the validation cells
# Input: trained vivs_model
# Output: res (xarray Dataset), pvalues (genes x features of Y)
res = vivs_model.get_hier_importance(
    n_clusters_list=[50, 100, 200], batch_size=8192, n_mc_samples=100
)
vivs_model_res = vivs_model.get_importance(indices=vivs_model.validation_indices, n_mc_samples=200)
pvalues = vivs_model_res["pvalues"]
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `vivs_model.get_importance(indices=vivs_model.validation_indices, n_mc_samples=200)` | 字典：`pvalues`、`padj`（基因 × Y 的特征）、`obs_ts`、`null_ts` | 返回的 dict |
| `vivs_model.get_hier_importance(n_clusters_list=[50, 100, 200], ...)` | xarray Dataset：`pval`、`padj`（分辨率 × 基因 × 特征）、`cluster_assignment`；分辨率里自动加上“每个基因一类”的最细一级 | 返回的 Dataset |
| `plot_hier_importance(res, theme_kwargs={"figure_size": (15, 3)})` | 多分辨率显著性的树状图（需要 plotnine） | 图 |
| `vivs_model.get_cell_scores(gene_ids=[...])` | 指定基因的逐细胞（未求和）重要性分数 | 返回的 dict |
| `vivs_model.validation_indices` | 留出的验证集细胞的下标，p 值默认在它上面算 | 模型属性 |

## 要点

- VIVS 是 conditional randomization test（CRT）：检验基因表达 X 和外部响应 Y 是否条件相关，即在控制了其余所有基因之后这个基因是否还带有关于 Y 的信息；给出经 Benjamini-Hochberg 校正、FDR 受控的 p 值（`tutorials/use_cases/VIVS_niche_gene_selection.md`、`user-guide/models/vivs.md`）。
- 两个部件、两个阶段：先拟合 X 的生成模型（只用来抽 “knockoff” 替换值），冻结后再拟合由 X 预测 Y 的 importance-score 网络。这个顺序是 CRT 成立的前提，knockoff 采样器不能沾到 Y 的信息（`vivs.md`）。
- 传 `x_model=scvi_model` 就复用已训练好的模型（冻结）当 knockoff 采样器，`VIVS.train()` 只训练第二阶段。要求 `x_model.module` 是 `scvi.module.VAE` 或其子类：`SCVI`、`SCVIVA`、`LinearSCVI`、`AUTOZI`、`SCANVI` 可以；`DestVI`、`RESOLVI`、`TOTALVI`、`MULTIVI`、`PEAKVI`、`CondSCVI`、`AmortizedLDA` 不行（`vivs.md` 的兼容表）。
- 教程的 Y 是每个细胞 20 个最近空间邻居的细胞类型组成，只在同一张切片（`sample`）内找邻居，因为不同切片的坐标不可比（`VIVS_niche_gene_selection.md`）。
- `get_hier_importance` 按 decoder 输出的相关性把基因聚成几个分辨率的簇，在每个分辨率上用成组的 knockoff 重做检验。较粗的分辨率汇总相关基因的证据，对弱而分散的效应更有检出力；最细的一级定位到单个基因（`VIVS_niche_gene_selection.md`）。
- 局限：p 值是否校准取决于生成模型对表达的拟合质量，拟合差会抬高假发现率；运行时间随基因数增长，超过几千个基因时建议先缩小基因集（`vivs.md`）。
- 校准检查的做法：用几个“真”基因的表达构造一个半合成的响应，其他基因在验证集上的 p 值应当接近 Uniform(0, 1)（均值约 0.5），真基因的 p 值应当很小；教程里得到均值 0.528（`VIVS_niche_gene_selection.md`）。

## 文档没说的

- 教程没有解释 scVI 的 `max_epochs=200, batch_size=512, lr=5e-4`、VIVS 的 `max_epochs=200`，以及 `n_clusters_list=[50, 100, 200]`、`batch_size=8192`、`n_mc_samples=100` 和 `200` 的取值。
- 教程写的是 `pvalues = vivs_model_res["pvalues"][:, 0]`，只取了 Y 的第 0 列（第一个细胞类型），页面没有说明；`pvalues` 的形状是（基因数，Y 的特征数），骨架保留了整张表（实测）。
- Y 是 ndarray 时特征被编号为 0、1、2…（日志里有 “Generating sequential column names”），结果里的 `feature` 坐标就是这些编号；对应到细胞类型要按标签列的类别顺序（实测；`pd.get_dummies` 的列顺序）。
- 没有装 plotnine 时 `from scvi.external.vivs import plot_hier_importance` 可以导入，调用时报 `ModuleNotFoundError: Please install ['plotnine'] to use this functionality.`（实测）。
- `train_size` 默认 0.9，所以 `validation_indices` 是 10% 的细胞（实测 800 个里 80 个；`api/scvi.external.VIVS.md`）。
- 默认的 `train()` 下 `vivs_model.history` 只有训练项（实测）。
- 提醒：教程在 48 GB 显存的 GPU 上用 `batch_size=8192` 时输出里也出现了一条显存分配失败的警告；机器小的时候先把这个值调小。
- 提醒：这里的显著是“条件相关”，不是“在某种 niche 里表达更高”；方向和大小要另外看表达或 `get_cell_scores`。
