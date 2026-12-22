---
id: poissonvi
title: PoissonVI：用 fragment count 建模 scATAC-seq
category: atac-methylation-cytometry
class: scvi.external.POISSONVI
zh: scATAC-seq 想保留定量信息而不是二值化，用 fragment count 做降维、聚类和差异可及性
en: You want to keep the quantitative signal of scATAC-seq instead of binarising it, and use fragment counts for the latent space, clustering and differential accessibility
input: AnnData，细胞 × 区域；.X 是 read count 时先换算成 fragment count 存到 fragments 层；多批次时 obs 里有批次列
version: 1.5.2
tested: "yes | 自己造的 read count 矩阵（400 细胞 × 100 区域，偶数为主），scvi-tools 1.5.3，训练 2 轮，骨架五块原样跑通（只换了比较的簇名）；教程的 10x 数据下载和 read_10x_atac 没有运行"
sources:
  - references/tutorials/atac/PoissonVI.md
  - references/user-guide/models/poissonvi.md
  - references/api/scvi.external.POISSONVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

MODEL_DIR = "poissonvi_model"
POISSONVI_LATENT_KEY = "X_poissonvi"
POISSONVI_CLUSTERS_KEY = "clusters_poissonvi"
GROUP_1 = "3"                  # cluster whose marker peaks are wanted
```

```python
# Step: convert read counts to fragment counts, drop peaks seen in under 5% of cells
# Input: adata (cells x peaks) with read counts in .X
# Output: layers["fragments"], fewer peaks
scvi.data.reads_to_fragments(adata)
min_cells = int(adata.shape[0] * 0.05)
sc.pp.filter_genes(adata, min_cells=min_cells)
```

```python
# Step: register the fragment layer, build, train and save PoissonVI
# Input: adata with layers["fragments"]
# Output: trained model, saved in MODEL_DIR
scvi.external.POISSONVI.setup_anndata(adata, layer="fragments")
model = scvi.external.POISSONVI(adata)
model.train()
model.save(MODEL_DIR, overwrite=True)
```

```python
# Step: latent space, neighbours, UMAP and clusters
# Input: trained model
# Output: obsm["X_poissonvi"], obsm["X_umap"], obs["clusters_poissonvi"]
latent = model.get_latent_representation()
adata.obsm[POISSONVI_LATENT_KEY] = latent
sc.pp.neighbors(adata, use_rep=POISSONVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.2)
sc.tl.leiden(adata, key_added=POISSONVI_CLUSTERS_KEY, resolution=0.2)
```

```python
# Step: marker peaks of one cluster, one-sided test
# Input: trained model, obs["clusters_poissonvi"]
# Output: da_peaks_filt, peaks present in at least 5% of the cluster's cells
da_peaks = model.differential_accessibility(
    adata, groupby=POISSONVI_CLUSTERS_KEY, group1=GROUP_1, mode="vanilla", two_sided=False
)
da_peaks_filt = da_peaks[(da_peaks.emp_prob1 >= 0.05)]
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `scvi.data.reads_to_fragments(adata)` | 近似的 fragment count | `adata.layers["fragments"]` |
| `model.get_latent_representation()` | 每个细胞的 z；维数不设时由区域数决定（教程 33142 个区域得到 13 维） | `adata.obsm["X_poissonvi"]` |
| `model.differential_accessibility(adata, groupby=..., group1=..., mode="vanilla", two_sided=False)` | 每个区域一行：`proba_m1`、`proba_m2`、`bayes_factor`、`scale1/2`、`emp_prob1/2`、`emp_effect`、`comparison` | 返回的 DataFrame |
| `model.get_normalized_accessibility()` | 细胞 × 区域的标准化可及性，默认去掉区域因子 | 返回的 DataFrame |
| `model.save(MODEL_DIR)` / `POISSONVI.load(MODEL_DIR, adata=adata)` | 保存和读回模型 | `MODEL_DIR/model.pt` |

## 要点

- 常规流程给出的是 read count 矩阵，偶数比奇数多，不容易用标准的计数分布建模；页面建议改用 fragment count。近似换算是把 read count 取到最近的偶数再除以 2；不想近似时可以用 Signac 的 `FeatureMatrix` 直接数 fragment（`tutorials/atac/PoissonVI.md` 的 Important）。
- 判断手里的矩阵是哪一种：数一数矩阵里 1 和 2 的个数，2 比 1 多就是 read count（`PoissonVI.md`）。
- `scvi.data.reads_to_fragments(adata)` 把换算结果存进 `layers["fragments"]`，登记时用 `layer="fragments"`；多批次时再加 `batch_key`（`PoissonVI.md`）。
- 教程去掉在不到 5% 细胞里检出的 peak（115554 个减到 33142 个），理由是让训练更快（`PoissonVI.md`）。
- `max_epochs` 默认 500，实际按验证集重建损失早停，教程数据大约一半轮数收敛（`PoissonVI.md` 的 Important）。
- 找 marker 区域用单侧检验（`two_sided=False`），再用 `emp_prob1 >= 0.05` 只留在这个簇至少 5% 细胞里出现的 peak；多批次时建议加 `batch_correction=True`（`PoissonVI.md` 正文和 Important）。
- `differential_expression` 在这个模型上没有实现，要用 `differential_accessibility`；`get_normalized_accessibility` 默认去掉区域因子，`normalize_regions=True` 把它加回来，结果更接近输入的量级（`user-guide/models/poissonvi.md`）。

## 文档没说的

- 页面没有解释为什么用 `mode="vanilla"`；`differential_accessibility` 的默认值是 `"change"`（`api/scvi.external.POISSONVI.md`）。默认的 `change` 模式结果多出 `proba_de`、`lfc_*`、`is_de_fdr_0.05` 这些列（实测）。
- 把 read count 直接登记（不指定 fragments 层）时，`setup_anndata` 只给出一条 UserWarning（`adata.X does not contain fragment count data...`），不会报错（实测）。
- `emp_effect` 在这里是 `emp_prob1 - emp_prob2`（教程输出第一行：0.346 − 0.152 = 0.194），group1 里更常见的 peak 是正值；PeakVI 的 `effect_size`、`emp_effect` 是反过来的（第 2 组减第 1 组）。页面没有说明这个差别。
- `get_normalized_accessibility()` 返回的 DataFrame 每个细胞的行和为 1（实测）。
- 教程没有解释 `min_dist=0.2`；`resolution=0.2` 的代码注释说是为了得到比默认更少的簇。
- 提醒：10x 的 peak 矩阵用 `scvi.data.read_10x_atac(目录)` 读成 AnnData（教程的写法，这里没有运行）。
