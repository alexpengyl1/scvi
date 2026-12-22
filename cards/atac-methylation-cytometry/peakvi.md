---
id: peakvi
title: PeakVI：scATAC-seq 的潜空间与差异可及性
category: atac-methylation-cytometry
class: scvi.model.PEAKVI
zh: 只有 scATAC-seq 的细胞 × peak 矩阵，要降维、聚类、去批次，并找出各簇特有的开放区域
en: You have a scATAC-seq cell-by-peak matrix and want a latent space for clustering and batch correction, plus the regions that are differentially accessible between clusters
input: AnnData，细胞 × 区域，二值或 count 都可以，放在 .X；很少检出的 peak 已经去掉；多批次时 obs 里有批次列
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid() 的 accessibility 矩阵（400 细胞 × 100 区域），scvi-tools 1.5.3，训练 2 轮，骨架四块原样跑通（只换了比较的簇名）；教程的数据下载没有运行"
sources:
  - references/tutorials/atac/PeakVI.md
  - references/user-guide/models/peakvi.md
  - references/api/scvi.model.PEAKVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

MODEL_DIR = "peakvi_model"
PEAKVI_LATENT_KEY = "X_peakvi"
PEAKVI_CLUSTERS_KEY = "clusters_peakvi"
GROUP_1, GROUP_2 = "3", "0"     # clusters to compare
```

```python
# Step: register the data, build, train and save PeakVI
# Input: adata (cells x peaks)
# Output: trained model, saved in MODEL_DIR
scvi.model.PEAKVI.setup_anndata(adata)
model = scvi.model.PEAKVI(adata)
model.train()
model.save(MODEL_DIR, overwrite=True)
```

```python
# Step: latent space, neighbours, UMAP and clusters
# Input: trained model
# Output: obsm["X_peakvi"], obsm["X_umap"], obs["clusters_peakvi"]
latent = model.get_latent_representation()
adata.obsm[PEAKVI_LATENT_KEY] = latent
sc.pp.neighbors(adata, use_rep=PEAKVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.2)
sc.tl.leiden(adata, key_added=PEAKVI_CLUSTERS_KEY, resolution=0.2)
```

```python
# Step: differential accessibility, cluster against cluster and cluster against the rest
# Input: trained model, obs["clusters_peakvi"]
# Output: one table of regions per comparison
da_two = model.differential_accessibility(
    groupby=PEAKVI_CLUSTERS_KEY, group1=GROUP_1, group2=GROUP_2, test_mode="two"
)
da_rest = model.differential_accessibility(groupby=PEAKVI_CLUSTERS_KEY, group1=GROUP_1)
da_idx = model.differential_accessibility(
    idx1=adata.obs[PEAKVI_CLUSTERS_KEY] == GROUP_1,
    idx2=adata.obs[PEAKVI_CLUSTERS_KEY] == GROUP_2,
    test_mode="two",
)
top = da_rest.loc[da_rest.is_da_fdr].sort_values("prob_da", ascending=False).head(10)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 每个细胞的 z；维数不设时由区域数决定（教程 33142 个区域得到 13 维） | `adata.obsm["X_peakvi"]` |
| `model.differential_accessibility(groupby=..., group1=..., group2=...)` | 每个区域一行：`prob_da`、`is_da_fdr`、`bayes_factor`、`effect_size`、`emp_effect`、`est_prob1/2`、`emp_prob1/2` | 返回的 DataFrame |
| `model.get_normalized_accessibility()` | 细胞 × 区域的可及性概率估计 | 返回的 DataFrame |
| `model.save(MODEL_DIR)` / `PEAKVI.load(MODEL_DIR, adata=adata)` | 保存和读回模型；读回时要给结构相同的 AnnData | `MODEL_DIR/model.pt` |

## 要点

- `max_epochs` 默认 500，实际按验证集重建损失早停；数据越大需要的轮数越少，所以显示的预计训练时间通常偏长，教程数据大约一半轮数就收敛（`tutorials/atac/PeakVI.md` 的 Important）。
- 多批次时在 `setup_anndata` 里给 `batch_key`，模型会把这个因素从潜空间里去掉；做差异可及性时建议加 `batch_correction=True`，让模型从多个批次采样（`PeakVI.md` 正文和 Important）。
- 两种指定比较对象的写法结果等价：用分组列（`groupby`、`group1`、`group2`），或直接给细胞的布尔掩码、下标（`idx1`、`idx2`）；只给 `group1` 或 `idx1` 时和其余所有细胞比（`PeakVI.md`）。
- 结果的读法：`prob_da` 是差异超过最小效应（默认 0.05）的概率；`is_da_fdr` 是保守的是否差异的判定；`bayes_factor` 没有公认阈值；`effect_size = est_prob2 - est_prob1`，`emp_effect = emp_prob2 - emp_prob1`（`PeakVI.md`）。
- 找某个簇的 marker 区域用单侧检验，两个簇互相比用双侧检验（`test_mode="two"`）（`PeakVI.md`）。
- 模型把“区域是否检出”建成 Bernoulli，概率是 细胞潜变量决定的可及性 × 细胞因子 × 区域因子；输入二值或 count 都行（`user-guide/models/peakvi.md`）。
- 局限：实际上需要 GPU；潜空间不像线性方法那样可解释（`user-guide/models/peakvi.md`）。

## 文档没说的

- 页面的 Important 说下面的代码演示了 `batch_correction=True`，但代码单元里的四个调用都没有传这个参数。
- `test_mode` 不在 `PEAKVI.differential_accessibility` 的签名和文档里，它经 `**kwargs` 传到 `DifferentialComputation.get_bayes_factors`；那里的默认值是 `"three"`（升高和降低分开算，取较大的概率），`"two"` 是两个方向的概率相加（实测，读 1.5.3 源码）。
- `two_sided=...` 在 PEAKVI 上报 `TypeError`；它是 POISSONVI 的参数（实测）。
- `effect_size` 确实等于 `est_prob2 - est_prob1`：group1 里更开放的区域是负值，筛 marker 时注意方向（实测）。
- 页面解释 `prob_da` 时写的是 cluster 0 和其余细胞比，而对应的代码比的是 cluster 3。
- 教程没有解释 `min_dist=0.2`；`resolution=0.2` 页面说是为了得到比默认更少的簇。
- 提醒：教程直接下载了预处理好的数据；从原始矩阵开始时，过滤 peak 的写法见 `poissonvi` 这张卡（`sc.pp.filter_genes(adata, min_cells=...)`，阈值是 5% 的细胞）。
