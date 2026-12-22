---
id: cite-plus-scrna-integration
title: totalVI：CITE-seq 与 scRNA-seq 一起整合并补蛋白
category: multimodal
class: scvi.model.TOTALVI
zh: 一部分数据集是 CITE-seq、另一部分只有 RNA（或蛋白面板不同），所有数据都在手上，要整合到同一个潜空间并给没测蛋白的细胞补出蛋白表达
en: Some datasets are CITE-seq and others are RNA only (or use different protein panels), all data are at hand, and you want one latent space plus imputed protein for the cells that lack it
input: 一个 AnnData，原始 count 在 .X，obs 里有批次列，蛋白 count 是 obsm 里的 DataFrame；没测蛋白的批次，蛋白整批填 0
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，把 batch_1 的蛋白整批填 0，scvi-tools 1.5.3，训练 2 轮，骨架五块原样跑通（N_HVG 改成 80）；教程里和 held-out 蛋白比较相关性的部分没有运行（环境里没有 plotnine）"
sources:
  - references/tutorials/multimodal/cite_scrna_integration_w_totalVI.md
  - references/user-guide/models/totalvi.md
  - references/api/scvi.model.TOTALVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

BATCH_KEY = "batch"
PROTEIN_KEY = "protein_expression"   # obsm key, DataFrame of protein counts
CITE_BATCH = "PBMC10k"               # batch with measured protein, used for imputation
N_HVG = 4000
```

```python
# Step: select highly variable genes per batch on the counts in .X
# Input: adata; cells without protein have all-zero rows in obsm[PROTEIN_KEY]
# Output: adata subset to N_HVG genes
sc.pp.highly_variable_genes(
    adata, batch_key=BATCH_KEY, flavor="seurat_v3", n_top_genes=N_HVG, subset=True
)
```

```python
# Step: register the data, build and train totalVI
# Input: adata with obs[BATCH_KEY] and obsm[PROTEIN_KEY]
# Output: trained model
scvi.model.TOTALVI.setup_anndata(
    adata, batch_key=BATCH_KEY, protein_expression_obsm_key=PROTEIN_KEY
)
model = scvi.model.TOTALVI(adata, latent_distribution="normal", n_layers_decoder=2)
model.train()
```

```python
# Step: latent space; protein and RNA predicted as if every cell came from CITE_BATCH
# Input: trained model
# Output: obsm["X_totalVI"], obsm["protein_fg_prob"], DataFrames rna and protein
TOTALVI_LATENT_KEY = "X_totalVI"
PROTEIN_FG_KEY = "protein_fg_prob"
adata.obsm[TOTALVI_LATENT_KEY] = model.get_latent_representation()
adata.obsm[PROTEIN_FG_KEY] = model.get_protein_foreground_probability(transform_batch=CITE_BATCH)
rna, protein = model.get_normalized_expression(
    transform_batch=CITE_BATCH, n_samples=25, return_mean=True
)
```

```python
# Step: neighbours, UMAP and clusters on the latent space
# Input: obsm["X_totalVI"]
# Output: obsm["X_umap"], obs["leiden_totalVI"]
TOTALVI_CLUSTERS_KEY = "leiden_totalVI"
sc.pp.neighbors(adata, use_rep=TOTALVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.4)
sc.tl.leiden(adata, key_added=TOTALVI_CLUSTERS_KEY)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 所有细胞（有蛋白和没蛋白的）的联合 z | `adata.obsm["X_totalVI"]` |
| `model.get_normalized_expression(transform_batch=CITE_BATCH, n_samples=25, return_mean=True)` | 去噪 RNA 和去噪蛋白两个 DataFrame；没测蛋白的细胞得到的是补出来的值，背景已去掉 | 变量 `rna`、`protein` |
| 同上，加 `include_protein_background=True, sample_protein_mixing=False` | 前景加背景的蛋白期望值，只用于和原始测量值比较 | 变量 `protein_means` |
| `model.get_protein_foreground_probability(transform_batch=CITE_BATCH)` | 每个细胞每个蛋白的前景概率（DataFrame） | `adata.obsm["protein_fg_prob"]` |

## 要点

- 标记“这个批次没测这个蛋白”的方法：这个批次所有细胞的这个蛋白都填 0，scvi-tools 自动识别为缺失（`tutorials/multimodal/cite_scrna_integration_w_totalVI.md` 的 Important）。
- 蛋白补全的质量依赖各数据集在潜空间里混合得好不好；前提是各数据集的细胞亚群大体相同（`cite_scrna_integration_w_totalVI.md`）。
- `transform_batch` 让模型预测“如果这些细胞来自给定的批次，表达会是什么”；这里给有蛋白的批次，没测蛋白的细胞由此得到补全值（`cite_scrna_integration_w_totalVI.md` 的 Note）。
- 默认返回的去噪蛋白去掉了预期的背景成分，下游分析建议用它；只有在和原始测量值比较时才加 `include_protein_background=True`（`cite_scrna_integration_w_totalVI.md` 的 Important）。
- 补全值带着 `transform_batch` 那个批次的技术特点：教程里 CD15 在 PBMC10k 里捕获得差，补出的 CD15 和实测值的相关只有 0.084（`cite_scrna_integration_w_totalVI.md`）。
- 同样的做法可以整合蛋白面板不同的 CITE-seq 数据集（`cite_scrna_integration_w_totalVI.md`）。
- 建模型时出现 `Some proteins have all 0 counts in some batches` 的警告是预期的；某个蛋白全 0 是真实结果而不是没测时，用 `override_missing_proteins=True`。检测到缺失蛋白时，`train()` 的对抗分类器默认打开，帮助批次混合（`api/scvi.model.TOTALVI.md`）。

## 文档没说的

- 教程没有解释 `n_layers_decoder=2`（默认 1，见 `api/scvi.module.TOTALVAE.md`）和 `n_top_genes=4000`；`latent_distribution="normal"` 就是默认值。
- 教程的 `highly_variable_genes` 没有传 `layer`，用的是 `.X`；`setup_anndata` 也没有传 `layer`。提醒：照这个写法，`.X` 必须是原始 count。
- `get_protein_foreground_probability` 返回 DataFrame，可以直接放进 `obsm`；`get_normalized_expression` 返回的 `protein` 列名就是 `obsm[PROTEIN_KEY]` 的列名（实测）。
- 提醒：`CITE_BATCH` 选蛋白测得好的那个批次；有多个 CITE-seq 批次时可以给一个列表，结果是这些批次的平均（`api/scvi.model.TOTALVI.md` 的 `transform_batch` 说明）。
- 之后还会有新样本要加入时，改用 `totalvi-reference-mapping` 这张卡的参数训练。
