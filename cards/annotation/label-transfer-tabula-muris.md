---
id: label-transfer-tabula-muris
title: 标签迁移：有标签的参考数据和没标签的新数据一起训练（scVI → scANVI）
category: annotation
class: scvi.model.SCANVI
zh: 一份数据有完整的细胞类型标签，另一份没有，两份都在手上，要一起整合并把标签迁移到没标签的那份（de novo 整合，不是参考映射）
en: One dataset is fully labelled and another is not, both are at hand, and they are integrated together while the labels are transferred to the unlabelled one (de novo integration, not reference mapping)
input: 两份数据的 .X 都是原始 count（Smart-seq2 这类全长数据先按基因长度校正），obs 里有区分两份数据的一列；参考数据的 obs 里有细胞类型
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid(n_genes=2500, sparse_format='csr_matrix')，一个批次当有标签的参考，另一个当 query，基因长度表是随机造的，scvi-tools 1.5.3，scVI 和 scANVI 各训练 3 轮；基因长度校正、合并、选基因、scVI、建标签列、scANVI、predict、混淆矩阵全部跑通；下载 Tabula Muris 数据和基因长度文件没有运行"
sources:
  - references/tutorials/scrna/tabula_muris.md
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

BATCH_KEY = "tech"                    # obs column telling the two datasets apart
LABEL_KEY = "cell_ontology_class"     # obs column with the cell types
REF_VALUE = "SS2"                     # value of BATCH_KEY for the labelled reference
```

```python
# Step: full-length data only (Smart-seq2) - normalise counts by gene length, round to integers
# Input: adata_ss2 with sparse raw counts; gene_len, DataFrame indexed by gene, first column = length
# Output: adata_ss2 restricted to genes with a known length, counts rescaled
gene_len = gene_len.reindex(adata_ss2.var_names).dropna()
adata_ss2 = adata_ss2[:, gene_len.index].copy()
scale = gene_len.iloc[:, 0].to_numpy()
med = np.median(scale)
adata_ss2.X = adata_ss2.X.multiply(med / scale).tocsr()
adata_ss2.X.data = np.rint(adata_ss2.X.data)
```

```python
# Step: combine, keep counts, select highly variable genes per dataset
# Input: adata_10x, adata_ss2, each with obs[BATCH_KEY]
# Output: adata with 2000 genes and layers["counts"]
adata = anndata.concat([adata_10x, adata_ss2])
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # keep full dimension safe
sc.pp.highly_variable_genes(
    adata, flavor="seurat_v3", n_top_genes=2000, layer="counts", batch_key=BATCH_KEY, subset=True
)
```

```python
# Step: train scVI on all cells
# Input: adata with layers["counts"], obs[BATCH_KEY]
# Output: trained scVI model
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
scvi_model = scvi.model.SCVI(adata, n_layers=2, n_latent=30)
scvi_model.train()
```

```python
# Step: label column for scANVI - reference keeps its labels, all other cells are "Unknown"
# Input: obs[LABEL_KEY] in the reference cells
# Output: obs["celltype_scanvi"]
SCANVI_CELLTYPE_KEY = "celltype_scanvi"
adata.obs[SCANVI_CELLTYPE_KEY] = "Unknown"
ref_mask = adata.obs[BATCH_KEY] == REF_VALUE
adata.obs.loc[ref_mask, SCANVI_CELLTYPE_KEY] = adata.obs.loc[ref_mask, LABEL_KEY].astype(str)
```

```python
# Step: scANVI from the scVI model, then latent space and predicted labels for every cell
# Input: trained scVI model, obs["celltype_scanvi"]
# Output: obsm["X_scANVI"], obs["C_scANVI"]
scanvi_model = scvi.model.SCANVI.from_scvi_model(
    scvi_model,
    adata=adata,
    unlabeled_category="Unknown",
    labels_key=SCANVI_CELLTYPE_KEY,
)
scanvi_model.train(max_epochs=20, n_samples_per_label=100)
adata.obsm["X_scANVI"] = scanvi_model.get_latent_representation(adata)
adata.obs["C_scANVI"] = scanvi_model.predict(adata)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `scvi_model.get_latent_representation()` | 不用标签的整合潜空间，细胞数 × 30 | `adata.obsm["X_scVI"]` |
| `scanvi_model.get_latent_representation(adata)` | 用了参考标签的潜空间，细胞数 × 30 | `adata.obsm["X_scANVI"]` |
| `scanvi_model.predict(adata)` | 每个细胞预测的类型（有标签和没标签的细胞都有） | `adata.obs["C_scANVI"]` |
| `adata.obs.groupby([LABEL_KEY, "C_scANVI"], observed=False).size().unstack(fill_value=0)` | 真实标签 × 预测标签的计数表；页面再按行除以行和得到混淆矩阵 | DataFrame |

## 要点

- 这一页是 de novo 整合：有完整标签的参考数据和没有标签的 query 一起训练。scvi-tools 也能做在线或逐次的整合（即参考映射），页面让读者去看 scArches 教程（`tutorials/scrna/tabula_muris.md`）。
- Smart-seq2 这类不用 UMI 的数据，转录本的 read 数和转录本长度成正比，所以先按基因长度校正；10x 用 UMI，不需要（`tabula_muris.md`）。
- 除了基因长度校正不需要别的标准化：scVI 和 scANVI 自己处理测序深度，直接对 count 建模，标准化和 scale 反而损害表现（`tabula_muris.md`）。
- 细胞少时建议筛选基因；经验规则是细胞数和基因数相当时表现开始下降（`tabula_muris.md`）。
- 只用 scVI 也能迁移标签：在有标签细胞的潜空间上训练一个分类器（如随机森林）再预测 query。scANVI 用标签去影响潜空间，目的是得到更好的潜空间和预测（`tabula_muris.md`）。
- 没有标签的细胞在标签列里统一写 `"Unknown"`，这个值作为 `unlabeled_category` 传给 scANVI（`tabula_muris.md`）。
- 页面的结果：scANVI 能分开所有细胞类型，对主要类型分类好；10x 数据原来的标注分辨率较低，所以迁移来的标签不总和原标签相同，但生物学上是原标签的子集（`tabula_muris.md`）。

## 文档没说的

- 这一页的 scVI 是 `n_layers=2, n_latent=30`，没有写 `gene_likelihood`，所以用默认的 `"zinb"`（实测，打印模型可见）；整合教程（`harmonization.md`）多写了 `gene_likelihood="nb"`。页面没有说明差别。
- 页面没有解释 `max_epochs=20`、`n_samples_per_label=100`、`n_top_genes=2000`。
- 基因长度校正那几行要求 `.X` 是稀疏矩阵；`.X` 是 numpy 数组时报 `AttributeError: 'numpy.ndarray' object has no attribute 'multiply'`（实测）。
- `predict(adata)` 对有标签的细胞也重新预测，不是原样返回给定的标签；预测值里不会出现 `"Unknown"`（实测）。要保留参考原标签时自己用 `ref_mask` 合并两列。
- 页面为了让图上的颜色对应，把 `C_scANVI` 转成和 `cell_ontology_class` 类别顺序一致的 Categorical；这一步只影响作图。
- 提醒：页面的混淆矩阵是对全部细胞算的，其中参考细胞的标签参与了训练；评估迁移效果时只看 query 细胞（要有独立的真实标签）。
