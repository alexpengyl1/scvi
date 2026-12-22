---
id: cytovi-multi-panel
title: CytoVI 进阶：多面板整合、marker 补全、标签迁移、差异表达和差异丰度
category: atac-methylation-cytometry
class: scvi.external.CYTOVI
zh: 同一批样本用了两个只有部分 marker 相同的抗体面板，要整合起来、补出各面板没测的 marker、把一个面板的注释迁移到另一个，并找出和疾病分组相关的细胞状态
en: The same samples were stained with two antibody panels that share only some markers, and you want to integrate them, impute the markers each panel lacks, transfer annotations between panels, and find cell states linked to disease groups
input: 每个面板一个已预处理的 AnnData（有 scaled 层），面板之间有一部分共同的 marker；obs 里有实验批次列、样本（病人）列和分组列，每个样本只属于一个分组
version: 1.5.2
tested: "yes | 自己造的两个面板（各 1500 细胞，8 个共有 marker，各 4 个独有 marker，9 个病人、3 个分组），scvi-tools 1.5.3，训练 2 轮，骨架六块原样跑通；教程的数据下载和后面的 KMeans、Mann-Whitney 检验没有按教程数据运行"
sources:
  - references/tutorials/cytometry/CytoVI_advanced_tutorial.md
  - references/user-guide/models/cytovi.md
  - references/api/scvi.external.CYTOVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import pandas as pd
import scanpy as sc
from scvi.external import cytovi

BATCH_KEY = "batch"          # experimental batch, already in obs of both panels
SAMPLE_KEY = "PatientID"     # one value per patient or sample
GROUP_KEY = "Entity"         # condition compared in differential abundance, one value per sample
PANEL_KEY = "panel"
LABEL_KEY = "cell_type"      # annotation available in the reference panel
REF_PANEL = "panel1"
```

```python
# Step: merge the two preprocessed panels
# Input: adata_p1, adata_p2 with layers["scaled"]
# Output: adata with the union of markers, obs["panel_batch"], layers["_nan_mask"]
adata = cytovi.merge_batches([adata_p1, adata_p2], batch_key="panel_batch")
```

```python
# Step: register with batch and sample, build and train CytoVI
# Input: merged adata
# Output: trained model
cytovi.CYTOVI.setup_anndata(adata, layer="scaled", batch_key=BATCH_KEY, sample_key=SAMPLE_KEY)
model = cytovi.CYTOVI(adata)
model.train(n_epochs_kl_warmup=50)
```

```python
# Step: latent space and UMAP; impute every marker 10 times, keep mean and CV
# Input: trained model
# Output: obsm["X_CytoVI"], layers["imputed"], layers["imputed_cv"]
adata.obsm["X_CytoVI"] = model.get_latent_representation()
sc.pp.neighbors(adata, use_rep="X_CytoVI", transformer="pynndescent")
sc.tl.umap(adata, min_dist=0.4)
imp_expr = model.get_normalized_expression(n_samples=10, return_mean=False)
adata.layers["imputed"] = imp_expr.mean(axis=0).copy()
adata.layers["imputed_cv"] = 100 * imp_expr.std(axis=0).copy() / imp_expr.mean(axis=0).copy()
```

```python
# Step: transfer labels from the annotated panel to all cells
# Input: trained model, labels in the cells of REF_PANEL
# Output: obs["cell_type_predicted"]
adata_ref = adata[adata.obs[PANEL_KEY] == REF_PANEL].copy()
adata.obs["cell_type_predicted"] = model.impute_categories_from_reference(
    adata_reference=adata_ref, cat_key=LABEL_KEY
)
```

```python
# Step: differential expression per label; label-free differential abundance per group
# Input: trained model, obs["cell_type_predicted"], obs[GROUP_KEY]
# Output: de_res (markers per label), da_res (cells x groups), DA scores copied to obs
de_res = model.differential_expression(groupby="cell_type_predicted", delta=0.1)
da_res = model.differential_abundance(groupby=GROUP_KEY)
adata.obs = pd.concat(
    [adata.obs, pd.DataFrame(da_res.values, columns=da_res.columns, index=adata.obs.index)], axis=1
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `cytovi.merge_batches([adata_p1, adata_p2], batch_key="panel_batch")` | marker 取并集的 AnnData，带缺失 marker 的掩码 | `adata.layers["_nan_mask"]`、`adata.obs["panel_batch"]` |
| `model.get_normalized_expression(n_samples=10, return_mean=False)` | 数组，形状是 10 × 细胞数 × marker 数；每个面板没测的 marker 也有值 | 平均值存 `adata.layers["imputed"]`，CV 存 `adata.layers["imputed_cv"]` |
| `model.impute_categories_from_reference(adata_reference=..., cat_key=...)` | 所有细胞的预测标签（数组） | `adata.obs["cell_type_predicted"]` |
| `model.differential_expression(groupby=..., delta=0.1)` | 每个标签对其余细胞的差异 marker 表，含 `proba_de`、`lfc_mean`、`is_de_fdr_0.05`、`comparison` | 返回的 DataFrame |
| `model.differential_abundance(groupby=...)` | 细胞数 × 分组数的 DA 分数，列名是 `DA_<分组>` | 拼到 `adata.obs` |

## 要点

- 用 `merge_batches` 合并两个面板时自动登记 `nan_layer`；训练时只有共有的 backbone marker 进入编码器，解码器重建全部 marker，所以没测的 marker 可以补出来（`tutorials/cytometry/CytoVI_advanced_tutorial.md`、`user-guide/models/cytovi.md`）。
- `sample_key` 指明细胞来自哪个病人，供下游的差异表达和疾病相关细胞状态的分析使用；有 `sample_key` 时，差异表达默认从每个病人取同样多的细胞（`CytoVI_advanced_tutorial.md`、`user-guide/models/cytovi.md`）。
- 补全时从后验采样 10 次，取平均作为估计值，用 10 次之间的变异系数衡量不确定性；可以按 marker 或按细胞汇总来判断补全结果能不能用（`CytoVI_advanced_tutorial.md`）。
- 页面观察到潜空间里批次构成不平衡的区域，补全不确定性更高，并强调只在整合生物学上可比的研究时才补 marker（`CytoVI_advanced_tutorial.md`）。
- 标签迁移用整合后的潜空间把有注释面板的标签传给另一个面板；两个面板来自同一批病人，所以两边的细胞类型比例应当相近，可以用来快速检查（`CytoVI_advanced_tutorial.md`）。
- `differential_abundance` 不需要聚类：对每个细胞和每个分组给出一个 DA 分数，表示这个细胞和该分组的关联比和其他所有分组强多少。教程把 DA 分数和潜变量拼在一起做 KMeans，再按病人算各簇的频率，用 Mann-Whitney U 检验和对照组比较（`CytoVI_advanced_tutorial.md`）。
- 局限：各数据集之间至少要有一部分共同的 marker（`user-guide/models/cytovi.md`）。

## 文档没说的

- 页面没有解释 `n_epochs_kl_warmup=50`（默认 400）、`delta=0.1`、`min_dist=0.4` 和 KMeans 的 `n_clusters=13`。
- `merge_batches(..., batch_key="panel_batch")` 新建的是面板编号列；`setup_anndata` 用的 `batch_key="batch"` 是数据里原有的实验批次列（教程数据有 4 个实验批次）。页面没有说明为什么不把面板列交给模型。
- 没有登记 `sample_key` 时，`differential_abundance(groupby=...)` 报 `ValueError: Differential abundance requires exactly one condition per sample.`；同一个样本的细胞在 `groupby` 列里必须只有一个取值（实测）。
- `impute_categories_from_reference` 返回全部细胞的标签，包括参考面板自己的细胞（实测）。
- 用户指南里的 `scvi.external.CytoVI.merge_batches(adata_list)` 在 1.5.3 不存在：`scvi.external` 里没有 `CytoVI`，`CYTOVI` 类也没有 `merge_batches`；要用教程的写法 `from scvi.external import cytovi` 再 `cytovi.merge_batches(...)`（实测）。
- 用户指南还给了用 `CYTOVI.load_query_data` 做参考映射和用 `impute_rna_from_reference` 从 CITE-seq 参考补 RNA 的片段，这两项没有运行。
- 提醒：试跑用的是模拟面板，只说明代码能运行。教程自己也说 DA 簇的编号会随运行环境变化。
