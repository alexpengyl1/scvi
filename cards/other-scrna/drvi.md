---
id: drvi
title: DRVI：解耦的潜空间，每个维度对应一组基因
category: other-scrna
class: scvi.external.DRVI
zh: 想要整合后的潜空间里每个维度各自对应一个可解释的变化方向（细胞身份、通路、应激等），并把维度和基因联系起来时用
en: You want an integrated latent space whose individual dimensions each capture an interpretable axis of variation and can be linked back to genes
input: 原始 count 在 layers["counts"]，obs 里有批次列；教程数据已选好 2000 个按批次的高变基因
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（600 细胞，100 基因），scvi-tools 1.5.3，max_epochs 和 n_epochs_kl_warmup 都改成 3；骨架全部跑通（画图用 Agg 后端），也试了 save 之后 DRVI.load。教程里 drvi.utils.pl 的画图函数没有运行：这个环境没有装 drvi-py"
sources:
  - references/tutorials/scrna/DRVI_pipeline.md
  - references/user-guide/models/drvi.md
  - references/api/scvi.external.DRVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import anndata as ad
import scanpy as sc
from scvi.external import DRVI

BATCH_KEY = "batch"
N_LATENT = 128
N_EPOCHS = 400
MODEL_DIR = "drvi_model"
```

```python
# Step: register the data, build, train and save DRVI
# Input: adata with layers["counts"] and obs[BATCH_KEY]
# Output: trained model, saved in MODEL_DIR
DRVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
model = DRVI(adata, n_latent=N_LATENT, n_hidden=128, n_layers=2)
model.train(max_epochs=N_EPOCHS, plan_kwargs={"n_epochs_kl_warmup": N_EPOCHS})
model.save(MODEL_DIR, overwrite=True)
```

```python
# Step: put the latent space in its own AnnData; add per-dimension stats and per-gene scores
# Input: trained model
# Output: embed (cells x latent dimensions) with embed.var and embed.varm filled
embed = ad.AnnData(model.get_latent_representation(), obs=adata.obs.copy())
model.set_latent_dimension_stats(embed, vanished_threshold=0.5)
model.calculate_interpretability_scores(embed, "OOD")
model.calculate_interpretability_scores(embed, "IND")
```

```python
# Step: UMAP on the latent space
# Input: embed
# Output: embed.obsm["X_umap"]
sc.pp.neighbors(embed, n_neighbors=10, use_rep="X", n_pcs=embed.X.shape[1])
sc.tl.umap(embed, spread=1.0, min_dist=0.5, random_state=123)
sc.pl.umap(embed, color=[BATCH_KEY], ncols=1, frameon=False)
```

```python
# Step: gene-by-dimension score tables and the top genes of one dimension
# Input: embed, adata
# Output: gene_scores_df (OOD_combined), gene_scores_df_ind, top_genes
gene_scores_df = model.get_interpretability_scores(embed, adata)
gene_scores_df_ind = model.get_interpretability_scores(embed, adata, key="IND_linear_weighted_mean")
dim_title = gene_scores_df.columns[0]
top_genes = gene_scores_df[dim_title].sort_values(ascending=False).index.to_list()[:4]
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 整合后的解耦潜空间，细胞 × `n_latent` | `embed.X`（单独的 AnnData）或 `adata.obsm` |
| `model.set_latent_dimension_stats(embed, vanished_threshold=0.5)` | 每个维度的统计：`reconstruction_effect`、`order`、`title`（DR 1、DR 2…）、`vanished`、最大最小值 | `embed.var` |
| `model.calculate_interpretability_scores(embed, "OOD")` / `"IND"` | 每个维度对每个基因的分数，正负方向分开 | `embed.varm["OOD_combined_positive"]` 等 |
| `model.get_interpretability_scores(embed, adata)` | DataFrame，基因 × 维度方向（列名如 `DR 1+`、`DR 1-`），只含没有 vanish 的维度 | 返回的 DataFrame |
| `model.save(MODEL_DIR)`；`DRVI.load(MODEL_DIR, adata)` | 保存和读回模型 | `MODEL_DIR` |

## 要点

- DRVI 是无监督的生成模型，解耦是在 decoder 里实现的：潜变量分成若干组，各组单独解码再汇总，所以每个因子倾向于对应一个独立的、有生物学意义的变化方向（`tutorials/scrna/DRVI_pipeline.md`、`user-guide/models/drvi.md`）。
- 默认每个潜变量维度单独成组（`n_split_latent = n_latent`），用 `split_map` 分组、`logsumexp` 汇总，这是完全解耦的设置；`n_latent` 应能被 `n_split_latent` 整除（`DRVI_pipeline.md`、`drvi.md`）。
- 通用超参数和 scVI 完全兼容（encoder 宽度和深度、似然、协变量、训练参数）。输入是 count，默认似然是负二项（log 空间参数化的 `pnb`）；也可以选 Normal（需要文库标准化并取 log 的数据）或 Poisson；`dispersion` 按基因离散度的变异情况选 `"gene"`（默认）或 `"gene-batch"`（`DRVI_pipeline.md`、`drvi.md`）。
- OOD 分数是让每个潜变量维度单独变化、经过 decoder 得到的；IND 分数是每个维度在观测细胞上的平均效应。默认的 `OOD_combined` 结合了最大效应和特异性，教程建议用它找一个 program 最特异的基因；IND 不按特异性筛选，受影响面广的基因分数也高（`DRVI_pipeline.md`）。
- 维度的编号（DR 1、DR 2…）和 `embed` 的列顺序不同，要看 `embed.var["title"]`；维度的名字随每次运行和初始化而变（`DRVI_pipeline.md` 的 Note）。
- scvi-tools 里只有核心模型和核心的可解释性方法；潜空间的可视化函数（`drvi.utils.pl.*`）在另一个包里，要 `pip install drvi-py`（`drvi.md`、`DRVI_pipeline.md`）。
- `DRVI` 是 `SCVI` 的子类，只换了 decoder，所以继承了协变量、minified 模式、scArches 迁移学习等全部接口（`drvi.md`）。

## 文档没说的

- 教程没有解释 `n_latent=128, n_hidden=128, n_layers=2`、`max_epochs=400`、`plan_kwargs={"n_epochs_kl_warmup": n_epochs}`（KL warmup 铺满整个训练）和 `vanished_threshold=0.5` 的取值，也没有解释 UMAP 的 `n_neighbors=10, spread=1.0, min_dist=0.5`。
- 这个环境没有 drvi-py，教程里的 `plot_latent_dimension_stats`、`plot_latent_dims_in_umap`、`plot_latent_dims_in_heatmap`、`plot_interpretability_scores` 都没有运行；骨架只用 scvi-tools 自带的方法，全部能跑（实测）。
- 合成数据训练 3 轮后，128 个维度里有 60 个被标成 vanished，`get_interpretability_scores` 返回 100 个基因 × 70 列（实测）；真实数据上会不同。
- 默认的 `train()` 不记录验证集指标，`model.history` 只有训练项（实测）。
- 教程说人类可读的基因名在 `adata.var` 的某一列时传 `gene_symbols=...`，但没有给例子；这个参数没有试。
- 提醒：`embed` 是新建的 AnnData，行顺序和 `adata` 相同；教程用 `adata.obsm["X_drvi_umap"] = embed[adata.obs.index].obsm["X_umap"]` 把 UMAP 抄回原对象。
