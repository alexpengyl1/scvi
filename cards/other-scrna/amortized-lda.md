---
id: amortized-lda
title: Amortized LDA：主题模型（基因模块和每个细胞的主题比例）
category: other-scrna
class: scvi.model.AmortizedLDA
zh: 想不依赖参考数据找出基因模块（主题），并得到每个细胞在各主题上的比例时用
en: You want to discover gene modules (topics) without a reference and get each cell's proportions over those topics
input: 原始 count 在 layers["counts"]；先去掉到处都高表达的基因（教程去掉线粒体基因），再选高变基因；主题数要自己定
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（600 细胞，把 5 个基因改名为 MT- 开头，选 100 个高变基因），scvi-tools 1.5.3，max_epochs 改成 3；骨架全部跑通，只有最后一块的 sc.pp.neighbors 在 600 个细胞上要加 transformer=pynndescent 才能运行（见“文档没说的”）；原样的那一行在 4096 和 6000 个细胞的随机主题比例矩阵上运行通过"
sources:
  - references/tutorials/scrna/amortized_lda.md
  - references/user-guide/models/amortizedlda.md
  - references/api/scvi.model.AmortizedLDA.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import pandas as pd
import scanpy as sc
import scvi

N_HVG = 1000
N_TOPICS = 10
```

```python
# Step: drop ubiquitous genes (here mitochondrial), then select highly variable genes on counts
# Input: adata with layers["counts"]
# Output: adata subset to N_HVG genes
adata = adata[:, ~adata.var_names.str.startswith("MT-")]
sc.pp.highly_variable_genes(
    adata, flavor="seurat_v3", layer="counts", n_top_genes=N_HVG, subset=True
)
```

```python
# Step: register the data, build and train the model
# Input: adata with layers["counts"]
# Output: trained model
scvi.model.AmortizedLDA.setup_anndata(adata, layer="counts")
model = scvi.model.AmortizedLDA(adata, n_topics=N_TOPICS)
model.train()
```

```python
# Step: topic proportions of every cell
# Input: trained model
# Output: obsm["X_LDA"], obs["LDA_topic_0"] ...
topic_prop = model.get_latent_representation()
adata.obsm["X_LDA"] = topic_prop
for i in range(N_TOPICS):
    adata.obs[f"LDA_topic_{i}"] = topic_prop[[f"topic_{i}"]]
```

```python
# Step: genes ranked inside each topic
# Input: trained model
# Output: rank_by_topic, one pair of columns (gene, proportion) per topic
feature_by_topic = model.get_feature_by_topic()
rank_by_topic = pd.DataFrame()
for i in range(N_TOPICS):
    topic_name = f"topic_{i}"
    topic = feature_by_topic[topic_name].sort_values(ascending=False)
    rank_by_topic[topic_name] = topic.index
    rank_by_topic[f"{topic_name}_prop"] = topic.values
```

```python
# Step: neighbours and UMAP in topic space
# Input: obsm["X_LDA"]
# Output: obsm["X_umap"]
sc.pp.neighbors(adata, use_rep="X_LDA", n_neighbors=20, metric="hellinger")
sc.tl.umap(adata)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | DataFrame，细胞 × 主题（列名 `topic_0`…），每行和为 1 | `adata.obsm["X_LDA"]`、`adata.obs["LDA_topic_i"]` |
| `model.get_feature_by_topic()` | DataFrame，基因 × 主题，每个主题里各基因的比例，每列和为 1 | 返回的 DataFrame |
| `model.get_latent_representation(test_adata)` | 没参加训练的数据（格式相同）上的主题比例 | 返回的 DataFrame |
| `model.history["elbo_train"]` | 训练损失 | 不在 adata 里 |

## 要点

- 把每个细胞看作一篇文档、每个基因的 count 看作词；主题可以理解为基因模块。这个实现用一个共同的 encoder 做 amortized 推断，不是原始 LDA 论文模型的精确实现（`tutorials/scrna/amortized_lda.md`、`user-guide/models/amortizedlda.md`）。
- 做 LDA 前最好去掉到处都表达的基因，避免模型把它们单独建成一个主题；教程先去掉线粒体基因，再选 1000 个高变基因（`amortized_lda.md`）。
- 主题数必须在训练前自己设定；最优主题数怎么选没有定论。另一个局限是 amortization gap（`amortizedlda.md`）。
- `get_latent_representation()` 和 `get_feature_by_topic()` 返回的都是 Monte Carlo 估计：模型用 logistic-Normal 近似 Dirichlet，均值没有解析解；采样数用 `n_samples` 设（`amortized_lda.md`、`amortizedlda.md`）。
- 默认带 KL annealing 训练，开始阶段损失一般不会稳定下降；进度条上的 `elbo_train` 其实是这个训练损失，名字有误导（`amortized_lda.md` 的 Note）。
- 一个主题可能在 UMAP 上相距很远的几个群里都占主导，这说明这些群相似；教程认为这不奇怪，因为 UMAP 不保留超过一定范围的关系（`amortized_lda.md`）。
- 优点：不需要参考数据就能学到主题；能处理一百万以上细胞（`amortizedlda.md`）。

## 文档没说的

- `sc.pp.neighbors(..., metric="hellinger")` 这一行在 600 个细胞的数据上报 `InvalidParameterError`（scanpy 1.13.1 对小数据用 sklearn 的精确近邻，不认识 hellinger）；在 4096 和 6000 个细胞的矩阵上原样可以运行；加上 `transformer="pynndescent"` 后大小数据都能运行（实测）。页面没有解释为什么用 hellinger 距离。
- API 文档字符串说 `max_epochs` 默认是 `np.min([round((20000 / n_cells) * 400), 400])`，即最多 400。1.5.3 里这类 Pyro 模型用的上限是 1000：6855 个细胞算出来是 1000，和教程输出里的 `0/1000` 一致（实测 `get_max_epochs_heuristic(6855, epochs_cap=1000)`，并读了源码 `scvi/model/base/_pyromixin.py`）。
- 训练时没有验证步骤，`model.history` 只有 `elbo_train`（实测；教程输出里也有 “no `validation_step`. Skipping val loop” 的提示）。
- 默认 `n_samples=5000`，两次调用 `get_latent_representation()` 的结果略有不同（实测）。
- `adata.obsm["X_LDA"]` 里存的是 DataFrame 而不是数组（实测）。
- 教程用 `n_topics=10`，默认值是 20（`api/scvi.model.AmortizedLDA.md`）；页面没有给选择依据。`cell_topic_prior`、`topic_feature_prior` 默认都是 `1 / n_topics`。
- 提醒：`adata = adata[:, ...]` 得到的是视图，后面 `highly_variable_genes(subset=True)` 会把它变成实际对象并给出警告；想避免警告就加 `.copy()`。
