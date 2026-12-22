---
id: autozi
title: AutoZI：判断哪些基因是零膨胀的
category: other-scrna
class: scvi.model.AUTOZI
zh: 想逐个基因（或逐个基因和细胞类型）判断它的零是否多于负二项分布能解释的程度时用
en: You want to decide gene by gene (or per gene and cell type) whether there are more zeros than a negative binomial explains
input: 原始 count 在 layers["counts"]，obs 里有批次列；做“基因 × 细胞类型”版本时还要有细胞类型列
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（600 细胞，300 基因里选 100 个），scvi-tools 1.5.3，max_epochs 改成 3；骨架全部跑通，另外试了 alpha_prior=None、beta_prior=None 的写法。教程用的 scvi.data.pbmc_dataset 没有下载"
sources:
  - references/tutorials/scrna/AutoZI_tutorial.md
  - references/user-guide/models/autozi.md
  - references/api/scvi.model.AUTOZI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import numpy as np
import scvi
from scipy.stats import beta

BATCH_KEY = "batch"
LABELS_KEY = "cell_type"
N_GENES = 1000
```

```python
# Step: select genes and register the data
# Input: adata with layers["counts"], obs[BATCH_KEY], obs[LABELS_KEY]
# Output: adata subset to N_GENES genes, registered for AutoZI
scvi.data.poisson_gene_selection(
    adata, n_top_genes=N_GENES, batch_key=BATCH_KEY, subset=True, layer="counts",
)
scvi.model.AUTOZI.setup_anndata(adata, labels_key=LABELS_KEY, batch_key=BATCH_KEY, layer="counts")
```

```python
# Step: build and train AutoZI
# Input: registered adata
# Output: trained model
model = scvi.model.AUTOZI(adata)
model.train(max_epochs=200, plan_kwargs={"lr": 1e-2})
```

```python
# Step: posterior Beta parameters of every gene, then the probability of zero-inflation
# Input: trained model
# Output: zi_probs = q(delta_g < 0.5), is_zi_pred (True = zero-inflated)
outputs = model.get_alphas_betas()
alpha_posterior = outputs["alpha_posterior"]
beta_posterior = outputs["beta_posterior"]
threshold = 0.5
zi_probs = beta.cdf(0.5, alpha_posterior, beta_posterior)
is_zi_pred = zi_probs > threshold
```

```python
# Step: keep the predictions of genes with an average count above 1
# Input: layers["counts"], is_zi_pred
# Output: fraction of zero-inflated genes among sufficiently expressed genes
mask_sufficient_expression = (np.array(adata.layers["counts"].mean(axis=0)) > 1.0).reshape(-1)
print(is_zi_pred[mask_sufficient_expression].mean())
```

```python
# Step: the same per gene and cell type
# Input: registered adata with labels
# Output: zi_probs_genelabel, genes x cell types
model_genelabel = scvi.model.AUTOZI(adata, dispersion="gene-label", zero_inflation="gene-label")
model_genelabel.train(max_epochs=200, plan_kwargs={"lr": 1e-2})
outputs_genelabel = model_genelabel.get_alphas_betas()
zi_probs_genelabel = beta.cdf(
    0.5, outputs_genelabel["alpha_posterior"], outputs_genelabel["beta_posterior"]
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_alphas_betas()` | 字典：`alpha_posterior`、`beta_posterior`（每个基因一个值，numpy 数组），以及 `alpha_prior`、`beta_prior` | 变量 |
| `beta.cdf(0.5, alpha_posterior, beta_posterior)` | 每个基因是零膨胀的后验概率 q(δ_g < 0.5) | `adata.var["zi_prob"]` |
| `zi_probs > threshold` | 每个基因是否判为零膨胀 | `adata.var["is_zi"]` |
| `model_genelabel.get_alphas_betas()` | 同上，但数组是基因 × 细胞类型 | 变量 |

## 要点

- AutoZI 由 scVI 改造而来，对零膨胀做逐基因处理：对每个基因学习 δ_g 的分布，δ_g 是这个基因“不是”零膨胀的概率（`tutorials/scrna/AutoZI_tutorial.md`）。
- 所有 δ_g 共用一个 Beta(α, β) 先验，ZINB 里的零膨胀概率有下界 τ_dropout。默认 `alpha_prior=0.5`、`beta_prior=0.5`、`minimal_dropout=0.01`；两个 0.5 是为了在保持对称的同时鼓励稀疏。把 `alpha_prior`、`beta_prior` 都设成 `None` 可以用 Empirical Bayes 的方式学出来（`AutoZI_tutorial.md`、`user-guide/models/autozi.md`）。
- 判定规则：q(δ_g < 0.5) 大于阈值（教程取 0.5）就判为零膨胀，这等价于 α^g < β^g；也可以用别的指标，例如 δ_g 的后验均值（`AutoZI_tutorial.md`）。
- 平均表达低的基因预测不太准，本来不是零膨胀的基因更容易被判成零膨胀；教程发现以平均表达 1 为界比较合理，所以只看平均表达大于 1 的基因（`AutoZI_tutorial.md`）。
- 零膨胀也可以细到细胞类型：`dispersion="gene-label", zero_inflation="gene-label"`，对每个基因和细胞类型各有一个 δ_gc，分析方法相同（`AutoZI_tutorial.md`）。

## 文档没说的

- 用户指南写的是 `model.get_alpha_betas()`，1.5.3 里没有这个方法；正确的名字是教程用的 `get_alphas_betas()`（实测，`api/scvi.model.AUTOZI.md` 也是这个名字）。
- 教程没有解释 `max_epochs=200`、`plan_kwargs={"lr": 1e-2}` 和 `n_top_genes=1000`。
- `get_alphas_betas()` 返回的字典有四个键；gene-label 模型的后验数组形状是（基因数，标签数）；设 `alpha_prior=None, beta_prior=None` 后 `alpha_prior`、`beta_prior` 各返回一个学到的值（实测）。
- 默认的 `train()` 不记录验证集指标，`model.history` 只有训练项（实测）。
- 提醒：教程算平均表达用的是 `adata.X`，那里的 `.X` 是原始 count；骨架改成了 `adata.layers["counts"]`，这样 `.X` 已经标准化时也不会算错。
- 提醒：gene-label 结果的列顺序，教程是按标签列的类别编码（`cat.codes`）去对应的；自己的数据先确认标签列是 category 以及类别顺序。
- 文档没有说怎样用 AutoZI 的结果来决定 scVI 的 `gene_likelihood` 用 `"nb"` 还是 `"zinb"`。
