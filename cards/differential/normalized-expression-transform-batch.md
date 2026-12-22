---
id: normalized-expression-transform-batch
title: 标准化表达与 transform_batch（去批次的基因表达矩阵）
category: differential
class: scvi.model.SCVI
zh: 要从训练好的模型取基因层面的标准化表达，或者要一个去掉批次效应的表达矩阵来画图、跨批次比较
en: You need model-based normalized expression in gene space, or a batch-corrected expression matrix for plotting and cross-batch comparison
input: 训练好的 scVI 模型；要用 transform_batch 时，setup_anndata 必须登记过 batch_key
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid（600 细胞，100 基因），scvi-tools 1.5.3，训练 3 轮；骨架里三个 get_normalized_expression 调用都跑通，另外试了 gene_list、n_samples、library_size=latent、列表和整数形式的 transform_batch、没有 batch_key 的模型"
sources:
  - references/tutorials/quick_start/api_overview.md
  - references/user-guide/background/counterfactual_prediction.md
  - references/user-guide/use-cases/downstream_analysis_tasks.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: parameters
# Input: trained scVI model (see card integration/scvi), registered with batch_key
# Output: names used below
REFERENCE_BATCH = "batch_0"                 # one category of the registered batch column
SCVI_NORMALIZED_KEY = "scvi_normalized"
SCVI_CORRECTED_KEY = "scvi_normalized_corrected"
```

```python
# Step: normalized expression, each cell decoded with its own batch (not batch-corrected)
# Input: trained model
# Output: layers[SCVI_NORMALIZED_KEY], cells x genes, each cell sums to library_size
adata.layers[SCVI_NORMALIZED_KEY] = model.get_normalized_expression(library_size=10e4)
```

```python
# Step: batch-corrected expression, every cell decoded as if it came from REFERENCE_BATCH
# Input: trained model
# Output: layers[SCVI_CORRECTED_KEY]
adata.layers[SCVI_CORRECTED_KEY] = model.get_normalized_expression(
    library_size=10e4, transform_batch=REFERENCE_BATCH
)
```

```python
# Step: the same call on a subset of cells
# Input: trained model, a slice of the adata it was trained on
# Output: DataFrame, cells x genes, gene names as columns
adata_subset = adata[adata.obs.cell_type == "Fibroblast"]
denoised = model.get_normalized_expression(adata_subset, library_size=1e4)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_normalized_expression()` | 每个细胞各基因的表达比例，每行和为 1（`library_size=1`） | 返回的 DataFrame |
| `model.get_normalized_expression(library_size=10e4)` | 同上，缩放到同一个文库大小 | `adata.layers["scvi_normalized"]` |
| `model.get_normalized_expression(transform_batch=...)` | 按指定批次解码的表达，批次效应已去掉 | `adata.layers[...]` |
| `model.get_normalized_expression(gene_list=[...])` | 只返回这几个基因，省内存 | 返回的 DataFrame |
| `model.get_normalized_expression(n_samples=5, return_mean=False)` | 后验样本，`(n_samples, 细胞, 基因)` 的 ndarray | 返回的数组 |

## 要点

- 不写 `transform_batch` 时每个细胞按自己的批次解码，得到的是分批次的表达，没有去批次；要全基因的去批次矩阵必须写 `transform_batch=<reference_batch>`（`tutorials/quick_start/api_overview.md`）。
- `transform_batch` 是一次 counterfactual prediction：预测这个细胞如果属于那个批次，标准化表达会是多少；用于在基因空间里比较不同批次的细胞（`user-guide/background/counterfactual_prediction.md`）。
- 这里的 “counterfactual” 用得比较宽松，不是因果推断文献里的严格定义，只是用统计模型查询它学到了什么（`counterfactual_prediction.md` 的 Warning）。
- 只有训练数据里目标批次（条件）下存在相似的细胞时，这种预测才可信；和该批次的任何训练细胞都差得远时没有保证（`counterfactual_prediction.md`）。
- `library_size` 默认 1；给一个数就缩放到这个文库大小；`"latent"` 用模型推断的文库大小（`api/scvi.model.SCVI.md`）。
- `n_samples=1` 或 `return_mean=True` 时返回 DataFrame（列是基因名），否则返回 ndarray（`api/scvi.model.SCVI.md`）。
- `get...()` 函数默认用建模型时的 adata；也可以传它的子集，或另一个组织方式相同的 adata（`api_overview.md`）。大多数模型都有这个函数（`user-guide/use-cases/downstream_analysis_tasks.md`）。

## 文档没说的

- 默认 `n_samples=1`，每次调用从后验抽一次 z 再解码，所以两次相同的调用结果不同（实测）。调用前设 `scvi.settings.seed` 可以复现；`n_samples=25` 这类写法取多次的平均，返回的仍是 DataFrame（实测）。
- `transform_batch` 只对 `batch_key` 起作用。模型只用 `categorical_covariate_keys` 登记协变量时（`api_overview.md` 自己的 `setup_anndata` 就是这样），传批次名报 `ValueError: "batch_0" not a valid batch category.`（实测）。
- 文档字符串说 `transform_batch` 可以是 int。批次名是字符串时传 `0` 报 `ValueError: "0" not a valid batch category.`，要传类别名本身（实测）。
- `transform_batch` 传列表时，对每个批次各解码一次再取平均（读 1.5.3 源码 `scvi/model/base/_rnamixin.py`；文档字符串没有写；实测能运行，形状不变）。
- 教程存整张表时用 `library_size=10e4`（即 100,000），取子集时用 `1e4`，页面没有解释为什么不同。
- `library_size="latent"` 时每个细胞的行和约等于它的观测总 count（实测）。
- 提醒：返回的是细胞 × 基因的稠密浮点矩阵，数据大时用 `gene_list` 或 `indices` 只取需要的部分。
- 提醒：`transform_batch` 改的只是解码时的批次；选哪个批次作参考会改变数值，页面没有给选择参考批次的规则。
