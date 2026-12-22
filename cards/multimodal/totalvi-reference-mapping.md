---
id: totalvi-reference-mapping
title: totalVI 参考映射：把新样本映射到 CITE-seq 参考
category: multimodal
class: scvi.model.TOTALVI
zh: 已有 CITE-seq 参考，要把新的 CITE-seq（蛋白可以更少）或只有 RNA 的 query 映射进去，转移细胞类型标签，或补出 query 没测的蛋白
en: A CITE-seq reference exists and new CITE-seq (possibly with fewer proteins) or RNA-only query data must be mapped onto it to transfer cell type labels or impute unmeasured proteins
input: 参考和 query 都是 AnnData，原始 count，蛋白 count 是 obsm 里的 DataFrame；query 的基因、蛋白列和批次列名要和参考一致，没测的蛋白整列填 0
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid() 造的参考（2 个批次）和 query（只留前 40 个蛋白，其余填 0），scvi-tools 1.5.3，各训练 2 轮，骨架五块原样跑通；scArches 页的写法（从保存目录读参考、query 完全没有蛋白）另外跑通；预训练模型下载和 Scrublet 没有运行"
sources:
  - references/tutorials/multimodal/totalVI_reference_mapping.md
  - references/tutorials/multimodal/scarches_scvi_tools.md
  - references/api/scvi.model.TOTALVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scvi
from scvi.model import TOTALVI
from sklearn.ensemble import RandomForestClassifier

BATCH_KEY = "batch"                    # same column name in reference and query
PROTEIN_KEY = "protein_expression"     # obsm key, DataFrame of protein counts
LABEL_KEY = "cell_type"                # reference labels to transfer
REF_BATCHES = ["PBMC10k", "PBMC5k"]    # reference batches with measured protein
REF_DIR = "totalvi_ref"
TOTALVI_LATENT_KEY = "X_totalVI"
```

```python
# Step: train the reference with the scArches settings
# Input: ref with raw counts in .X; genes selected on the reference only
# Output: trained reference model, ref.obsm[TOTALVI_LATENT_KEY]
scvi.model.TOTALVI.setup_anndata(
    ref, batch_key=BATCH_KEY, protein_expression_obsm_key=PROTEIN_KEY
)
totalvi_ref = scvi.model.TOTALVI(ref, use_layer_norm="both", use_batch_norm="none")
totalvi_ref.train()
ref.obsm[TOTALVI_LATENT_KEY] = totalvi_ref.get_latent_representation()
```

```python
# Step: fit a classifier on the reference latent space, keep it in the model, save
# Input: ref.obsm[TOTALVI_LATENT_KEY], ref.obs[LABEL_KEY]
# Output: totalvi_ref.latent_space_classifer_, model saved in REF_DIR
y_train = ref.obs[LABEL_KEY].astype("category").cat.codes.to_numpy()
X_train = ref.obsm[TOTALVI_LATENT_KEY]
clf = RandomForestClassifier(
    random_state=1, class_weight="balanced_subsample", verbose=1, n_jobs=-1
)
clf.fit(X_train, y_train)
totalvi_ref.latent_space_classifer_ = clf
totalvi_ref.save(REF_DIR, overwrite=True)
```

```python
# Step: update the model with the query and predict labels
# Input: query prepared as listed under 要点
# Output: query.obsm[TOTALVI_LATENT_KEY], query.obs["predicted_label"]
query_model = TOTALVI.load_query_data(query, totalvi_ref)
query_model.train(
    max_epochs=150,
    plan_kwargs={"weight_decay": 0.0, "scale_adversarial_loss": 0.0},
)
query.obsm[TOTALVI_LATENT_KEY] = query_model.get_latent_representation(query)
predictions = query_model.latent_space_classifer_.predict(query.obsm[TOTALVI_LATENT_KEY])
categories = ref.obs[LABEL_KEY].astype("category").cat.categories
query.obs["predicted_label"] = [categories[i] for i in predictions]
```

```python
# Step: impute the reference proteins for the query cells
# Input: updated model
# Output: imputed_proteins, DataFrame of cells x proteins
_, imputed_proteins = query_model.get_normalized_expression(
    query,
    n_samples=10,
    return_mean=True,
    transform_batch=REF_BATCHES,
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `totalvi_ref.get_latent_representation()` | 参考细胞的 z；query 更新后不变 | `ref.obsm["X_totalVI"]` |
| `TOTALVI.load_query_data(query, totalvi_ref)` | 接上 query 批次的新模型，训练前 | 变量 `query_model` |
| `query_model.get_latent_representation(query)` | query 细胞在参考潜空间里的 z | `query.obsm["X_totalVI"]`（教程用 `"X_totalvi_scarches"`） |
| `query_model.latent_space_classifer_.predict(...)` | 类别编号，再按参考的类别顺序换回名字 | `query.obs["predicted_label"]` |
| `query_model.get_normalized_expression(query, n_samples=10, return_mean=True, transform_batch=[...])` | 第二个返回值是按参考批次预测的蛋白表达 | `query.obs` 或单独的 DataFrame |

## 要点

- 参考模型要用 scArches 专用参数 `use_layer_norm="both", use_batch_norm="none"`；reference-mapping 页直接下载预训练模型（说训练要 1 小时），训练参考的代码在 scArches 页（`tutorials/multimodal/totalVI_reference_mapping.md`、`tutorials/multimodal/scarches_scvi_tools.md`）。
- 教程的参考数据把 24 个批次里 5 个批次的蛋白当作缺失（`mask_protein_batches=5`），页面说这有助于以后整合蛋白更少或完全没有蛋白的 query（`totalVI_reference_mapping.md` 的 Important）。
- 参考的潜空间在 query 更新后不变，所以可以在上面训练任何简单分类器；把它存成模型的一个以 `_` 结尾的属性，就会随模型一起保存和读取（`totalVI_reference_mapping.md`）。
- query 的准备：先按批次用 Scrublet 去双细胞；count 存到层里；取参考的基因；批次列改成和参考同名；蛋白矩阵补齐参考的全部列（没测的填 0）并按参考的列顺序排（`totalVI_reference_mapping.md`）。
- 高变基因只在参考上选，query 取同样的基因（`scarches_scvi_tools.md`）。
- query 只有 RNA 时，蛋白矩阵全填 0，totalVI 把这个批次识别为蛋白缺失；scArches 页的写法是 `TOTALVI.prepare_query_anndata(query, REF_DIR)`、`TOTALVI.load_query_data(query, REF_DIR)`、`train(200, plan_kwargs={"weight_decay": 0.0})`，再用 `transform_batch=参考批次` 补蛋白（`scarches_scvi_tools.md`）。
- 局限：参考里没有的细胞类型只会被预测成参考里已有的类型；教程里带干扰素信号的单核细胞被预测成 CD14 单核细胞（`totalVI_reference_mapping.md`）。

## 文档没说的

- 两页的 query 训练参数不一样（`max_epochs=150` 加 `scale_adversarial_loss=0.0`，对 `200` 轮只设 `weight_decay=0.0`），两页都没有解释这些值。骨架第 4 块用的是 reference-mapping 页的写法。
- reference-mapping 页没有保存模型的代码；骨架把 `save` 放在挂上分类器之后。这样保存的模型，用 `TOTALVI.load` 或 `load_query_data(query, REF_DIR)` 读回来都带着 `latent_space_classifer_`（实测）。
- query 训练前后，参考细胞的潜变量完全相同，最大差为 0（实测，骨架第 4 块的参数）。
- 用默认参数（没有 `use_layer_norm="both", use_batch_norm="none"`）训练的参考，`load_query_data` 不报错也不提示（实测）。提醒：参数不对不会被拦下，参考要一开始就按 scArches 参数训练。
- `mask_protein_batches` 是教程数据集函数 `scvi.data.pbmc_seurat_v4_cite_seq` 的参数，页面没有给自己的数据怎么做的代码。提醒：按 `cite-plus-scrna-integration` 卡的规则，把选中批次的蛋白整批填 0 就是标为缺失。
- 教程用 `umap` 包（不是 scanpy）拟合参考的 UMAP 并存成 `model.umap_op_`，之后用 `query_model.umap_op_.transform(...)` 把 query 投到同一张图上；这一步没有运行。
