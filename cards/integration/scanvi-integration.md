---
id: scanvi-integration
title: scANVI：用已有标签改进整合，并给整合打分
category: integration
class: scvi.model.SCANVI
zh: 数据已经有细胞类型标签（全部或一部分），想在 scVI 之上得到更保留生物学差异的潜空间，并用 scib-metrics 比较几种整合结果
en: Cell type labels are available for all or part of the data, and a latent space that preserves biology better than scVI alone is wanted, together with scib-metrics scores for comparing embeddings
input: 和 scVI 相同（layers["counts"] 里是原始 count，obs 里有批次列），另外 obs 里有一列细胞类型；先在同一份数据上训练好 scVI
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3，scVI 训练 3 轮、scANVI 训练 2 轮，取潜空间、UMAP、predict 都跑通；Benchmarker 那一块没有运行，因为环境里没有 scib-metrics"
sources:
  - references/tutorials/scrna/harmonization.md
  - references/user-guide/models/scanvi.md
  - references/api/scvi.model.SCANVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi
from scib_metrics.benchmark import Benchmarker   # separate package: scib-metrics

BATCH_KEY = "batch"        # obs column naming the batch
LABEL_KEY = "cell_type"    # obs column with cell type labels
UNLABELED = "Unknown"      # value marking unlabelled cells; any unused name when all cells are labelled
```

```python
# Step: train scVI on the same data
# Input: adata with layers["counts"], obs[BATCH_KEY]
# Output: trained scVI model, obsm["X_scVI"]
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")
model.train()
SCVI_LATENT_KEY = "X_scVI"
adata.obsm[SCVI_LATENT_KEY] = model.get_latent_representation()
```

```python
# Step: initialise scANVI from the scVI model and train it
# Input: trained scVI model, obs[LABEL_KEY]
# Output: trained scANVI model
scanvi_model = scvi.model.SCANVI.from_scvi_model(
    model,
    adata=adata,
    labels_key=LABEL_KEY,
    unlabeled_category=UNLABELED,
)
scanvi_model.train(max_epochs=20, n_samples_per_label=100)
```

```python
# Step: store the scANVI latent space and plot it
# Input: trained scANVI model
# Output: obsm["X_scANVI"], obsm["X_umap"]
SCANVI_LATENT_KEY = "X_scANVI"
adata.obsm[SCANVI_LATENT_KEY] = scanvi_model.get_latent_representation(adata)
sc.pp.neighbors(adata, use_rep=SCANVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.3)
sc.pl.umap(adata, color=[LABEL_KEY], frameon=False, ncols=1)
```

```python
# Step: score the embeddings
# Input: adata with the embeddings to compare, obs[BATCH_KEY], obs[LABEL_KEY]
# Output: table of bio-conservation and batch-correction scores
bm = Benchmarker(
    adata,
    batch_key=BATCH_KEY,
    label_key=LABEL_KEY,
    embedding_obsm_keys=["X_pca", SCVI_LATENT_KEY, SCANVI_LATENT_KEY],
    n_jobs=-1,
)
bm.benchmark()
bm.plot_results_table(min_max_scale=False)
df = bm.get_results(min_max_scale=False)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `scanvi_model.get_latent_representation(adata)` | 细胞数 × `n_latent` 的潜空间（沿用 scVI 模型的 30 维） | `adata.obsm["X_scANVI"]` |
| `scanvi_model.predict()` | 每个细胞预测的类型，即 q(c \| z) 里概率最大的一类 | `adata.obs["scanvi_prediction"]` |
| `scanvi_model.predict(soft=True)` | 每个细胞属于每一类的概率，DataFrame，列名是类型名 | 返回的 DataFrame |
| `bm.get_results(min_max_scale=False)` | 每个 embedding 一行：Isolated labels、KMeans NMI / ARI、Silhouette label、cLISI、BRAS、iLISI、KBET、Graph connectivity、PCR comparison，以及 Batch correction、Bio conservation、Total 三个汇总分 | 返回的 DataFrame |
| `bm.plot_results_table(min_max_scale=False)` | 同一张表的图 | 图 |

## 要点

- scANVI 要用在完全相同的数据上预训练过的 scVI 模型来初始化（`tutorials/scrna/harmonization.md` 的 Important）。
- scVI 做整合时把数据当作没有标签；数据有标签时，scANVI 利用细胞类型信息，得到更保留生物学差异的整合结果（`harmonization.md`）。
- scANVI 也能处理只有部分标签的数据，所以要告诉它哪个取值代表没有标签；全部细胞都有标签时，`unlabeled_category` 随便给一个不是现有细胞类型的名字（`harmonization.md`）。
- 页面的结果：加上标签再用 scANVI 训练，提高了反映生物学保留的指标（cLISI、Silhouette labels），批次校正的指标（iLISI、Silhouette batch）没有损失太多（`harmonization.md`）。
- 模型假设细胞类型的先验是均匀分布，页面说这有助于正确处理稀有细胞类型；分类器用 q(z | x) 的均值做分类（`user-guide/models/scanvi.md`）。
- 用户指南列出的局限：实际上需要 GPU 才快；潜空间不像线性方法那样可解释；细胞类型非常多时可能不适用（`user-guide/models/scanvi.md`）。
- `n_samples_per_label` 是每轮对每个标签类别抽取的样本数，默认不抽样（`api/scvi.model.SCANVI.md`）。

## 文档没说的

- 页面没有解释 `max_epochs=20` 和 `n_samples_per_label=100`。
- 页面没有自己算 PCA，`embedding_obsm_keys` 里却有 `"X_pca"`；页面输出显示 `Benchmarker` 内部调用了 `sc.tl.pca`。按骨架跑完 scANVI 那几块之后 `adata.obsm` 里没有 `X_pca`（实测），Benchmarker 这一步没能在本机验证。
- `from_scvi_model` 传入没训练过的 scVI 模型时不报错，只给一条 UserWarning：`Passed in scvi model hasn't been trained yet.`（实测）。
- 直接 `scanvi_model.train(...)` 时 `history` 里只有训练集的键，包括 `train_accuracy`、`train_f1_score`、`train_classification_loss`、`train_calibration_error`（实测）；加上 `check_val_every_n_epoch=1` 才有 `validation_` 开头的键（实测，参数见 `api/scvi.model.SCANVI.md`）。
- `scvi-new` 环境没有 scib-metrics，要先安装才能跑最后一块。
- 提醒：用标签训练出来的潜空间再用同一批标签打分，生物学保留的分数会偏高，比较 scVI 和 scANVI 时要记得这一点。
- 标签迁移、种子标注、分类器的选项分别见 `label-transfer-tabula-muris`、`seed-labeling`、`scanvi-classifier-options` 这几张卡。
