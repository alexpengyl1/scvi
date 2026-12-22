---
id: scanvi-classifier-options
title: scANVI 分类器：1.1.0 的修正、线性分类器、怎么检查分类器训练得好不好
category: annotation
class: scvi.model.SCANVI
zh: 用 scANVI 做注释时要决定分类器用默认的 MLP 还是线性层，要看分类损失、校准误差、准确率的曲线和验证集混淆矩阵，或者要解释旧版本（1.1.0 之前）结果为什么差
en: When annotating with scANVI and choosing between the default MLP classifier and a linear one, checking classification loss, calibration error and accuracy curves and the validation confusion matrix, or explaining why results from versions before 1.1.0 were poor
input: 和 scANVI 相同，layers["counts"] 里是原始 count，obs 里有批次列和细胞类型列；先在同一份数据上训练好 scVI
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3，scVI 和三个 scANVI 模型（默认、linear_classifier=True、classifier_parameters 的 logits 为 False）各训练 3 轮；训练、history 里的分类指标、验证集混淆矩阵、取潜空间都跑通；Benchmarker 没有运行，因为环境里没有 scib-metrics"
sources:
  - references/tutorials/scrna/scanvi_fix.md
  - references/api/scvi.model.SCANVI.md
  - references/api/scvi.module.SCANVAE.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import matplotlib.pyplot as plt
import numpy as np
import scvi

BATCH_KEY = "batch"        # obs column naming the batch
LABEL_KEY = "cell_type"    # obs column with cell type labels
```

```python
# Step: train scVI
# Input: adata with layers["counts"], obs[BATCH_KEY]
# Output: trained scVI model
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
scvi_model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")
scvi_model.train(max_epochs=300)
```

```python
# Step: scANVI with the default classifier (MLP), validation metrics recorded every epoch
# Input: trained scVI model, obs[LABEL_KEY]
# Output: model_fix
model_fix = scvi.model.SCANVI.from_scvi_model(
    scvi_model,
    adata=adata,
    labels_key=LABEL_KEY,
    unlabeled_category="Unknown",
)
model_fix.train(max_epochs=100, check_val_every_n_epoch=1)
```

```python
# Step: the same model with a linear classifier, for comparison
# Input: trained scVI model, obs[LABEL_KEY]
# Output: model_fix_linear
model_fix_linear = scvi.model.SCANVI.from_scvi_model(
    scvi_model,
    adata=adata,
    labels_key=LABEL_KEY,
    unlabeled_category="Unknown",
    linear_classifier=True,
)
model_fix_linear.train(max_epochs=100, check_val_every_n_epoch=1)
```

```python
# Step: classifier metrics per epoch, train against validation
# Input: a trained scANVI model
# Output: one plot per metric
for metric in ["classification_loss", "calibration_error", "accuracy"]:
    plt.figure(figsize=(4, 3))
    plt.plot(model_fix.history[f"train_{metric}"], label="train")
    plt.plot(model_fix.history[f"validation_{metric}"], label="validation")
    plt.title(metric)
    plt.legend()
    plt.show()
```

```python
# Step: confusion matrix on the validation cells only
# Input: a trained scANVI model
# Output: conf_mat, rows = observed label, columns = predicted label, each row sums to 1
adata.obs["_prediction"] = model_fix.predict()
val = adata[model_fix.validation_indices].copy()
df = val.obs.groupby([LABEL_KEY, "_prediction"]).size().unstack(fill_value=0)
conf_mat = df / df.sum(axis=1).values[:, np.newaxis]
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.history["train_classification_loss"]`、`["validation_classification_loss"]` | 每轮的分类损失（交叉熵） | 不在 adata 里 |
| `model.history["train_calibration_error"]`、`["validation_calibration_error"]` | 每轮的期望校准误差 | 不在 adata 里 |
| `model.history["train_accuracy"]`、`["validation_accuracy"]` | 每轮的准确率（有标签细胞里预测正确的比例） | 不在 adata 里 |
| `model.validation_indices`、`model.train_indices` | 这个模型验证集和训练集细胞的下标 | 用来取子集 |
| `model.predict()` | 每个细胞预测的类型 | `adata.obs["_prediction"]` |
| `model.get_latent_representation()` | 潜空间，页面把几个模型的分别存起来再用 `Benchmarker` 比较 | `adata.obsm["X_scanvi_fix"]` 等 |

## 要点

- 1.1.0 修正了 scANVI 的一个严重错误：以前分类器把 logits 输出当成概率用。后果是分类损失收敛需要更多轮，准确率、F1、校准误差都显示分类器很差，往 query 迁移标签的效果差（`tutorials/scrna/scanvi_fix.md`）。
- `scvi-tools>=1.1.0` 默认就是修正后的行为。要复现旧版本的行为，给 `SCANVI` 传 `classifier_parameters={"logits": False}`（`scanvi_fix.md`）。
- `linear_classifier=True` 把 MLP 分类器换成单个线性层（`scanvi_fix.md`、`api/scvi.model.SCANVI.md`）。页面的猜想是，以前需要更复杂的 MLP 分类器是因为模型的设定有错（`scanvi_fix.md`）。
- 看曲线时关心的不是 100 轮后是否收敛，而是曲线稳不稳、验证集指标有没有和训练集分开。未修正的模型分类损失大一个数量级，后期校准误差急升、准确率急降；修正后的两个模型曲线稳定，线性的看起来更平滑一些（`scanvi_fix.md`）。
- 混淆矩阵只看验证集，因为分类器在训练集上容易过拟合，要看它在没见过的细胞上的表现（`scanvi_fix.md`）。
- 页面的整合指标结果：从未修正到修正，批次整合略有下降，但和生物学保留的提高相比很小；用线性分类器时提高更明显（`scanvi_fix.md`）。
- 比较几个模型时其他参数（如 `max_epochs`）保持一样，比较才公平（`scanvi_fix.md`）。

## 文档没说的

- 页面没有解释 `max_epochs=300`（scVI）和 `max_epochs=100`（scANVI）；这里也没有像整合教程那样写 `n_samples_per_label=100`，页面没有说明原因。
- reference 文件开头的注释写着“页面没有显示版本”，但页面的输出里打印了 `Last run with scvi-tools version 1.5.2`，所以这里填 1.5.2。
- 默认分类器是两层各 128 个单元的隐藏层加一个线性输出层；`linear_classifier=True` 时只有一个 `Linear(n_latent, 类别数)`；`{"logits": False}` 是在默认分类器最后多加一个 Softmax（实测，打印 `model.module.classifier`）。
- `history` 里还有 `train_f1_score` 和 `validation_f1_score`（实测），页面没有画。`validation_` 开头的键只有写了 `check_val_every_n_epoch` 才有（实测）。
- 页面的 `groupby` 没有写 `observed`；pandas 3.1.2 上可以运行（实测）。
- `scvi-new` 环境没有 scib-metrics，页面最后比较 `X_pca`、scVI 和三个 scANVI 潜空间的 `Benchmarker` 一步要先安装才能跑；写法见 `scanvi-integration` 这张卡。
- 提醒：`classifier_parameters={"logits": False}` 是为了复现旧错误，正常分析不要用。
