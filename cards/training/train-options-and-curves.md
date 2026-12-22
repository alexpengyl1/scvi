---
id: train-options-and-curves
title: train() 的常用参数与训练曲线
category: training
class: scvi.model.SCVI
zh: 要定训练轮数、batch 大小、用哪种设备、训练集和验证集的比例，或者要画训练和验证曲线判断欠拟合、过拟合
en: To set epochs, batch size, device and the train/validation split of train(), or to plot training and validation curves and judge under- or overfitting
input: 已经 setup_anndata 并建好的模型（这里以 SCVI 为例）
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3，max_epochs 降到 3，骨架各块全部跑通；另外试了 accelerator 取 auto、cpu、mps，train_size 加 validation_size 小于 1，plan_kwargs 里的 reduce_lr_on_plateau"
sources:
  - references/tutorials/quick_start/api_overview.md
  - references/tutorials/use_cases/autotune_scvi.md
  - references/api/scvi.model.SCVI.md
  - references/api/scvi.train.Trainer.md
  - references/api/scvi.train.TrainingPlan.md
  - references/api/scvi.model.get_max_epochs_heuristic.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import matplotlib.pyplot as plt
import scvi

TRAIN_SIZE = 0.8      # fraction of cells used for training; the rest is the validation set
```

```python
# Step: train and record validation metrics every epoch
# Input: model built on an adata registered with setup_anndata
# Output: trained model; model.history holds training and validation metrics
model.train(train_size=TRAIN_SIZE, check_val_every_n_epoch=1)
```

```python
# Step: (alternative to the block above) fix the number of epochs and the learning rate
# Input: model built on an adata registered with setup_anndata
# Output: trained model; model.history holds training metrics only
model.train(max_epochs=100, plan_kwargs={"lr": 0.0005})
```

```python
# Step: plot training against validation for the three loss terms
# Input: model trained with validation metrics recorded
# Output: one figure per loss term
hist = model.history


def plot_metric(train_key, val_key, title, ylabel):
    plt.figure(figsize=(6, 4))
    plt.plot(hist[train_key], label="train")
    plt.plot(hist[val_key], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


plot_metric("elbo_train", "elbo_validation", "ELBO", "ELBO")
plot_metric("reconstruction_loss_train", "reconstruction_loss_validation", "Reconstruction loss", "Negative log likelihood")
plot_metric("kl_local_train", "kl_local_validation", "KL divergence (latent z)", "KL(q(z|x)||p(z))")
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.history` | 字典，每个键对应一个按 epoch 排的 DataFrame | 模型对象上，不在 adata 里 |
| `model.history["elbo_train"]`、`["elbo_validation"]` | ELBO，模型优化的总损失 = 重构损失 + KL | 同上 |
| `model.history["reconstruction_loss_train"]`、`["reconstruction_loss_validation"]` | 重构损失（负对数似然），count 被还原得多好 | 同上 |
| `model.history["kl_local_train"]`、`["kl_local_validation"]` | 潜变量 z 的 KL 散度，潜空间被正则的程度 | 同上 |
| `scvi.model.get_max_epochs_heuristic(n_obs)` | 不写 `max_epochs` 时用的轮数 | 返回整数 |

## 要点

- 轮数：`max_epochs=None` 时用 `get_max_epochs_heuristic`，细胞数不超过 20,000 时是 400，超过后是 20000 ÷ 细胞数 × 400，最少 1（`api/scvi.model.SCVI.md`、`api/scvi.model.get_max_epochs_heuristic.md`）。
- 划分：`train_size=None` 实际约为 0.9；`validation_size=None` 时取 `1 - train_size`；两者之和小于 1 时剩下的细胞成为 test set；`shuffle_set_split=True` 先打乱再划分（`api/scvi.model.SCVI.md`）。
- 验证曲线：`train_size=0.8` 表示 80% 细胞训练、20% 验证；`check_val_every_n_epoch=1` 表示每轮记录验证损失，早停等 callback 也用这些值（`tutorials/quick_start/api_overview.md`）。Trainer 的说明是：默认不做验证，除非 `early_stopping=True`（`api/scvi.train.Trainer.md`）。
- 看曲线：验证集 ELBO 回升、KL 不稳定、重构损失突然变大是过拟合的表现；训练集 ELBO 没有收敛是欠拟合。两者都影响下游分析是否可靠（`api_overview.md`）。
- 设备：`accelerator` 默认 `"auto"`，可取 `"cpu"`、`"gpu"`、`"mps"` 等；`devices="auto"` 且不是 CPU 时用第一块可用设备。文档说找到 GPU 就默认使用（`api/scvi.model.SCVI.md`、`api_overview.md` 的 Important）。
- `batch_size` 默认 128；`early_stopping` 默认 `False`，更多早停参数经 `**trainer_kwargs` 传给 `scvi.train.Trainer`（`api/scvi.model.SCVI.md`）。
- `plan_kwargs` 传给 `scvi.train.TrainingPlan`，默认值：`lr=0.001`、`weight_decay=1e-06`、`optimizer="Adam"`；`n_epochs_kl_warmup=400`，KL 权重在这些轮里从 `min_kl_weight=0.0` 升到 `max_kl_weight=1.0`，设为 `None` 时改用 `n_steps_kl_warmup`；`reduce_lr_on_plateau=False`，打开后按 `lr_scheduler_metric="elbo_validation"`、`lr_patience=30`、`lr_factor=0.6` 降学习率（`api/scvi.train.TrainingPlan.md`）。

## 文档没说的

- 直接 `model.train()` 时 `model.history` 只有 `elbo_train`、`kl_global_train`、`kl_local_train`、`reconstruction_loss_train`、`train_loss` 五个键，没有验证集指标，虽然仍划出了 10% 的细胞（实测）。`user-guide/use-cases/using_callbacks.md` 写“不设置时 `check_val_every_n_epoch` 为 1”，与 1.5.3 的行为不一致；`api/scvi.train.Trainer.md` 的说法与实测一致。
- 加 `check_val_every_n_epoch=1` 后多出 `elbo_validation`、`kl_global_validation`、`kl_local_validation`、`reconstruction_loss_validation`、`validation_loss`；`plan_kwargs={"reduce_lr_on_plateau": True}` 时还会多一个 `lr-Adam`（实测）。
- 这台 Apple silicon Mac 上 `accelerator="auto"` 用的是 CPU（日志 `GPU available: True (mps), used: False`，并有警告说 mps 要显式指定），写 `accelerator="mps"` 才用 Apple GPU（实测）。和“找到 GPU 就默认使用”的说法不同。
- 划分结果在 `model.train_indices`、`model.validation_indices`、`model.test_indices`（实测；API reference 里没有列出这三个属性）。
- 第三块的 `max_epochs=100` 和 `lr=0.0005` 是 `tutorials/use_cases/autotune_scvi.md` 里为它的数据调出来的示例值，页面没有说它们适用于别的数据。
- `gene_likelihood` 要写 `"nb"`。用户指南写的 `"negative_binomial"` 在 1.5.3 建模型时不报错，到 `train()` 报 `UnboundLocalError`（实测）。
- 提醒（推论，不是文档原话）：细胞数远多于 20,000 时默认轮数少于 400，而 `n_epochs_kl_warmup` 仍是 400，训练结束时 KL 权重还没有升到 1。
