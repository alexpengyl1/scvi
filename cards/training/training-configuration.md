---
id: training-configuration
title: 用配置对象写训练设置（TrainingPlanConfig、TrainerConfig）
category: training
class: scvi.train.TrainingPlanConfig
zh: 想把训练设置写成可以保存、复用的配置对象，而不是零散的 plan_kwargs 和 trainer 关键字参数
en: To write training settings as reusable config objects instead of loose plan_kwargs and trainer keyword arguments
input: 已经 setup_anndata 并建好的模型；SCANVI 等半监督模型要换用对应的 plan config 类
version: 页面未注明
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3，max_epochs 降到 3 和 2，骨架四块全部跑通（SCANVI 用 from_scvi_model 建）；另外检查了 config 与关键字参数谁优先、传 dict、传错 config 类"
sources:
  - references/user-guide/use-cases/training_configuration.md
  - references/api/scvi.train.TrainingPlanConfig.md
  - references/api/scvi.train.TrainerConfig.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports
# Input: none
# Output: names used below
import scvi
from scvi.train import TrainingPlanConfig, TrainerConfig
```

```python
# Step: write the training plan and the trainer settings as config objects
# Input: none
# Output: plan_config, trainer_config
plan_config = TrainingPlanConfig(lr=1e-3, weight_decay=0.0, compile=False)
trainer_config = TrainerConfig(early_stopping=True, early_stopping_patience=10)
```

```python
# Step: train with both configs
# Input: model built on an adata registered with setup_anndata
# Output: trained model
model.train(
    max_epochs=100,
    plan_config=plan_config,
    trainer_config=trainer_config,
)
```

```python
# Step: (SCANVI) a semi-supervised model takes its own plan config class
# Input: model_scanvi, a scvi.model.SCANVI model
# Output: trained SCANVI model
from scvi.train import SemiSupervisedTrainingPlanConfig

plan_config = SemiSupervisedTrainingPlanConfig(lr=1e-3, compile=False)
model_scanvi.train(max_epochs=20, plan_config=plan_config)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `TrainingPlanConfig(...)` | 训练计划的设置：优化器、学习率、KL warm-up、compile 等 | 传给 `train(plan_config=...)` |
| `TrainerConfig(...)` | Lightning trainer 的设置：早停、日志、checkpoint 等 | 传给 `train(trainer_config=...)` |
| `plan_config.to_kwargs()` | 把配置展开成字典 | 返回 dict |
| `model.train(..., plan_config=..., trainer_config=...)` | 训练好的模型 | 模型对象；曲线在 `model.history` |

## 要点

- `plan_config` 管训练计划（优化器、KL warm-up、compile 等），`trainer_config` 管 Lightning trainer（早停、日志、callbacks 等）；两个都可以不给（`user-guide/use-cases/training_configuration.md`）。
- 可以和关键字参数混用：`plan_kwargs` 盖过 `plan_config`，`trainer_kwargs` 盖过 `trainer_config`（`training_configuration.md`）。`train()` 的说明里还写明显式参数同样优先，并且两个 config 都可以是配置对象或 mapping（`api/scvi.model.SCVI.md`）。
- plan config 要和模型背后的训练计划对应：`TrainingPlanConfig` 用于多数无监督模型（如 SCVI）；`SemiSupervisedTrainingPlanConfig` 用于 SCANVI 等半监督模型；`AdversarialTrainingPlanConfig`、`SemiSupervisedAdversarialTrainingPlanConfig` 用于带对抗混合的模型；`PyroTrainingPlanConfig`、`LowLevelPyroTrainingPlanConfig` 用于 Pyro 模型；`ClassifierTrainingPlanConfig` 用于分类器训练计划（`training_configuration.md`）。
- 拿不准用哪个类时，仍然可以照旧用 `plan_kwargs`（`training_configuration.md`）。
- 两个 config 的字段和默认值与 `TrainingPlan`、`Trainer` 的参数相同，例如 `lr=0.001`、`weight_decay=1e-06`、`n_epochs_kl_warmup=400`、`early_stopping=False`、`early_stopping_patience=45`、`check_val_every_n_epoch=None`（`api/scvi.train.TrainingPlanConfig.md`、`api/scvi.train.TrainerConfig.md`）。

## 文档没说的

- 页面例子里的 `TrainerConfig(early_stopping=True, early_stopping_patience=10)` 在 1.5.3 里不会打开早停：`train()` 自己的参数 `early_stopping=False` 被当作显式参数，盖掉了 config 里的值；`model.history` 里也没有验证集指标（实测）。要写成 `model.train(early_stopping=True, trainer_config=trainer_config)`，patience 等其余设置留在 config 里可以生效（实测）。
- `TrainerConfig(max_epochs=...)` 同样不起作用：不给 `train()` 的 `max_epochs` 时用的是按细胞数算出的默认轮数，`TrainerConfig(max_epochs=2)` 实际跑了 400 轮（实测）。轮数要写在 `model.train(max_epochs=...)` 里。
- `TrainerConfig(check_val_every_n_epoch=1)` 生效；同时写 `model.train(check_val_every_n_epoch=2)` 时以后者为准。`plan_kwargs={"lr": 5e-3}` 盖过 `TrainingPlanConfig(lr=1e-3)`。两个 config 传普通 dict 也可以（均为实测）。
- 把 `SemiSupervisedTrainingPlanConfig` 传给 SCVI 会在训练时报 `TypeError: VAE.loss() got an unexpected keyword argument 'classification_ratio'`（实测）。
- 页面没有解释例子里 `weight_decay=0.0`、`compile=False`、`early_stopping_patience=10` 为什么取这些值。
- 1.5.3 的 `scvi.train` 里还有一个 `KwargsConfig`，页面没有提到（实测，未使用）。
