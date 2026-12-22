---
id: early-stopping-callbacks
title: 早停与保存最佳模型（callbacks）
category: training
class: scvi.train.SaveCheckpoint
zh: 想让训练在验证指标不再变好时自动停下，或者想在训练过程中保存指标最好的那个模型
en: To stop training automatically once a validation metric stops improving, or to keep the best model seen during training
input: 已经 setup_anndata 并建好的模型
version: 页面未注明
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3，max_epochs 降到 3，骨架三块全部跑通；另外用 patience=1、min_delta=1e6 确认早停会触发（30 轮里第 2 轮停），用 SCVI.load 读回了 best_model_path，试了 enable_checkpointing=True"
sources:
  - references/user-guide/use-cases/using_callbacks.md
  - references/api/scvi.train.SaveCheckpoint.md
  - references/api/scvi.train.Trainer.md
---

## 最小骨架

```python
# Step: imports
# Input: none
# Output: names used below
import scvi
from scvi.train import SaveCheckpoint
```

```python
# Step: train with early stopping on the validation ELBO
# Input: model built on an adata registered with setup_anndata
# Output: trained model; training stops after 10 validation checks without improvement
early_stopping_kwargs = {
    "early_stopping": True,
    "early_stopping_monitor": "elbo_validation",
    "early_stopping_patience": 10,
    "early_stopping_min_delta": 0.0,
    "check_val_every_n_epoch": 1,
}
model.train(**early_stopping_kwargs)
```

```python
# Step: (alternative) save checkpoints and load the best state when training ends
# Input: model built on an adata registered with setup_anndata
# Output: trained model holding the best state; one checkpoint folder with model.pt
checkpoint = SaveCheckpoint(
    monitor="elbo_validation", load_best_on_end=True, check_nan_gradients=True
)
model.train(callbacks=[checkpoint])
print(checkpoint.best_model_path, checkpoint.best_model_score)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.train(**early_stopping_kwargs)` | 提前停下的模型；实际轮数是 `len(model.history["elbo_train"])` | 模型对象 |
| `checkpoint.best_model_path` | 指标最好的那个 checkpoint 的文件夹，里面是 `model.pt` | `scvi.settings.logging_dir` 下按日期、时间和 monitor 命名的子文件夹 |
| `checkpoint.best_model_score` | 上面那个 checkpoint 的指标值 | callback 对象 |
| `scvi.model.SCVI.load(checkpoint.best_model_path, adata=adata)` | 把保存的最佳模型读回来 | 返回模型 |
| `model.train(enable_checkpointing=True)` | 不自己建 callback，用默认的 `SaveCheckpoint` | 同上，默认 `checkpointing_monitor="validation_loss"` |

## 要点

- scvi-tools 有两个自带 callback：早停 `LoudEarlyStopping` 和保存 checkpoint 的 `SaveCheckpoint`（`user-guide/use-cases/using_callbacks.md`）。
- 训练时自动记录、可以拿来监控的指标：`elbo_validation`、`reconstruction_loss_validation`、`kl_local_validation`、`elbo_train`、`reconstruction_loss_train`、`kl_local_train`、`validation_classification_loss`、`validation_accuracy`、`validation_f1_score`、`validation_calibration_error`；哪些可用因模型而异（`using_callbacks.md`）。
- `patience` 数的是“检查次数”，默认每轮训练后检查一次；`min_delta` 是算作改善所需的最小变化；`mode` 取 `"min"` 或 `"max"`（`using_callbacks.md`）。Trainer 的默认值：`early_stopping_patience=45`、`early_stopping_min_delta=0.0`、`early_stopping_monitor="elbo_validation"`、`early_stopping_warmup_epochs=0`（`api/scvi.train.Trainer.md`）。
- 有些模型默认就开早停，例如 `TOTALVI`、`MULTIVI`；不需要时可以关掉（`using_callbacks.md`）。
- `check_nan_gradients=True` 时，训练因损失或梯度出现 NaN 而报错的话会把此前最好的模型存下来；程序不会自行恢复，需要用户自己读回这个模型继续分析或换参数再训练；这个选项会增加训练时间（`using_callbacks.md`，1.3.0 起）。
- `SaveCheckpoint` 的已知问题：checkpoint 里没有 `train_indices`、`validation_indices`、`test_indices`，也没有 `history`（最终模型里有）；不支持 `save_weights_only` 和 `save_last`（`api/scvi.train.SaveCheckpoint.md`）。
- 早停参数也可以写进 `TrainerConfig`（`using_callbacks.md`），注意下面“文档没说的”第 2 条。

## 文档没说的

- `using_callbacks.md` 写“不设置时 `check_val_every_n_epoch` 为 1”。1.5.3 里直接 `model.train()` 不做验证，`model.history` 里没有任何 `*_validation` 键（实测）；`api/scvi.train.Trainer.md` 的说法是默认不验证，除非 `early_stopping=True`。实测 `early_stopping=True`、传入 `SaveCheckpoint`、`enable_checkpointing=True` 这三种情况都会自动开始每轮验证。
- 页面第二个例子把 `early_stopping=True` 写在 `TrainerConfig(...)` 里再 `model.train(trainer_config=...)`。1.5.3 里这样写早停不生效：`train()` 自己的 `early_stopping=False` 会盖掉 config 里的值，用 patience=1、min_delta=1e6 测试跑满了全部轮数；要在 `model.train(early_stopping=True, trainer_config=...)` 里再写一次才生效（实测）。
- 页面的 `SaveCheckpoint` 例子没有写 import；类在 `scvi.train` 下（`api/scvi.train.SaveCheckpoint.md`）。
- 页面没有解释例子里 `patience=10`、`min_delta=0.0` 为什么取这些值。
- 不设 `dirpath` 时 checkpoint 写到 `scvi.settings.logging_dir`，默认是当前工作目录下的 `scvi_log/`（实测）。
- 提醒：早停监控验证集指标时，验证集的大小由 `train_size` 决定，默认约 10% 的细胞（见 `train-options-and-curves` 这张卡）。
