---
id: autotune
title: autotune：用 Ray Tune 自动调超参数
category: training
class: -
zh: 想自动搜索 n_hidden、n_layers、学习率等超参数，按验证损失或按 scib-metrics 的整合分数挑最好的一组
en: To search hyperparameters such as n_hidden, n_layers and learning rate automatically, selecting by validation loss or by a scib-metrics integration score
input: 原始 count 在 layers["counts"]；先对模型类跑 setup_anndata，batch_key 和 labels_key 都要明确写出（按 scib 指标调参时要用）
version: 1.5.2
tested: "no | 这个环境没有装 ray 和 hyperopt（pip install scvi-tools[autotune]），run_autotune 报 ModuleNotFoundError；只确认了 from scvi import autotune 能导入"
sources:
  - references/tutorials/use_cases/autotune_scvi.md
  - references/user-guide/use-cases/hyper_parameters_tuning.md
  - references/api/scvi.autotune.run_autotune.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import os

import ray
import scvi
from ray import tune
from scvi import autotune

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["TUNE_DISABLE_STRICT_METRIC_CHECKING"] = "1"

BATCH_KEY = "cell_source"
LABEL_KEY = "cell_type"
CAT_COVARIATES = ["donor"]
CONT_COVARIATES = ["percent_mito", "percent_ribo"]
scvi.settings.logging_dir = "autotune_logs"     # trial results are written here
```

```python
# Step: register the data with the model class
# Input: adata with layers["counts"] and the obs columns named above
# Output: adata registered for scvi.model.SCVI
model_cls = scvi.model.SCVI
model_cls.setup_anndata(
    adata,
    layer="counts",
    labels_key=LABEL_KEY,
    batch_key=BATCH_KEY,
    categorical_covariate_keys=CAT_COVARIATES,
    continuous_covariate_keys=CONT_COVARIATES,
)
```

```python
# Step: define the search space and tune on the validation loss
# Input: registered adata
# Output: results; results.result_grid lists every trial with its metric
search_space = {
    "model_params": {"n_hidden": tune.choice([64, 128, 256]), "n_layers": tune.choice([1, 2, 3])},
    "train_params": {"max_epochs": 100, "plan_kwargs": {"lr": tune.loguniform(1e-4, 1e-2)}},
}
ray.init(log_to_driver=False)
results = autotune.run_autotune(
    model_cls, data=adata, mode="min", metrics="validation_loss",
    search_space=search_space, num_samples=5,
    resources={"cpu": 10, "gpu": 1}, ignore_reinit_error=True,
)
print(results.result_grid)
```

```python
# Step: (alternative) tune on a scib-metrics score instead of the validation loss
# Input: registered adata, search_space
# Output: results_scib
results_scib = autotune.run_autotune(
    model_cls, data=adata, metrics="Batch correction", mode="max",
    search_space=search_space, num_samples=2, seed=0,
    scheduler="asha", searcher="hyperopt", resources={"cpu": 20, "gpu": 0},
    scib_subsample_rows=10000, ignore_reinit_error=True, solver="randomized",
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `autotune.run_autotune(...)` | 一次调参实验的结果对象 | 变量 `results`；文件在 `scvi.settings.logging_dir` 下的 `scvi_<编号>/` |
| `results.result_grid` | 每个 trial 的指标值和路径；路径名里带这次抽到的超参数 | 打印出来看 |
| Tensorboard | Ray 默认把各 trial 的指标画进去，通常在 `http://localhost:6006/` | 调参结束后打开 |
| `scvi.model.SCVI(adata, n_hidden=..., n_layers=...)` + `train(max_epochs=100, plan_kwargs={"lr": ...})` | 用选出的超参数重新训练的模型 | 教程最后这样做 |

## 要点

- `scvi.autotune` 仍在开发中，API 可能变（`tutorials/use_cases/autotune_scvi.md` 的 Warning）。需要 `pip install scvi-tools[autotune]`（`user-guide/use-cases/hyper_parameters_tuning.md` 的 Note）。
- 调参前数据必须先用 `setup_anndata` 登记；要用 scib 指标调参，`batch_key` 和 `labels_key` 必须明确写出（`autotune_scvi.md`）。
- `search_space` 分两部分：`model_params` 是传给模型构造函数的参数，`train_params` 是传给 `train` 的参数，两类参数都可以搜（`hyper_parameters_tuning.md`）。
- `num_samples` 是总共抽多少组超参数，也就是总共训练多少个模型；`max_epochs` 是每个模型最多训练的轮数，调度器可能提前停掉一些 trial；`resources` 是整个实验最多能用的资源（`autotune_scvi.md`）。
- `metrics` 通常用训练时每步都会算的指标，如 `"elbo_validation"`、`"validation_loss"`，配 `mode="min"`（`hyper_parameters_tuning.md`、`autotune_scvi.md`）。
- 1.3 起可以按 scib-metrics 调参，目前只支持 SCVI 和 SCANVI。可选指标：`"Silhouette label"`、`"Silhouette batch/BRAS"`、`"Isolated labels"`、`"Leiden NMI"`、`"Leiden ARI"`、`"KMeans NMI"`、`"KMeans ARI"`、`"cLISI"`、`"iLISI"`、`"KBET"`、`"Graph connectivity"`、`"PCR comparison"`，以及三个汇总指标 `"Batch correction"`、`"Bio conservation"`、`"Total"`；都在 0 到 1 之间，越高越好，所以配 `mode="max"`（`autotune_scvi.md`）。
- 为省时间，scib 指标只在随机抽出的细胞上算，默认 100 个，用 `scib_subsample_rows` 改；比较 bio conservation 类指标通常要用半监督模型（`autotune_scvi.md`）。
- 1.4.1 起可以把实验记录到 MLflow：装 `mlflow` 和 `scvi-tools[mlflow]`，启动 `mlflow ui --host 0.0.0.0 --port 5000`，在代码开头把它的地址填进 scvi-tools 的设置（`hyper_parameters_tuning.md`）。

## 文档没说的

- 这个环境里 `run_autotune` 的 API reference 是空的（只有一句 `Autotune is unavailable; install scvi-tools[autotune]`），所以它的完整参数表和默认值在这个 skill 里查不到，只能以教程里出现的参数为准。
- 没有装 ray、hyperopt 时：`from scvi import autotune` 可以导入，`from ray import tune` 报错，`run_autotune` 报 `ModuleNotFoundError: Please install ['hyperopt', 'ray.tune']`（实测）。这台 Mac 也没有装 `scib-metrics`，第四块还需要它。
- 页面没有解释搜索范围（`n_hidden` 取 64/128/256、`n_layers` 取 1 到 3、`lr` 取 1e-4 到 1e-2）、`num_samples=5`、`scheduler="asha"`、`searcher="hyperopt"`、`solver="randomized"`、两处 `os.environ` 设置的理由。
- 教程没有给出“直接取最佳超参数”的代码，只打印了 `result_grid`，再手工把两组参数各训练一次比较 UMAP 和 scib 分数。
- 骨架里两处 `run_autotune` 的参数和教程相同，只是为了缩短把多个参数写在了一行。
- 教程正文还在讲 `ModelTuner` 类和它的 `fit` 方法，代码用的却是 `autotune.run_autotune`；正文说选 2000 个高变基因，代码是 `n_top_genes=1200`。以代码为准。
- 提醒：`resources={"cpu": 10, "gpu": 1}` 是教程那台机器的配置，要改成自己机器有的核数；`"gpu"` 在 Ray 里通常指 NVIDIA GPU，这台 Mac 上能否用 MPS 没有测过。
- 提醒：调参要训练 `num_samples` 个模型，比单次训练慢得多；整合任务可以先用 `integration/scvi` 卡的教程参数，效果不满意再调。
