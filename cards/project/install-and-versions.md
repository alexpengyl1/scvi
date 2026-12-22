---
id: install-and-versions
title: 安装、Python 版本、可选依赖、1.3.3 与 1.5.3 的差别、常见问题
category: project
class: -
zh: 要新装或升级 scvi-tools、确认某个环境里是哪个版本，或者想知道旧环境 scvi_env（1.3.3）和新环境 scvi-new（1.5.3）在写法和行为上有什么不同
en: To install or upgrade scvi-tools, check which version an environment has, or see how the old environment scvi_env (1.3.3) and the new one scvi-new (1.5.3) differ in usage and behaviour
input: conda 或 pip；文档写明目前支持 Python 3.12 到 3.14
version: 页面未注明
tested: "no | 安装命令按要求没有运行；查版本的三条命令在这台电脑上运行过（scvi-new 是 1.5.3，scvi_env 是 1.3.3）；两个版本的差别是在这两个环境里逐项核对的：比较函数签名和依赖声明，各用 scvi.data.synthetic_iid() 训练 2 轮，并互相读取对方保存的模型"
sources:
  - references/project/installation.md
  - references/project/faq.md
  - references/project/changelog.md
  - references/user-guide/models/scvi.md
  - references/api/scvi.external.MRVI.md
  - references/api/scvi.model.MULTIVI.md
  - references/user-guide/use-cases/hyper_parameters_tuning.md
---

## 最小骨架

```bash
# Step: create a fresh environment
# Input: conda (the docs recommend Miniforge or Mamba)
# Output: an empty environment with a supported Python
conda create -n scvi-env python=3.13  # any python 3.12 to 3.14
conda activate scvi-env
```

```bash
# Step: install scvi-tools; run one of these lines
# Input: the activated environment
# Output: scvi-tools and its dependencies
pip install -U scvi-tools                  # basic CPU version
pip install -U "scvi-tools[metal]"         # Apple silicon (MPS)
pip install -U "scvi-tools[cuda]"          # NVIDIA GPU on Linux
conda install scvi-tools -c conda-forge    # conda instead of pip, CPU version
```

```bash
# Step: add optional capabilities when a task needs them
# Input: the activated environment
# Output: the extra packages for that capability
pip install -U "scvi-tools[hub]"           # scvi.hub
pip install -U "scvi-tools[autotune]"      # scvi.autotune
pip install -U "scvi-tools[dataloaders]"   # custom dataloaders
pip install -U "scvi-tools[tutorials]"     # everything the tutorials use
```

```bash
# Step: check which version an environment has
# Input: environment names
# Output: version strings
conda run -n scvi-new python -c "import scvi; print(scvi.__version__)"
conda run -n scvi_env python -c "import scvi; print(scvi.__version__)"
conda run -n scvi-new pip show scvi-tools
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `pip install -U scvi-tools` | 最轻的基本安装，CPU 版 | 当前环境 |
| `pip install -U "scvi-tools[metal]"` | Apple silicon 的 MPS 支持 | 当前环境 |
| `pip install -U "scvi-tools[cuda]"` | Linux 上 NVIDIA GPU 的支持，CUDA 12；`cuda13` 对应 CUDA 13 | 当前环境 |
| `pip install -U "scvi-tools[optional]"` | 全部可选依赖（自定义数据加载器、autotune、模型库等）；`[all]` 是全部功能 | 当前环境 |
| `conda run -n scvi-new python -c "import scvi; print(scvi.__version__)"` | 版本号；这台电脑上是 `1.5.3`，`scvi_env` 是 `1.3.3`（实测） | 打印 |

## 要点

- 建议装进一个新的虚拟环境，避免和别的包冲突。目前支持 Python 3.12 到 3.14；conda 推荐 Miniforge 或 Mamba，venv 推荐 uv。有些系统上带方括号的包名要加引号（`project/installation.md`）。
- 不打算用加速设备时直接安装，PyTorch 由包管理器自动装上；要用 NVIDIA GPU 或 Apple silicon 时装带对应依赖的写法。显卡不支持最新 PyTorch 时，先按 PyTorch 官网的说明装好 PyTorch，再装 scvi-tools（`installation.md`）。
- 默认只装最轻的形式，其他功能按 extra 安装：`autotune`、`hub`、`regseq`、`file-sharing`、`parallel`、`interpretability`、`dataloaders`、`mlflow`、`cuda`、`cuda13`、`tpu`、`metal`、`rapids`、`rapids-cuda12`、`rapids-cuda13`；`tutorials`、`optional`、`all` 是三个打包的写法（`installation.md`）。
- 文档里写明的版本变化：v1.5 起不再支持 Jax，`JaxSCVI` 在 v1.5 移除（`installation.md`；`user-guide/models/scvi.md`）；MrVI 改用 PyTorch 实现，Jax 版从 v1.5 起弃用（`api/scvi.external.MRVI.md`）；MULTIVI 从 v1.4 起不再支持 `setup_anndata`，要用 `setup_mudata`（`api/scvi.model.MULTIVI.md`）；v1.4.1 起可以把实验记到 MLflow（`user-guide/use-cases/hyper_parameters_tuning.md`）。
- 在 R 里通过 reticulate 调用，文档只建议用于基础功能；最简单的装法是在 conda 环境里 `conda install -c conda-forge r-base r-essentials r-reticulate`。另外有放在 GHCR 上的 Docker 镜像（`installation.md`）。
- FAQ，`batch_key` 和 `categorical_covariate_keys` 的区别：两者都放要去掉影响的分类协变量，能用 `batch_key` 就先用它。`batch_key` 放最主要的技术因素（测序实验室、lane、测序类型、数据集来源），并且独有这些功能：`dispersion="gene-batch"`、`batch_representation="embedding"`、`transform_batch` 反事实解码、`use_observed_lib_size=False` 时按批次设库大小的先验。`categorical_covariate_keys` 可以一次给多个协变量。两者默认都做 one-hot、默认只进解码器，对 `encode_covariates` 和 `deeply_inject_covariates` 的反应相同（`project/faq.md`）。
- FAQ，训练中出现 NaN：没有直接的解法，通常是数值不稳定，逐项检查：数据质量（去掉 count 很低的细胞）；模型要原始 count 时数据不能标准化过，`setup_anndata` 的 `layer` 要写对；训练参数（学习率、batch size、梯度裁剪）；激活函数（指数换成 softplus）；有对抗训练的模型（如 totalVI）先关掉对抗部分试试；v1.3.0 起 `SaveCheckpoint` 回调有 `on_exception` 选项，训练出错时保存到那时为止最好的模型（`faq.md`）。

## 文档没说的

- 本地的 `references/project/changelog.md` 只有一行 include 指令，没有正文。下面标了（实测）的版本差别是在这台电脑的两个环境里核对的：`scvi_env`（scvi-tools 1.3.3，Python 3.10.14，anndata 0.11.4，pandas 2.3.3，torch 2.7.1）和 `scvi-new`（scvi-tools 1.5.3，Python 3.13.18，anndata 0.14.0，pandas 3.1.2，torch 2.16.0）。
- （实测）会让旧代码报错或者结果不同的地方：`model.history` 里的 `train_loss_epoch` 在 1.5.3 叫 `train_loss`；`gene_likelihood="negative_binomial"` 在 1.5.3 的 `train()` 报 `UnboundLocalError`，在 1.3.3 的 `train()` 不报错但实际没有训练（权重没变，`model.history` 是空的，`is_trained_` 却是 `True`，之后还能取出 latent），两个版本都要写 `"nb"`；`MULTIVI.setup_anndata` 在 1.3.3 只给警告，在 1.5.3 报 `NotImplementedError`；`MULTIVI.get_normalized_expression` 的 `return_mean` 默认值从 `True` 变成 `False`；`scvi.external.MRVI` 在 1.3.3 是 Jax 实现，在 1.5.3 是 PyTorch 实现。
- （实测）1.5.3 没有的：`scvi.model.JaxSCVI`、`JaxTrainingMixin`、`JaxVAE`、`scvi.settings.jax_preallocate_gpu_memory`；jax、flax、numpyro、optax 不再是依赖。
- （实测）1.5.3 新增的：各模型类的 `setup_annbatch`、`differential_abundance`、`get_aggregated_posterior`；`scvi.model.mlxSCVI`；`scvi.external` 里的 `CYTOVI`、`DIAGVI`、`DRVI`、`JointEmbeddingSCVI`、`VIVS`；`train()` 的 `plan_config`、`trainer_config`；`load()` 的 `allowed_classes_names_list`；`load_query_data()` 的 `transfer_batch`；`differential_expression()` 的 `dataloader`；`TrainingPlan` 的 `fused_optimizer`（默认 `False`）、`on_step`、`on_epoch`。`AUTOZI`、`LinearSCVI`、`PEAKVI`、`SCAR`、`SysVI`、`MRVI` 的构造函数多了 `registry` 参数（`SCVI`、`SCANVI` 在 1.3.3 已经有）。
- （实测）模型文件：`scvi_env` 里 1.3.3 保存的 scVI 模型，在 `scvi-new` 里能直接 `load` 并取 latent。反过来，`scvi-new` 保存的模型在 `scvi_env` 里读不了，报 `NotImplementedError: (<StringDtype(storage='python', na_value=nan)>, array(['train_loss'], dtype=object))`。
- （实测）这台 Mac 上两个版本默认都在 CPU 上训练，并提示可以写 `accelerator="mps"`；写了之后两个版本都在 `mps:0` 上训练。`scvi_env` 没有装 mlx，所以 PyTorch 的 MPS 训练不需要它；1.5.3 的 `metal` 这个 extra 装的是 `mlx`、`mlx-metal`、`torchvision`、`torchaudio`（1.3.3 里是 `jax-metal`）。
- （实测，包的依赖声明）Python 要求从 1.3.3 的 `>=3.10` 变成 1.5.3 的 `>=3.12`；1.5.3 把 `scanpy[skmisc]>=1.11` 列为必装依赖，1.3.3 里 scanpy 是一个 extra。extras：1.5.3 新增 `cuda13`、`diagvi`、`mlflow`、`rapids`、`rapids-cuda12`、`rapids-cuda13`、`tpu`；1.3.3 有而 1.5.3 没有的是 `aws`、`dev`、`docs`、`docsbuild`、`editing`、`scanpy`、`test`、`tests`。`dataloaders` 在 1.5.3 多了 `annbatch[zarrs]>=0.3`。
- 提醒：`scvi_env` 是 Python 3.10，装不了 1.5.3；要升级就新建环境，不要在原环境里升级。
- 线上的 changelog（docs.scvi-tools.org/en/latest/changelog.html，2026-12-22 用网页摘要工具读过，条目没有逐字核对，也没有存进本地 reference）把上面的改动记在这些版本：1.4.0 去掉 Python 3.10、Jax 改为可选、加入 PyTorch 版 MrVI 和 CYTOVI；1.4.1 加入 MLflow；1.4.2 加入 `differential_abundance`、`mlxSCVI` 和训练配置对象；1.4.3 支持 Python 3.14 和 pandas 3、加入 DIAGVI；1.5.0 去掉 Jax、加入 annbatch 和 rapids-singlecell 的支持、加入 DRVI 和 JointEmbeddingSCVI；1.5.1 加入 VIVS，去掉 `dev`、`docs`、`tests` 等 extras。
