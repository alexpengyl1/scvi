---
id: multi-gpu
title: 多块 GPU 训练（DDP）
category: training
class: scvi.model.SCVI
zh: 服务器上有多块 NVIDIA GPU，数据大，想用多块 GPU 一起训练来缩短时间
en: On a server with several NVIDIA GPUs and a large dataset, to train on all GPUs at once and shorten training time
input: 已经 setup_anndata 的 adata；机器有多块 NVIDIA GPU 并装了 scvi-tools[cuda]
version: 1.5.2
tested: "no | 需要多块 NVIDIA GPU（CUDA + DDP），这台 Mac 没有；原样运行报 ValueError，DDP 不支持 MPS。只在单设备 CPU 上确认了 datasplitter_kwargs 这两个参数被接受（synthetic_iid，2 轮）"
sources:
  - references/tutorials/use_cases/multiGPU.md
  - references/user-guide/use-cases/multi_gpu_training.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scvi
from scvi.model import SCVI

# in a script or on the command line; in a notebook use "ddp_notebook_find_unused_parameters_true"
STRATEGY = "ddp_find_unused_parameters_true"
MODEL_DIR = "scvi_model"
```

```python
# Step: build the model and the data splitter options
# Input: adata registered with SCVI.setup_anndata
# Output: model, datasplitter_kwargs
model = SCVI(adata)
datasplitter_kwargs = {}
datasplitter_kwargs["drop_dataset_tail"] = True
datasplitter_kwargs["drop_last"] = False
```

```python
# Step: train on all available GPUs
# Input: model, datasplitter_kwargs
# Output: trained model
model.train(
    max_epochs=100,
    check_val_every_n_epoch=1,
    accelerator="gpu",
    devices=-1,
    datasplitter_kwargs=datasplitter_kwargs,
    strategy=STRATEGY,
)
```

```python
# Step: save the model so that later steps can run in another session
# Input: trained model
# Output: MODEL_DIR/model.pt
model.save(MODEL_DIR, overwrite=True)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.train(..., accelerator="gpu", devices=-1, strategy=...)` | 用全部 GPU 训练好的模型 | 模型对象 |
| `model.is_trained` | 是否训练完成（教程用 `assert` 检查） | 布尔值 |
| `model.get_latent_representation()` | 潜空间，用法和单 GPU 训练的模型相同 | `adata.obsm["X_scVI"]` |
| `model.save(MODEL_DIR, overwrite=True)` / `scvi.model.SCVI.load(MODEL_DIR, adata=adata)` | 保存和读回 | `MODEL_DIR/model.pt` |

## 要点

- 1.3.0 起支持多 GPU 训练，只支持 NVIDIA GPU、CUDA 后端的 DDP；安装用 `pip install scvi-tools[cuda]`（`user-guide/use-cases/multi_gpu_training.md`）。
- 目前支持的模型：`SCVI`、`SCANVI`、`CondSCVI`、`LinearSCVI`、`TOTALVI`、`MULTIVI`、`PEAKVI`（`multi_gpu_training.md`）。
- `strategy` 取决于运行方式：脚本或命令行用 `"ddp_find_unused_parameters_true"`，Jupyter、Colab 等交互环境用 `"ddp_notebook_find_unused_parameters_true"`；`devices=-1` 表示用全部 GPU（`multi_gpu_training.md`）。
- 交互环境里每个会话只能用多 GPU 训练一个模型。所以不能在同一个 notebook 里先多 GPU 训练 SCVI 再接着训练 SCANVI，要在一个会话里训练并保存 SCVI，到另一个会话里读回来再训练。这是 Lightning 的限制（`multi_gpu_training.md`）。
- 用 DDP 时不能早停，scvi-tools 会自动把早停关掉（教程输出里有 `early_stopping was automatically disabled due to the use of DDP`）；totalVI 等默认开早停的模型也是如此。原因是验证只应在一个设备上跑（`multi_gpu_training.md`、`tutorials/use_cases/multiGPU.md`）。
- 数据大时才有明显好处；数据小时多 GPU 有额外开销，没有多少优势（`multi_gpu_training.md`）。教程里单 GPU 训练 18,641 个细胞 100 轮用了 62.12 秒（`multiGPU.md` 的注释）。

## 文档没说的

- 教程没有解释 `datasplitter_kwargs` 里 `drop_dataset_tail=True`、`drop_last=False` 的作用和理由。
- 教程写多 GPU 比单 GPU 快，但页面上没有留下多 GPU 那次的耗时数字。
- 这台 Apple silicon Mac 上原样运行第三块会报 `ValueError: ... strategies from the DDP family are not supported on the MPS accelerator`（实测）。这张卡只适用于有 NVIDIA GPU 的服务器。
- 两个 `datasplitter_kwargs` 参数在单设备训练时也被接受，不报错（实测，CPU）。
- 提醒：`devices=-1` 会占用机器上所有 GPU；共用服务器上想只用其中几块时，`devices` 可以给设备编号的列表（`api/scvi.model.SCVI.md` 的 `devices` 说明），这种写法没有测过。
