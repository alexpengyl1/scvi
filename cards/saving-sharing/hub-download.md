---
id: hub-download
title: scvi-hub：从 Hugging Face 下载预训练模型
category: saving-sharing
class: scvi.hub.HubModel
zh: 想直接用别人在 Hugging Face 上发布的 scvi-tools 预训练模型（例如公开图谱的模型），不自己从头训练
en: To use a pretrained scvi-tools model that someone published on Hugging Face (for example an atlas model) instead of training from scratch
input: Hugging Face 上的 repo 名；要能联网，并装了 scvi-tools[hub]
version: 1.5.2
tested: "no | 这个环境没有装 huggingface_hub，下载需要联网，按要求没有安装也没有下载模型；只确认了 from scvi.hub import HubModel 能导入"
sources:
  - references/tutorials/hub/scvi_hub_intro_and_download.md
  - references/api/scvi.hub.HubModel.md
  - references/project/installation.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
from scvi.hub import HubModel

REPO_NAME = "scvi-tools/test-scvi"   # Hugging Face repo id; this one is the tutorial's demo model
CACHE_DIR = "hub_cache"              # where the downloaded files are kept
REVISION = "main"                    # branch, tag or full commit hash
```

```python
# Step: download the model repository
# Input: REPO_NAME on the Hugging Face Model Hub
# Output: hmo, a HubModel; model and data are not loaded into memory yet
hmo = HubModel.pull_from_huggingface_hub(
    repo_name=REPO_NAME,
    cache_dir=CACHE_DIR,
    revision=REVISION,
)
```

```python
# Step: load the model and the data stored with it
# Input: hmo
# Output: model (a trained scvi-tools model) and adata (None when the repo holds no data)
model = hmo.model
adata = hmo.adata
```

```python
# Step: (alternative) load the model with another dataset instead
# Input: hmo, my_adata organised like the training data
# Output: model bound to my_adata
hmo.load_model(adata=my_adata)
model = hmo.model
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `HubModel.pull_from_huggingface_hub(...)` | `HubModel` 对象；文件下载到缓存 | `hmo.local_dir`（由 `cache_dir` 决定） |
| 打印 `hmo` | 元数据和 model card，以及模型、数据是否已读进内存 | 屏幕 |
| `hmo.model` | 训练好的模型，第一次访问时才读进内存，同时会读数据 | 变量 |
| `hmo.adata` | repo 里随模型保存的数据（完整的或 minified 的）；没有就是 `None` | 变量 |
| `hmo.large_training_adata` | 按元数据里的链接下载的完整训练数据；没有链接就是 `None` | 变量 |
| `hmo.load_model(adata=...)` | 用自己给的数据读模型 | 之后从 `hmo.model` 取 |

## 要点

- scvi-hub 有两层意思：`scvi.hub` 这个子模块，以及 Hugging Face Model Hub 上的 scvi-tools 预训练模型集合，可以在 `https://huggingface.co/models?filter=scvi-tools` 浏览（`tutorials/hub/scvi_hub_intro_and_download.md`）。
- 模型和数据是延迟读取的：`pull_from_huggingface_hub` 之后都还没进内存，访问 `hmo.model`、`hmo.adata` 时才读；大数据的下载也推迟到需要时（`scvi_hub_intro_and_download.md`）。
- 建议每次都给 `revision`：repo 里的文件可能被维护者更新，不指定就可能拿到和预期不同的版本（`scvi_hub_intro_and_download.md` 的 Important）。
- 数据有三种情况：（1）repo 里有完整训练数据，`hmo.model` 用它读模型；（2）repo 里是 minified 数据，`hmo.model` 和 `hmo.adata` 用 minified 数据，`hmo.large_training_adata` 在有链接时下载完整数据；（3）repo 里只有模型，`hmo.model` 会先下载链接里的完整数据，`hmo.adata` 是 `None`（`scvi_hub_intro_and_download.md`）。
- 可以换用自己的数据：调用 `HubModel.load_model` 并给 `adata`，规则和普通 scvi-tools 一样，数据会对照训练数据做检查（`scvi_hub_intro_and_download.md` 的 Note）。
- repo 里的 `_scvi_required_metadata.json` 是读模型必需的，不要改动或删除；它记录了 `training_data_url` 等信息（`scvi_hub_intro_and_download.md`）。
- 下载之后和自己训练的模型用法一样，可以取潜空间、做差异表达，部分模型可以在自己的数据上微调（`scvi_hub_intro_and_download.md`）。`pull_anndata` 默认 `True`，文件不存在时不报错；另有 `pull_from_s3` 从 S3 下载（`api/scvi.hub.HubModel.md`）。

## 文档没说的

- 这张卡的代码在这台电脑上没有运行过。需要 `huggingface_hub`，安装方式是可选依赖 `hub`：`pip install scvi-tools[hub]`（`project/installation.md`）。
- 页面没有列出有哪些模型可用，也没有说怎样判断一个模型的基因、`obs` 列和自己的数据是否匹配；教程里其他例子是下载后用 `model.view_anndata_setup()` 查看（见 `query-hlca` 这张卡）。
- 教程输出里有一条 `You are sending unauthenticated requests to the HF Hub`，提示设置 `HF_TOKEN` 可以提高限速；公开模型不设也能下载（来自教程输出，未实测）。
- `hmo.model` 在情况（3）下会自动下载完整训练数据，页面没有说下载前会不会提示大小。
- 提醒：下载的文件写在 `CACHE_DIR`，大模型（如 `tahoe100m-hub-model` 卡）占用很大，位置要选在空间够的盘上。
