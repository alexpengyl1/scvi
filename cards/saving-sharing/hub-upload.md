---
id: hub-upload
title: scvi-hub：把模型上传到 Hugging Face
category: saving-sharing
class: scvi.hub.HubModel
zh: 想把训练好的模型发布到 Hugging Face 供别人下载；注意默认会连同数据一起上传
en: To publish a trained model on Hugging Face for others to download; note that the data is uploaded with it by default
input: 保存好的模型文件夹（通常用 save_anndata=True 保存）；Hugging Face 账号和有写权限的 token；装了 scvi-tools[hub]
version: 1.5.2
tested: "no | 这个环境没有装 huggingface_hub，上传还需要账号和 token，而且是对外发布；只用 synthetic_iid 跑了保存模型和 HubMetadata.from_dir（1.5.3），HubModelCardHelper.from_dir 因缺 huggingface_hub 报 ModuleNotFoundError，上传没有运行"
sources:
  - references/tutorials/hub/scvi_hub_upload_and_large_files.md
  - references/api/scvi.hub.HubModel.md
  - references/api/scvi.hub.HubMetadata.md
  - references/api/scvi.hub.HubModelCardHelper.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import anndata
import scvi
from scvi.hub import HubMetadata, HubModel, HubModelCardHelper

MODEL_DIR = "scvi_hub_upload"          # local folder; its content is what gets uploaded
REPO_NAME = "my-user/my-model"         # Hugging Face repo id
REPO_TOKEN = "hf_token.txt"            # token with write permission, or the path of a file holding it
LICENSE = "cc-by-4.0"
MODALITIES = ["rna", "protein"]
DESCRIPTION = "This is a demo model used during upload demo."
REFERENCES = "None."
```

```python
# Step: save the model and its data into the folder to upload
# Input: trained model
# Output: MODEL_DIR/model.pt and MODEL_DIR/adata.h5ad
model.save(MODEL_DIR, save_anndata=True, overwrite=True)
```

```python
# Step: build the required metadata and the model card from the folder
# Input: MODEL_DIR
# Output: hm (HubMetadata) and hmch (HubModelCardHelper)
hm = HubMetadata.from_dir(MODEL_DIR, anndata_version=anndata.__version__)
hmch = HubModelCardHelper.from_dir(
    MODEL_DIR,
    license_info=LICENSE,
    anndata_version=anndata.__version__,
    data_modalities=MODALITIES,
    data_is_annotated=False,
    description=DESCRIPTION,
    references=REFERENCES,
)
print(hmch.model_card.content)
```

```python
# Step: create the HubModel and upload it (this publishes; check MODEL_DIR first)
# Input: hm, hmch, a Hugging Face token with write permission
# Output: model, model card, metadata and, by default, the adata on the Hugging Face repo
hmo = HubModel(MODEL_DIR, metadata=hm, model_card=hmch)
# push_anndata=True is the default: adata.h5ad is uploaded too; pass push_anndata=False to keep it local
hmo.push_to_huggingface_hub(
    repo_name=REPO_NAME, repo_token=REPO_TOKEN, repo_create=True
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `HubMetadata.from_dir(MODEL_DIR, anndata_version=...)` | 必需的元数据：scvi 和 anndata 版本、模型类名、`training_data_url` | repo 里的 `_scvi_required_metadata.json` |
| `HubModelCardHelper.from_dir(MODEL_DIR, ...)` | 按 scvi-tools 模板生成的 model card | `hmch.model_card`，上传后是 repo 的 README |
| `hmch.model_card.save("local/my_model_card.md")` | 把 model card 存成文件，手工改完后把路径传给 `HubModel` | 本地 markdown 文件 |
| `HubModel(MODEL_DIR, metadata=hm, model_card=hmch)` | 待上传的 hub 模型对象 | 变量 `hmo` |
| `hmo.push_to_huggingface_hub(...)` | 上传模型、model card、元数据和数据 | Hugging Face 上的 `REPO_NAME` |
| `hmo.push_to_s3(s3_bucket, s3_path)` | 上传到 S3，同样默认 `push_anndata=True` | S3 路径 |

## 要点

- **`push_anndata=True` 是默认值**：不关掉的话，`MODEL_DIR` 里的 adata 会和模型一起上传。说明里写的是“数据、model card 和元数据都上传到给定的 repo”（`api/scvi.hub.HubModel.md`）。来自病人的数据在上传前必须先确认能否公开；只传模型就加 `push_anndata=False`。
- `repo_token` 必须有写权限，可以直接给字符串，也可以给存着 token 的文件的完整路径；`repo_create=True` 表示让 scvi-tools 建 repo，repo 已经存在或想自己建时设为 `False`（`tutorials/hub/scvi_hub_upload_and_large_files.md`）。
- 元数据可以是 `HubMetadata` 对象或 JSON 文件路径；model card 可以是 `HubModelCardHelper`、Hugging Face 的 `ModelCard` 或 markdown 文件路径（`scvi_hub_upload_and_large_files.md`）。
- 数据文件达到 5 GB 就不能放在 repo 里，要存到别处并把链接登记为 `training_data_url`，需要时 scvi-tools 按这个链接下载。教程列了四种情况，归纳起来：小于 5 GB 且未 minify，模型和数据一起传；已 minify（不论原数据多大），模型和 minified 数据一起传，可另附完整数据的链接；不小于 5 GB 且未 minify，只传模型，要用训练数据就必须给链接（`scvi_hub_upload_and_large_files.md`）。
- 强烈建议能 minify 就先 minify，见 `minification` 这张卡（`scvi_hub_upload_and_large_files.md`）。
- scvi-hub 的惯例是提供训练数据（完整或 minified），让别人能复现；也可以在保存前把 `model.adata` 换成别的数据（`scvi_hub_upload_and_large_files.md` 的 Note）。
- 建议在 model card 里附上模型评估结果（`scvi_hub_upload_and_large_files.md`）；`HubModelCardHelper.from_dir` 有 `metrics_report` 参数（`api/scvi.hub.HubModelCardHelper.md`），报告的生成见 `model-criticism` 这张卡。

## 文档没说的

- 这张卡的上传步骤没有运行过，原因见 `tested`。保存模型和 `HubMetadata.from_dir` 在 1.5.3 上跑通（模型文件夹里没有 adata 时 `HubMetadata.from_dir` 也能运行）；`HubModelCardHelper.from_dir` 需要 `huggingface_hub`（实测）。
- 读 1.5.3 源码（未运行）：上传用的是 `upload_folder(folder_path=local_dir)`，也就是 `MODEL_DIR` 里的所有文件都会上传；`push_anndata=False` 只是跳过 `*.h5ad` 和 `*.h5mu`。文件夹里的其他文件（例如 `metrics.json` 或自己放进去的表格）照样上传。
- 读 1.5.3 源码（未运行）：上传后还会按模型类把 repo 加进 scvi-tools 在 Hugging Face 上的 collection。
- 教程没有说 `repo_create=True` 建出来的 repo 是公开还是私有。`repo_create_kwargs` 会传给 `huggingface_hub` 的 `create_repo`（`api/scvi.hub.HubModel.md`），私有 repo 要在这里设置，具体写法没有测过。
- 教程里的 `license_info="cc-by-4.0"`、`data_modalities=["rna", "protein"]`、`data_is_annotated=False` 是演示模型的取值，要按自己的模型改；页面没有说 license 该怎么选。
- 提醒：minified 的 adata 虽然没有 count，`obs` 里的样本、病人、临床信息都还在，同样属于要确认的内容。
- 提醒：上传就是对外发布，删除之后也可能已被缓存或下载。执行最后一块之前先看一遍 `MODEL_DIR` 里有什么，并且不要把 token 写进代码或提交到仓库。
