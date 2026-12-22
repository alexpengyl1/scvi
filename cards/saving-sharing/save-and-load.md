---
id: save-and-load
title: 保存和读回模型
category: saving-sharing
class: scvi.model.SCVI
zh: 模型训练完要存到硬盘，之后在新的会话里读回来继续取结果、做参考映射或用来初始化 scANVI
en: To save a trained model to disk and load it back in a later session for outputs, reference mapping or initialising scANVI
input: 训练好的模型；读回时需要和训练数据组织方式相同的 adata（除非数据随模型一起保存了）
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3，训练 3 轮，骨架四块全部跑通；另外试了 overwrite 缺省、不给 adata 读回、adata=False、基因数不一致、prefix、accelerator=cpu"
sources:
  - references/user-guide/use-cases/saving_and_loading_models.md
  - references/tutorials/quick_start/api_overview.md
  - references/tutorials/use_cases/minification.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scvi

MODEL_DIR = "scvi_model"     # a folder; the weights go to MODEL_DIR/model.pt
```

```python
# Step: save the model
# Input: trained model
# Output: MODEL_DIR/model.pt
model.save(MODEL_DIR, overwrite=True)
```

```python
# Step: load the model with its data
# Input: MODEL_DIR, adata organised like the training data
# Output: model ready for the get_... methods
model = scvi.model.SCVI.load(MODEL_DIR, adata=adata)
```

```python
# Step: (alternative) save the data inside the model folder, then load without passing adata
# Input: trained model
# Output: MODEL_DIR/model.pt and MODEL_DIR/adata.h5ad; the data is in model.adata after loading
model.save(MODEL_DIR, save_anndata=True, overwrite=True)
model = scvi.model.SCVI.load(MODEL_DIR)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.save(MODEL_DIR, overwrite=True)` | 网络权重和初始化模型用的参数 | `MODEL_DIR/model.pt` |
| `model.save(MODEL_DIR, save_anndata=True, overwrite=True)` | 同上，再加上模型的 adata | `MODEL_DIR/adata.h5ad` |
| `scvi.model.SCVI.load(MODEL_DIR, adata=adata)` | 读回的模型，绑定到给定的 adata | 变量 `model` |
| `scvi.model.SCVI.load(MODEL_DIR)` | 读回的模型，用文件夹里保存的 adata | `model.adata` |
| `scvi.model.SCVI.load_registry(MODEL_DIR)` | 随模型保存的 registry（setup_anndata 的登记信息） | 返回 dict |

## 要点

- 保存的内容是网络权重和初始化模型用的参数（`tutorials/quick_start/api_overview.md`）；加 `save_anndata=True` 才会把数据一起存（`api/scvi.model.SCVI.md`）。
- `overwrite` 默认 `False`，文件夹已存在就报错（`api/scvi.model.SCVI.md`）。
- 读回时给的 adata 要和训练数据的组织方式相同，不需要再跑 `setup_anndata`，它会对照保存的登记信息做检查；`adata=None` 时找随模型保存的 adata；`adata=False` 时不带数据读回（`api/scvi.model.SCVI.md`）。
- `load` 可以用 `accelerator`、`device` 指定读到哪个设备；`save` 和 `load` 都有 `prefix`，用来给文件名加前缀（`api/scvi.model.SCVI.md`）。
- 常见用途：上传或下载 scvi-hub 的模型（常先做 minification）；保存参考模型供 scArches 映射；用保存的 SCVI 权重初始化 SCANVI（`user-guide/use-cases/saving_and_loading_models.md`）。
- `save` 的说明写着：不保存优化器状态和训练历史；模型文件不保证能跨版本保存和读取（`api/scvi.model.SCVI.md`）。
- 0.15.0 之前保存的旧格式用 `convert_legacy_save` 转换（`api/scvi.model.SCVI.md`）。

## 文档没说的

- 1.5.3 里读回的模型带着 `model.history` 和 `train_indices`、`validation_indices`，`model.pt` 的 `attr_dict` 里有 `history_`（实测）。这和 `save` 说明里“不保存训练历史”不一致。
- 用户指南的例子写 `model.save("my_model.pt")`，实际得到的是一个名叫 `my_model.pt` 的文件夹，里面才是 `model.pt`（实测）。
- 保存时没有带数据、读回时也不给 adata：`SCVI.load(MODEL_DIR)` 不报错，得到 `model.adata` 为 `None` 的模型；这时 `model.get_latent_representation()` 报 `AttributeError`，要写成 `model.get_latent_representation(adata)`（实测）。
- 给的 adata 基因数和训练时不同，报 `ValueError: Number of vars in adata_target not the same as source`。基因数相同但顺序被打乱或名字不同时不报错，只有一条 `UserWarning: var_names for the loaded model does not match those used to train the model`，模型照样读回（实测）；这条警告要当作错误对待。
- `prefix="v1_"` 存成 `v1_model.pt`，读回时要给同一个 `prefix`（实测）。
- “不保证跨版本”那句话原文还写着“直到 1.0 版”，而现在已经是 1.5，页面没有更新这句话；跨版本能否读回没有测过。
- 提醒：默认不保存数据。模型文件夹之外要另存一份 adata（例如 `adata.write_h5ad(...)`），并且保持基因的集合和顺序不变。
