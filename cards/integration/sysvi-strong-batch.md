---
id: sysvi-strong-batch
title: sysVI：批次差别很大时的整合（跨物种、细胞对细胞核、类器官对组织）
category: integration
class: scvi.external.SysVI
zh: 要整合的数据之间批次效应很强（跨物种、跨技术如细胞和细胞核、原代组织和体外模型），普通 scVI 整合不好时用
en: The datasets differ by substantial batch effects - cross-species, cross-technology such as cells and nuclei, primary tissue and in vitro models - and scVI does not integrate them well
input: .X 是按固定总数标准化再 log 变换的数据（不是 count），已取各 system 共有的高变基因；obs 里一列是 system（强批次效应），一列是 system 内部的样本
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid(n_batches=4) 标准化并 log 变换，自己加一列 system（2 类），scvi-tools 1.5.3，每个模型训练 3 轮；登记、训练、损失曲线、取 embedding、UMAP、参考映射（query 是一个新样本）全部跑通；下载胰腺数据和页面的分 system 作图没有运行"
sources:
  - references/tutorials/scrna/sysVI.md
  - references/user-guide/models/sysvi.md
  - references/api/scvi.external.SysVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import matplotlib.pyplot as plt
import scanpy as sc
import scvi
from scvi.external import SysVI

SYSTEM_KEY = "system"     # obs column with the substantial batch effect (species, cells vs nuclei, ...)
SAMPLE_KEY = "batch"      # obs column with the weaker batch effect inside a system (sample)
MAX_EPOCHS = 200
```

```python
# Step: register the data, build and train sysVI
# Input: adata with normalised, log-transformed values in .X; obs[SYSTEM_KEY], obs[SAMPLE_KEY]
# Output: trained model
SysVI.setup_anndata(
    adata=adata,
    batch_key=SYSTEM_KEY,
    categorical_covariate_keys=[SAMPLE_KEY],
)
model = SysVI(adata=adata)
model.train(
    max_epochs=MAX_EPOCHS, check_val_every_n_epoch=1, plan_kwargs={"z_distance_cycle_weight": 5}
)
```

```python
# Step: loss curves, train (blue) against validation (orange)
# Input: trained model
# Output: one panel per loss term
losses = ["reconstruction_loss_train", "kl_local_train", "cycle_loss_train"]
fig, axs = plt.subplots(1, len(losses), figsize=(len(losses) * 3, 2))
for ax, l_train in zip(axs, losses):
    l_val = l_train.replace("_train", "_validation")
    ax.plot(model.trainer.logger.history[l_train], c="tab:blue")
    ax.plot(model.trainer.logger.history[l_val], c="tab:orange", alpha=0.5)
    ax.set_title(l_train.replace("_train", ""))
fig.tight_layout()
```

```python
# Step: integrated embedding in a new AnnData, then UMAP
# Input: trained model
# Output: embed with the embedding in .X and obsm["X_umap"]
embed = model.get_latent_representation(adata=adata)
embed = sc.AnnData(embed, obs=adata.obs)
sc.pp.neighbors(embed, use_rep="X")
sc.tl.umap(embed)
```

```python
# Step: reference mapping - the query may hold new samples, not new systems
# Input: adata_r (reference) and adata_q (query), prepared like adata
# Output: model_q; joint embedding of query and reference
SysVI.setup_anndata(adata=adata_r, batch_key=SYSTEM_KEY, categorical_covariate_keys=[SAMPLE_KEY])
model_r = SysVI(adata=adata_r)
model_r.train(
    max_epochs=MAX_EPOCHS, check_val_every_n_epoch=1, plan_kwargs={"z_distance_cycle_weight": 2}
)
SysVI.prepare_query_anndata(adata_q, model_r)
model_q = SysVI.load_query_data(adata_q, model_r)
model_q.train(
    max_epochs=MAX_EPOCHS, check_val_every_n_epoch=1, plan_kwargs={"z_distance_cycle_weight": 2}
)
embed = model_q.get_latent_representation(adata=adata)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation(adata=adata)` | 整合后的 embedding，细胞数 × 15 | 页面放进新 AnnData 的 `.X`：`sc.AnnData(embed, obs=adata.obs)` |
| `model.trainer.logger.history[key]` | 每轮的 `reconstruction_loss_`、`kl_local_`、`cycle_loss_` 加 `train` / `validation` | 不在 adata 里 |
| `SysVI.load_query_data(adata_q, model_r)` | 用来映射 query 的新模型，参考数据的信息自动从参考模型带过来 | `model_q` |
| `model_q.get_latent_representation(adata=adata)` | query 和参考所有细胞的联合 embedding | 新 AnnData 的 `.X` |

## 要点

- 输入是标准化（每个细胞固定总数）再 log 变换的数据；模型假设特征服从高斯噪声。各 system 的特征要一致。页面建议先取高变基因：论文里在每个 system 内部用样本作 `batch_key` 选高变基因（从所有 system 都有的基因出发），再取各 system 的交集，得到约 2000 个（`tutorials/scrna/sysVI.md`）。
- `batch_key` 放代表强批次效应的那个协变量（论文里叫 system）；较弱的批次效应（system 内部的样本）放 `categorical_covariate_keys` 或连续协变量。有两种 system（如物种和技术）时用它们的组合，选高变基因时也按这个分组（`sysVI.md`）。
- 调强度：增大 cycle-consistency 损失的权重，批次校正更强；减小 KL 权重或 cycle 权重，更保留生物学差异。权重通常在 2 到 10，少数情况到 50 最好。`z_distance_cycle_weight=0` 相当于普通 cVAE（`sysVI.md`）。
- 细胞多时可以减少轮数，看损失曲线确认已经稳定。结果随随机种子变化，建议用几个（例如 3 个）种子各训练一次，选最好的；种子用 `scvi.settings.seed` 在训练前设（`sysVI.md`）。
- 批次效应小时（例如同一个实验室的多个个体）建议用 scVI，它在这种情况下生物学保留略好（`user-guide/models/sysvi.md`）。
- 参考映射时 query 可以有新的附加协变量类别（`categorical_covariate_keys`），不能有新的 system 类别（`sysVI.md`）。
- 附加类别协变量的类别很多时，one-hot 占内存大，建模型时写 `embed_categorical_covariates=True`，它会把包括 `batch_key` 在内的所有类别协变量都做成 embedding（`sysVI.md`）。`train` 禁用了 KL warmup，因为实验显示用 warmup 时整合差（`api/scvi.external.SysVI.md`）。

## 文档没说的

- 页面没有解释 `max_epochs=200`，也没有解释为什么整合用 `z_distance_cycle_weight=5` 而参考映射用 2。
- 页面正文写的是 `embed_cat = True`，代码写的是 `embed_categorical_covariates=True`。1.5.3 只认后者，`SysVI(adata=adata, embed_cat=True)` 报 `TypeError`（实测）。
- 默认 `n_latent=15`、`n_hidden=256`、`n_layers=2`、`dropout_rate=0.1`，先验默认 `"vamp"`、5 个分量（实测，读自 `SysVAE` 的签名；先验的两项也在 `api/scvi.external.SysVI.md`）。
- 把原始 count 当输入时，`setup_anndata` 和建模型都没有任何警告（实测），`.X` 是不是标准化数据要自己确认。
- query 训练之后，参考细胞的 embedding 会变：模拟数据训练 3 轮，训练前差值是 0，训练后最大差值约 0.05，加 `weight_decay=0.0` 仍约 0.05（实测）。这和 scVI 的参考映射（差值为 0）不同，页面没有提到。提醒：参考和 query 一起分析时都用 `model_q` 算出的 embedding，不要和 `model_r` 的混用。
- query 带有新的 system 类别时报 `ValueError: This model does not allow for query having batch categories missing from the reference.`（实测）。
- `model.history` 和页面用的 `model.trainer.logger.history` 键相同（实测）；不写 `check_val_every_n_epoch` 就没有 `_validation` 的键（实测）。
- 页面里的 `embed.obs["system"].map({0: "mouse", 1: "human"})` 只适用于那份数据（system 列是 0 和 1）。
