---
id: joint-embedding-scvi
title: JointEmbeddingSCVI：改善低 UMI 细胞的 embedding
category: other-scrna
class: scvi.external.JointEmbeddingSCVI
zh: 数据里有很大一部分低 UMI 细胞，不想在质控时全部丢掉，同时又有足够多的高 UMI 细胞时用
en: A large fraction of cells have low UMI counts, you do not want to discard them all at QC, and enough high-UMI cells are present
input: 原始整数 count 在 layers["counts"]，obs 里有批次列；教程用全部基因，不选高变基因；先去掉几乎是空的液滴（教程用 20 UMI 作下限）
version: 页面未注明（notebook 输出里打印的是 1.4.3）
tested: "yes | scvi.data.synthetic_iid（800 细胞，200 基因，稀疏矩阵），scvi-tools 1.5.3，max_epochs 改成 3；骨架全部跑通（画图用 Agg 后端），另外跑了教程里作对照的 SCVI 模型。教程的数据下载、binomial thinning 模拟、t-SNE、kNN 标签迁移评估和 rapids_singlecell 的部分没有运行"
sources:
  - references/tutorials/scrna/JointEmbeddingSCVI_tutorial.md
  - references/user-guide/models/jointembeddingscvi.md
  - references/api/scvi.external.JointEmbeddingSCVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # lets the thinning op fall back to CPU on Apple MPS

import scanpy as sc
import scvi

BATCH_KEY = "sample_id"
N_LATENT = 32
MAX_EPOCHS = 25
BATCH_SIZE = 512
LR = 0.004                         # the tutorial notes: scaled to BATCH_SIZE
JE_LATENT_KEY = "X_scVI_JE"
```

```python
# Step: register the data, build and train JointEmbeddingSCVI
# Input: adata with layers["counts"] and obs[BATCH_KEY]
# Output: trained model
scvi.external.JointEmbeddingSCVI.setup_anndata(adata, layer="counts", batch_key=BATCH_KEY)
je_model = scvi.external.JointEmbeddingSCVI(
    adata,
    n_latent=N_LATENT,
    gene_likelihood="nb",
    joint_embedding_weight=100.0,
    use_joint_embedding=True,
)
je_model.train(
    accelerator="auto",
    max_epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    plan_kwargs={"lr": LR},
)
```

```python
# Step: store the latent space, then neighbours and UMAP
# Input: trained model
# Output: obsm[JE_LATENT_KEY], obsm["X_umap"]
adata.obsm[JE_LATENT_KEY] = je_model.get_latent_representation()
sc.pp.neighbors(adata, use_rep=JE_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.3)
sc.pl.umap(adata, color=[BATCH_KEY], frameon=False)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `je_model.get_latent_representation()` | 每个细胞的潜空间坐标，细胞数 × `n_latent` | `adata.obsm["X_scVI_JE"]` |
| `print(je_model)` | 模型参数一览，包括 `joint_embedding_weight`、`lambda_off_diag`、`min_library_size` | 屏幕 |
| `je_model.history["cco_loss_train"]` 等 | 训练曲线，含 cross-correlation 损失的各项 | 不在 adata 里 |
| `scvi.model.SCVI(adata, n_latent=N_LATENT, gene_likelihood="nb")` | 教程里用同样的训练参数训练的对照模型 | `adata.obsm["X_scVI"]` |

## 要点

- 背景：低 UMI 细胞的标准 SCVI 表示几乎不带生物学信号，通常在质控时丢掉；样本本身有问题、低 UMI 细胞占很大比例时，丢掉它们会损失大量数据（`tutorials/scrna/JointEmbeddingSCVI_tutorial.md`）。
- 做法：训练时把每个细胞再做一次 binomial thinning 得到更低深度的版本，两个版本都过 encoder，用 cross-correlation 损失（Barlow Twins / VICReg 一类）把稀疏版本的 embedding 拉向原始版本（`JointEmbeddingSCVI_tutorial.md`）。稀疏后的目标文库大小在 `min_library_size` 和观测文库大小之间按对数均匀抽取（`api/scvi.external.JointEmbeddingSCVI.md`）。
- 局限：干净的高质量数据永远是更好的选择；所有细胞 UMI 都极低时效果不好，必须有高 UMI 细胞可以拿来下采样作例子；细胞数多时效果更好（`JointEmbeddingSCVI_tutorial.md`）。
- 接口和 `SCVI` 相同，只多了 `joint_embedding_weight`：默认 100 是合适的起点；低深度细胞仍然塌成一团就试 1000，太强就试 10。`min_library_size`（默认 10）调了影响不大（`JointEmbeddingSCVI_tutorial.md`）。
- 教程训练对照的 SCVI 时说明沿用原论文的超参数：32 维潜空间、负二项似然、25 轮；JointEmbeddingSCVI 用的是同一组数值（`JointEmbeddingSCVI_tutorial.md`）。
- 即使质控放得很宽，也要去掉几乎是空的液滴：它们对任何模型都没有可用信号，而且 0 count 的细胞没有定义 log 深度（`JointEmbeddingSCVI_tutorial.md` 的代码注释）。
- embedding 仍然会随 UMI 深度变化，只是比标准 SCVI 混合得更好。教程里把高 UMI 细胞的标签用 15 近邻迁移到 <1000 UMI 的细胞：balanced accuracy 从 43.0% 到 50.5%，总体准确率从 71.6% 到 73.9%（`JointEmbeddingSCVI_tutorial.md`）。

## 文档没说的

- 这个模型的用户指南页面还是空的（标着 “under construction”，优点和局限都是 “...”），可用的说明只有教程和 API 文档字符串。
- reference 文件开头没有记录最后运行的版本；notebook 自己打印的是 scvi-tools 1.4.3。这里用 1.5.3 运行通过（实测）。
- 教程只说 `LR = 0.004` 是 “Scaled to BATCH_SIZE”，没有说怎么换算；`BATCH_SIZE = 512` 也没有给理由。
- 教程用 `rapids_singlecell`（需要 GPU）算近邻和 UMAP，这个环境没有装；骨架改用 `sc.pp.neighbors`、`sc.tl.umap`。
- `model.history` 里有 `cco_loss_train`、`cco_invariance_train`、`cco_redundancy_train`、`variance_loss_train`；默认不记录验证集指标（实测）。
- 这台 Mac 上 `accelerator="auto"` 实际用 CPU；改成 `accelerator="mps"` 也能训练，设不设 `PYTORCH_ENABLE_MPS_FALLBACK` 都没有报错（实测，1.5.3，合成数据）。
- API 里还有教程没用到的参数：`use_joint_embedding=False` 时按标准 SCVI 训练；`reconstruction_weight=0.0` 是只用 CCO 损失的纯自监督训练；`variance_weight` 设成正数用来防止维度塌缩（`api/scvi.external.JointEmbeddingSCVI.md`）。
- 提醒：这个模型在 `scvi.external` 里，引用的文献是 2026 年的预印本；用于正式分析前先和标准 SCVI 的结果对照。
