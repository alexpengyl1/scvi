---
id: scbasset
title: scBasset：从 peak 的 DNA 序列学 scATAC-seq 的细胞表示和 TF 活性
category: atac-methylation-cytometry
class: scvi.external.SCBASSET
zh: scATAC-seq 想用每个 peak 的 DNA 序列来学细胞表示（可以同时去批次），并按 motif 给每个细胞算转录因子活性
en: You want scATAC-seq cell embeddings learned from the DNA sequence of each peak (optionally batch corrected) and a per-cell transcription factor activity score from motifs
input: AnnData，细胞 × 区域，var 里有 chr、start、end 三列；要能取到对应基因组的序列；多样本整合时 obs 里有批次列
version: 1.4.2
tested: "yes | 模型部分跑通：自己造的 400 细胞 × 300 区域矩阵，dna_code 用随机整数编码（1344 列）代替，scvi-tools 1.5.3，训练 2 轮，骨架第 3、4、5 块原样运行；第 2 块 add_dna_sequence（要 genomepy 和下载基因组）和第 6 块 get_tf_activity（要下载 motif 库）没有运行"
sources:
  - references/tutorials/atac/scbasset.md
  - references/tutorials/atac/scbasset_batch.md
  - references/user-guide/models/scbasset.md
  - references/api/scvi.external.SCBASSET.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

BATCH_KEY = "batch"        # obs column; used only by the batch-correction variant
GENOME = "GRCh38"          # genome of the peak coordinates (the tutorials use GRCh38 and hg19)
GENOME_DIR = "data"
LATENT_KEY = "X_scbasset"
```

```python
# Step: keep peaks seen in at least 5% of cells, add the DNA sequence of every peak
# Input: adata (cells x peaks) with var columns chr, start, end
# Output: adata.varm["dna_sequence"], adata.varm["dna_code"]
min_cells = int(adata.shape[0] * 0.05)
sc.pp.filter_genes(adata, min_cells=min_cells)
scvi.data.add_dna_sequence(
    adata, genome_name=GENOME, genome_dir=GENOME_DIR,
    chr_var_key="chr", start_var_key="start", end_var_key="end",
)
```

```python
# Step: transpose to regions x cells, binarise, register, build and train scBasset
# Input: adata with varm["dna_code"]
# Output: trained model bas
bdata = adata.transpose()
bdata.layers["binary"] = (bdata.X.copy() > 0).astype(float)
scvi.external.SCBASSET.setup_anndata(bdata, layer="binary", dna_code_key="dna_code")
bas = scvi.external.SCBASSET(bdata)
bas.train(max_epochs=150, precision=16)
```

```python
# Step: (variant) the same with batch correction across samples
# Input: bdata as above; BATCH_KEY is read from bdata.var
# Output: trained model with a batch embedding
scvi.external.SCBASSET.setup_anndata(
    bdata, layer="binary", dna_code_key="dna_code", batch_key=BATCH_KEY
)
model = scvi.external.SCBASSET(bdata, l2_reg_cell_embedding=1e-8)
model.train(max_epochs=150)
```

```python
# Step: cell embedding, neighbours, UMAP and clusters
# Input: trained model (bas or model)
# Output: obsm["X_scbasset"], obsm["X_umap"], obs["leiden_scbasset"]
adata.obsm[LATENT_KEY] = bas.get_latent_representation()
sc.pp.neighbors(adata, use_rep=LATENT_KEY)
sc.tl.umap(adata)
sc.tl.leiden(adata, key_added="leiden_scbasset")
```

```python
# Step: transcription factor activity by motif injection
# Input: trained model; the human motif library is downloaded into motif_dir
# Output: one obs column per transcription factor
tfs = ["PAX5", "TCF7", "RXRA"]
for tf in tfs:
    adata.obs[f"bas_{tf}"] = bas.get_tf_activity(tf=tf, motif_dir="data/motifs")
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `scvi.data.add_dna_sequence(adata, ...)` | 每个 peak 的序列（碱基）和整数编码 | `adata.varm["dna_sequence"]`、`adata.varm["dna_code"]` |
| `bas.get_latent_representation()` | 细胞数 × 32 的细胞表示（`n_bottleneck_layer` 默认 32） | `adata.obsm["X_scbasset"]` |
| `bas.get_cell_bias()` | 每个细胞的偏置项；教程拿它和 log10 总 count 画散点图 | 变量 |
| `bas.get_tf_activity(tf=..., motif_dir=...)` | 每个细胞对这个转录因子的活性分数 | `adata.obs["bas_<TF>"]` |
| `bas.history_["auroc_train"]`、`["auroc_validation"]`、`["train_loss"]`、`["validation_loss"]` | 训练曲线，注意属性名是 `history_` | 不在 adata 里 |

## 要点

- scvi-tools 里的 SCBASSET 还在开发中，当前版本不一定能完全复现原始实现的结果（两篇教程和 `user-guide/models/scbasset.md` 的 Warning）。
- scBasset 的 mini-batch 是按区域取的，所以登记前要把数据转置成 区域 × 细胞；模型要二值的可及性，所以另建一个 `binary` 层（`tutorials/atac/scbasset_batch.md`）。
- `scvi.data.add_dna_sequence` 按 `chr`、`start`、`end` 取序列，写进 `varm` 的 `dna_sequence` 和 `dna_code`；转置后它们在 `bdata.obsm` 里。序列长度固定为 1344 bp。第一篇教程取序列前先去掉了不以 `chr` 开头的区域（`scbasset_batch.md`、`tutorials/atac/scbasset.md`、`user-guide/models/scbasset.md`）。
- 多样本整合：`setup_anndata` 加 `batch_key`（转置后从 `bdata.var` 读），建模型时加 `l2_reg_cell_embedding`；页面说这个非默认参数是为帮助 scATAC 数据整合而设的（`scbasset_batch.md`、`user-guide/models/scbasset.md`）。
- `max_epochs` 默认 1000，实际会早停；`precision=16` 是 16 位精度，页面说省内存而不损失效果（`scbasset.md` 的 Note）。
- TF 活性的算法：比较“随机打乱的序列里插入已知 motif”和“只有打乱的序列”的预测可及性，差值作为每个细胞里该转录因子的活性；默认提供 scBasset 论文用的人类 motif 库，下载到本地目录（`scbasset.md`）。
- 局限：只接受二值数据和固定长度的序列；不能做迁移学习；内置 motif 库只有人类的；它不是 VAE，而是从序列预测可及性的神经网络（`user-guide/models/scbasset.md`）。

## 文档没说的

- 两篇教程都没有解释 `max_epochs=150`；批次校正那篇没有用 `precision=16`，也没有说明原因；`l2_reg_cell_embedding=1e-8` 这个数值没有解释。
- 第 2 块和第 6 块没有运行。`add_dna_sequence` 内部用 genomepy 下载并读取基因组（读 1.5.3 源码），这个环境没有 genomepy；`get_tf_activity` 要下载 motif 库。
- 用随机整数编码代替 `dna_code` 时，登记、建模型、`train(max_epochs=..., precision=16)`、带 `batch_key` 的变体、`get_latent_representation`、`get_cell_bias` 都能运行；`batch_key` 确实从转置后的 `bdata.var`（也就是原来的 `adata.obs`）读取（实测）。
- 批次校正那篇的正文说算的是 TSNE，代码是 `sc.tl.umap(adata, min_dist=1.0)`。
- 这两篇教程最后运行的版本是 1.4.2。
- 提醒：10x multiome 数据的 ATAC 模态没有现成的 `chr`、`start`、`end` 列，第一篇教程是从 `var["gene_ids"]`（形如 `chr1:100-200`）拆出来的。
- 提醒：第 4 块是第 3 块的替代写法，二选一；用第 4 块时，后面的 `bas` 换成 `model`。
