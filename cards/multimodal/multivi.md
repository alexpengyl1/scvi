---
id: multivi
title: MultiVI：multiome 与单模态 RNA、ATAC 一起整合
category: multimodal
class: scvi.model.MULTIVI
zh: 有配对的 RNA + ATAC（multiome）数据，还想把只有 RNA 或只有 ATAC 的数据并进同一个潜空间，并给单模态细胞补出另一个模态
en: You have paired RNA + ATAC (multiome) data and want to bring RNA-only or ATAC-only datasets into the same latent space and impute the missing modality
input: MuData，RNA 和 ATAC 各一个模态、细胞对齐，count 在各自的 .X；所有数据集用同一套基因和同一套 peaks，特征顺序是基因在前、区域在后
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid(return_mudata=True)，前 1/3 细胞的 ATAC 和后 1/3 细胞的 RNA 整行填 0 来代表单模态，scvi-tools 1.5.3，训练 2 轮，骨架五块原样跑通（只换了模态名和分组名）；教程的数据下载和 muon 读文件没有运行"
sources:
  - references/tutorials/multimodal/MultiVI_tutorial.md
  - references/tutorials/use_cases/preprocessing.md
  - references/user-guide/models/multivi.md
  - references/api/scvi.model.MULTIVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

RNA_MOD = "rna_subset"       # modality with gene counts in .X
ATAC_MOD = "atac_subset"     # modality with peak counts in .X
GROUP_KEY = "modality"       # mdata.obs column compared in differential accessibility
GROUP_1 = "accessibility"
MODEL_DIR = "multivi_model"
MULTIVI_LATENT_KEY = "X_multivi"
```

```python
# Step: register the MuData and build MultiVI
# Input: mdata with shared genes and shared peaks across datasets
# Output: untrained model
scvi.model.MULTIVI.setup_mudata(
    mdata,
    modalities={
        "rna_layer": RNA_MOD,
        "atac_layer": ATAC_MOD,
    },
)
model = scvi.model.MULTIVI(
    mdata,
    n_genes=len(mdata.mod[RNA_MOD].var),
    n_regions=len(mdata.mod[ATAC_MOD].var),
)
```

```python
# Step: convert sparse matrices to CSR, train, save, load
# Input: untrained model
# Output: trained model, saved in MODEL_DIR
mdata.mod[RNA_MOD].X = mdata.mod[RNA_MOD].X.tocsr()
mdata.mod[ATAC_MOD].X = mdata.mod[ATAC_MOD].X.tocsr()
mdata.update()
model.train()
model.save(MODEL_DIR, overwrite=True)
model = scvi.model.MULTIVI.load(MODEL_DIR, adata=mdata)
```

```python
# Step: joint latent space, neighbours and UMAP
# Input: trained model
# Output: mdata.obsm["X_multivi"], mdata.obsm["X_umap"]
mdata.obsm[MULTIVI_LATENT_KEY] = model.get_latent_representation()
sc.pp.neighbors(mdata, use_rep=MULTIVI_LATENT_KEY)
sc.tl.umap(mdata, min_dist=0.2)
```

```python
# Step: impute both modalities for every cell, then differential accessibility
# Input: trained model, mdata.obs[GROUP_KEY]
# Output: two DataFrames (cells x genes, cells x regions) and a table of regions
imputed_expression = model.get_normalized_expression()
imputed_accessibility = model.get_normalized_accessibility()
da = model.differential_accessibility(groupby=GROUP_KEY, group1=GROUP_1).sort_values("prob_da")
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 所有细胞（配对和单模态）的联合 z | `mdata.obsm["X_multivi"]` |
| `model.get_normalized_expression()` | 细胞 × 基因的 DataFrame；有 RNA 的细胞是去噪值，只有 ATAC 的细胞是补全值 | 变量；教程把单个基因的列放进 `mdata.obs` 画图 |
| `model.get_normalized_accessibility()` | 细胞 × 区域的可及性概率（DataFrame）；只有 RNA 的细胞是补全值 | 变量 |
| `model.differential_accessibility(groupby=..., group1=...)` | 每个区域一行：`prob_da`、`is_da_fdr`、`bayes_factor`、`effect_size`、`est_prob1/2`、`emp_prob1/2` | 返回的 DataFrame |
| `model.differential_expression(groupby=..., group1=...)` | 基因的差异表达表 | 返回的 DataFrame |
| `model.save(MODEL_DIR)` / `MULTIVI.load(MODEL_DIR, adata=mdata)` | 保存和读回模型 | `MODEL_DIR/model.pt` |

## 要点

- 各数据集必须用同一套特征；基因一般没问题，scATAC 要先用别的工具（SnapATAC、ArchR、CellRanger）处理成同一套 peaks。特征顺序必须是基因在前、基因组区域在后，由用户自己保证（`tutorials/multimodal/MultiVI_tutorial.md` 的两个 Important）。
- MultiVI 要求所有模态的细胞完全对齐：只有 RNA 的数据集要先补一个全 0 的 ATAC 模态（变量和 multiome 的 ATAC 相同）再合并（`tutorials/use_cases/preprocessing.md`；代码见 `preprocess-by-data-type` 卡）。
- 主批次 `batch_key` 应当对应细胞的模态（只有 RNA、只有 ATAC、配对）；其他批次（例如多个 RNA 批次）放 `categorical_covariate_keys`。类别叫什么不重要，只要不同样本取不同的值（`MultiVI_tutorial.md` 的 Important）。
- 建模型时给出基因数和区域数，MultiVI 用它们确定每个模态的网络结构（`MultiVI_tutorial.md`）。
- 稀疏矩阵用 CSR 格式训练更快；教程的数据是 CSC，所以先转换（`MultiVI_tutorial.md`）。
- 潜空间混合得好时，可以给单模态细胞补全缺的模态：`get_normalized_expression` 补表达，`get_normalized_accessibility` 补可及性（`MultiVI_tutorial.md`、`user-guide/models/multivi.md`）。
- 1.4 起 MultiVI 不再支持 `setup_anndata`，只用 `setup_mudata`（`api/scvi.model.MULTIVI.md`）。

## 文档没说的

- 教程正文强调主 `batch_key` 要对应模态，但教程自己的 `setup_mudata` 只传了 `modalities`，没有 `batch_key`（登记摘要里 `n_batch` 是 1）；页面没有解释这个差别。
- MultiVI 教程页面本身没有说明单模态细胞缺的那个模态怎么表示（它直接下载处理好的数据）；这一点写在预处理教程里。预处理教程只演示了只有 RNA 的数据集；试跑里只有 RNA 的细胞把 ATAC 整行填 0、只有 ATAC 的细胞把 RNA 整行填 0，训练、取潜变量、补全和差异分析都能运行（实测）。
- 负二项要写 `gene_likelihood="nb"`。用户指南正文写的 `"negative_binomial"` 在 1.5.3 不报错，但表达部分的重建损失一直是 0，等于 RNA 没有参与似然（实测：ATAC 全 0 的数据上 `reconstruction_loss_train` 是 0.0，写 `"nb"` 时是 3818）。
- `sc.pp.neighbors` 和 `sc.tl.umap` 可以直接作用在 MuData 上，结果写在 `mdata.obsm`（实测，scanpy 1.13.1，mudata 0.4.2）。
- 教程没有解释 `min_dist=0.2`。`train()` 的默认值是 `max_epochs=500`、`lr=0.0001`、早停开启（`api/scvi.model.MULTIVI.md`）；教程那次运行在验证集重建损失 50 轮没有改善时停下。
- 提醒：教程用 `np.where(mdata.var.index == 区域名)[0] - 4000` 按位置取区域那一列，这依赖“前 4000 个特征是基因”；自己的数据直接用列名取（`imputed_accessibility[区域名]`）不依赖顺序。
