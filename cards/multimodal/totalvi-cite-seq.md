---
id: totalvi-cite-seq
title: totalVI：CITE-seq 的 RNA + 蛋白联合分析
category: multimodal
class: scvi.model.TOTALVI
zh: 同一批细胞同时测了 RNA 和表面蛋白（CITE-seq），要得到联合潜空间、去噪后的 RNA 和蛋白，以及基因和蛋白一起的差异表达
en: The same cells have RNA and surface-protein counts (CITE-seq) and you need a joint latent space, denoised RNA and protein, and differential expression over genes and proteins together
input: MuData；RNA 模态（已选高变基因）的原始 count 在 counts 层，蛋白模态的原始 count 在 .X 且是稠密矩阵，批次列在 RNA 模态的 obs 里
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid(return_mudata=True)，scvi-tools 1.5.3，训练 2 轮，骨架五块原样跑通（只换了模态名）；教程里 muon 的读文件和画图没有运行（环境里没有 muon）"
sources:
  - references/tutorials/multimodal/totalVI.md
  - references/user-guide/models/totalvi.md
  - references/api/scvi.model.TOTALVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import scvi

RNA_MOD = "rna_subset"     # modality with the HVG subset, raw counts in layers["counts"]
PROT_MOD = "prot"          # modality with protein counts in .X
BATCH_KEY = "batch"        # obs column of RNA_MOD
```

```python
# Step: make the matrices dense
# Input: mdata with sparse matrices
# Output: dense .X in both modalities and dense layers["counts"]
mdata[PROT_MOD].X = mdata[PROT_MOD].X.toarray()
mdata[RNA_MOD].X = mdata[RNA_MOD].X.toarray()
mdata.mod[RNA_MOD].layers["counts"] = mdata.mod[RNA_MOD].layers["counts"].toarray()
```

```python
# Step: register the MuData, build and train totalVI
# Input: mdata as above
# Output: trained model
scvi.model.TOTALVI.setup_mudata(
    mdata,
    rna_layer="counts",
    protein_layer=None,
    batch_key=BATCH_KEY,
    modalities={"rna_layer": RNA_MOD, "protein_layer": PROT_MOD, "batch_key": RNA_MOD},
)
model = scvi.model.TOTALVI(mdata)
model.train(early_stopping=True)
```

```python
# Step: latent space, denoised RNA and protein, protein foreground probability
# Input: trained model
# Output: rna.obsm["X_totalVI"], rna.layers["denoised_rna"], two protein layers
rna = mdata.mod[RNA_MOD]
protein = mdata.mod[PROT_MOD]
TOTALVI_LATENT_KEY = "X_totalVI"
rna.obsm[TOTALVI_LATENT_KEY] = model.get_latent_representation()
rna_denoised, protein_denoised = model.get_normalized_expression(n_samples=25, return_mean=True)
rna.layers["denoised_rna"] = rna_denoised
protein.layers["denoised_protein"] = protein_denoised
protein.layers["protein_foreground_prob"] = 100 * model.get_protein_foreground_probability(
    n_samples=25, return_mean=True
)
```

```python
# Step: clusters and UMAP on the latent space, then one-vs-all differential expression
# Input: rna.obsm["X_totalVI"]
# Output: rna.obs["leiden_totalVI"], rna.obsm["X_umap"], de_df (genes and proteins)
TOTALVI_CLUSTERS_KEY = "leiden_totalVI"
sc.pp.neighbors(rna, use_rep=TOTALVI_LATENT_KEY)
sc.tl.umap(rna)
sc.tl.leiden(rna, key_added=TOTALVI_CLUSTERS_KEY)
mdata.update()
mdata.pull_obs()
de_df = model.differential_expression(
    groupby=f"{RNA_MOD}:{TOTALVI_CLUSTERS_KEY}", delta=0.5, batch_correction=True
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `model.get_latent_representation()` | 每个细胞的联合 z（后验均值），细胞数 × `n_latent`（默认 20） | `rna.obsm["X_totalVI"]` |
| `model.get_normalized_expression(n_samples=25, return_mean=True)` | 两个 DataFrame：去噪 RNA、去噪蛋白（背景成分已去掉） | `rna.layers["denoised_rna"]`、`protein.layers["denoised_protein"]` |
| `model.get_protein_foreground_probability(n_samples=25, return_mean=True)` | 每个细胞每个蛋白是前景信号的概率 | `protein.layers["protein_foreground_prob"]`（教程乘了 100） |
| `model.differential_expression(groupby=..., delta=0.5, batch_correction=True)` | 一张表，基因和蛋白都在里面，`comparison` 列区分每一组对比 | 返回的 DataFrame |
| `model.history["elbo_train"]`、`["elbo_validation"]` | 训练和验证曲线 | 不在 mdata 里 |

## 要点

- `setup_mudata` 是 `setup_anndata` 的 MuData 版本；每个参数的数据在哪个模态，用 `modalities` 字典指明。`protein_layer=None` 表示取该模态的 `.X`（`tutorials/multimodal/totalVI.md` 的 Note 和正文）。
- 教程在登记前把蛋白 `.X`、RNA `.X` 和 RNA 的 `counts` 层都转成稠密矩阵，代码注释写的是需要稠密而不是稀疏矩阵（`totalVI.md`）。
- 区分细胞群体建议用去噪后的蛋白表达，而不是前景概率；去噪值和原始数据同一量级，可以再取 log 或平方根（`totalVI.md` 的 Note）。
- 不建议把 totalVI 的去噪值拿去别的差异表达工具里用；totalVI 自己的 DE 检验考虑了去噪量的全部不确定性。教程的 DE 是每个簇对其余所有细胞（`totalVI.md` 的 Important）。
- mudata 0.3 起 `mdata.update()` 不再把模态的 obs 拉到 `mdata.obs`，要再调 `mdata.pull_obs()`；拉上来的列带模态前缀，所以 `groupby` 写成 `"rna_subset:leiden_totalVI"`（`totalVI.md` 的代码注释）。
- 蛋白背景先验默认在蛋白多于 10 个时按数据初始化（对细胞拟合两成分高斯混合），它只是初值，训练中还会学；`empirical_protein_background_prior=False` 改为随机初始化（`user-guide/models/totalvi.md`、`api/scvi.model.TOTALVI.md`）。
- 局限：实际上需要 GPU；潜空间里 RNA 和蛋白各占多大比重不容易判断（`user-guide/models/totalvi.md`）。

## 文档没说的

- 教程没有解释 `model.train(early_stopping=True)`、`delta=0.5`（默认 0.25）和 `n_samples=25`。`TOTALVI.train` 的 `early_stopping` 默认值本来就是 `True`（`api/scvi.model.TOTALVI.md`）。
- 必须稠密的只有蛋白：RNA 的 count 用稀疏矩阵可以训练；蛋白 `.X` 是稀疏矩阵时，建模型那一步报 `TypeError: Sparse data was passed for X`，加 `empirical_protein_background_prior=False` 后不报错（实测，1.5.3）。
- 用户指南正文写的 `sampling_protein_mixing=True` 报 `TypeError`，参数名是 `sample_protein_mixing`（实测）。
- 教程页面里留着一句作者自己的疑问（只有一个数据集时是不是不用给 `batch_key`），页面没有回答。按 API 文档，`batch_key=None` 时所有细胞算同一个批次。
- 提醒：教程用 `muon.pl.embedding` 跨模态画图，这个环境没有 muon；用 scanpy 在单个模态上画（`sc.pl.umap(rna, ...)`、`sc.pl.matrixplot(protein, ...)`）不需要它。
- 教程用的是预处理好的 MuData；从 10x 输出做到这一步（合并两个数据集、只留共有蛋白、选 4000 个高变基因放进 `rna_subset`）见 `preprocess-by-data-type` 卡。蛋白面板不一致或一部分细胞只有 RNA 时看 `cite-plus-scrna-integration`；要映射新样本看 `totalvi-reference-mapping`。
