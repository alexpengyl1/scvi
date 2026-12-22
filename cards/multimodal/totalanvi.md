---
id: totalanvi
title: totalANVI：带部分标签的 CITE-seq 半监督分析
category: multimodal
class: scvi.external.TOTALANVI
zh: CITE-seq 数据里只有一部分细胞有类型标签，要给其余细胞预测类型，同时补缺失的蛋白、比较样本之间的细胞丰度
en: Only some cells of a CITE-seq dataset carry cell type labels and you want to predict the rest, impute missing protein, and compare cell abundance between samples
input: MuData，RNA 模态的原始 count 在 counts 层，蛋白模态的 count 在 .X；RNA 模态的 obs 里有批次列、蛋白面板列和标签列，没有标签的细胞填同一个占位值
version: 1.4.3
tested: "yes | scvi.data.synthetic_iid(return_mudata=True) 加上自己造的批次、面板、标签（40% 改成 unlabeled）和样本列，scvi-tools 1.5.3，totalVI 和 totalANVI 各训练 2 轮，骨架五块原样跑通（只换了列名和基因名）；教程的 rapids_singlecell、scib-metrics 评估和 scANVI 对照没有运行"
sources:
  - references/tutorials/multimodal/totalanvi.md
  - references/user-guide/models/totalanvi.md
  - references/api/scvi.external.TOTALANVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scvi

BATCH_KEY = "donor_tissue"         # obs column of the rna modality
PANEL_KEY = "protein_panel_mask"   # obs column of the rna modality naming the protein panel
LABEL_KEY = "celltypes_mask"       # labels; unlabeled cells hold UNLABELED
UNLABELED = "unlabeled"
SAMPLE_KEY = "cmv"                 # groups compared in differential abundance
GROUP_1, GROUP_2 = "positive", "negative"   # two values of SAMPLE_KEY
GENE = "ISG15"                     # any one gene; limits the RNA part that is returned
```

```python
# Step: register the MuData with a panel key, build and train totalVI
# Input: mdata with modalities "rna" (layers["counts"]) and "prot" (.X)
# Output: trained totalVI model
scvi.model.TOTALVI.setup_mudata(
    mdata, rna_layer="counts", protein_layer=None, batch_key=BATCH_KEY, panel_key=PANEL_KEY,
    modalities={"rna_layer": "rna", "protein_layer": "prot", "batch_key": "rna", "panel_key": "rna"},
)
totalvi = scvi.model.TOTALVI(
    mdata, empirical_protein_background_prior=False, dropout_rate_decoder=0.03, encode_covariates=True
)
totalvi.train(
    batch_size=1024, max_epochs=200, train_size=0.9, adversarial_classifier=True, lr=3e-3,
    n_epochs_kl_warmup=20, plan_kwargs={"pro_recons_weight": 0.3},
    early_stopping=True, early_stopping_monitor="elbo_validation", early_stopping_patience=5,
    early_stopping_min_delta=1.0, check_val_every_n_epoch=1,
)
```

```python
# Step: initialise totalANVI from the trained totalVI and train it
# Input: trained totalVI model, labels in the rna modality
# Output: trained totalANVI model
totalanvi = scvi.external.TOTALANVI.from_totalvi_model(
    totalvi, unlabeled_category=UNLABELED, labels_key=LABEL_KEY, linear_classifier=True
)
totalanvi.train(
    batch_size=1024, max_epochs=100, adversarial_classifier=False,
    early_stopping=True, early_stopping_monitor="elbo_validation", early_stopping_patience=15,
    early_stopping_min_delta=0.1, check_val_every_n_epoch=1,
    plan_kwargs={"pro_recons_weight": 0.3, "n_epochs_kl_warmup": 20, "lr": 3e-3,
                 "classification_ratio": 200.0, "max_kl_weight": 1.0},
)
```

```python
# Step: predicted labels, latent space, imputed protein and foreground probability
# Input: trained totalANVI model
# Output: obs and obsm of mdata, two layers of the prot modality
mdata.obs["totalanvi_predicted_celltypes"] = totalanvi.predict()
mdata.obsm["X_totalANVI"] = totalanvi.get_latent_representation()
_, protein = totalanvi.get_normalized_expression(
    n_samples=25, include_protein_background=False, gene_list=[GENE]
)
foreground_prob = totalanvi.get_protein_foreground_probability(n_samples=25)
mdata.mod["prot"].layers["totalanvi_imputed"] = protein.values
mdata.mod["prot"].layers["totalanvi_foreground_prob"] = foreground_prob.values
```

```python
# Step: differential abundance between the groups of SAMPLE_KEY
# Input: trained totalANVI model, SAMPLE_KEY in the rna modality
# Output: mdata.obsm["da_log_probs"], one column per group; obs["da_lfc"]
mdata.obs[SAMPLE_KEY] = mdata.mod["rna"].obs[SAMPLE_KEY]
totalanvi.differential_abundance(
    adata=mdata, sample_key=SAMPLE_KEY, batch_size=256, num_cells_posterior=2000, dof=3.0
)
da_df = mdata.obsm["da_log_probs"]
mdata.obs["da_lfc"] = (da_df[GROUP_1] - da_df[GROUP_2]).values
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `totalanvi.predict()` | 每个细胞的预测类型（数组）；`predict(soft=True)` 给每类的概率（DataFrame） | `mdata.obs["totalanvi_predicted_celltypes"]` |
| `totalanvi.get_latent_representation()` | 细胞数 × 20 的 z | `mdata.obsm["X_totalANVI"]` |
| `totalanvi.get_normalized_expression(n_samples=25, include_protein_background=False, gene_list=[...])` | 第二个返回值是去噪并补全的蛋白表达 | `mdata.mod["prot"].layers["totalanvi_imputed"]` |
| `totalanvi.get_protein_foreground_probability(n_samples=25)` | 蛋白前景概率 | `mdata.mod["prot"].layers["totalanvi_foreground_prob"]` |
| `totalanvi.differential_abundance(adata=..., sample_key=...)` | 每个细胞在每个样本组下的 log 概率，一组一列 | `mdata.obsm["da_log_probs"]` |
| `totalanvi.save(dir, save_anndata=True, overwrite=True)` | 模型和数据一起保存 | `dir/model.pt`、`dir/mdata.h5mu` |

## 要点

- totalANVI 对 totalVI 的关系和 scANVI 对 scVI 一样：用部分细胞的标签，联合 RNA 和蛋白，给没有标签的细胞预测类型并补缺失的蛋白。可以从头训练，也可以用 `from_totalvi_model` 从训练好的 totalVI 微调；微调时蛋白背景参数被冻结（`user-guide/models/totalanvi.md`）。
- `setup_mudata` 里加 `panel_key`，让模型按蛋白面板做校正和补全；教程数据有两个面板，并遮掉了 40% 细胞的蛋白和标签来评估（`tutorials/multimodal/totalanvi.md`）。
- 教程把 panel_0 的细胞复制一份、蛋白全填 0、批次名和细胞名加 `_no_protein`，和原数据一起训练；页面说这些细胞只用来提高补全效果，评估和下游分析前要去掉（`totalanvi.md`）。
- 早停监控 `elbo_validation`，页面给的理由是防止过拟合；训练后看训练和验证的 ELBO 曲线判断是否收敛（`totalanvi.md`）。
- 补蛋白时可以加 `transform_batch=批次列表`，得到相对于指定批次的预测（`totalanvi.md` 的 Note）。
- `classification_ratio` 默认 50，教程在大数据集上用 200（`user-guide/models/totalanvi.md`）。
- 差异丰度的读法：`da_log_probs` 里两组的列相减，得到每个细胞的 log 比值，正值表示这种细胞在第一组里更多；教程按组织分别计算（`totalanvi.md`）。
- 局限：实际上需要 GPU；至少一部分细胞要有标签；细胞类型非常多时可能不适用（`user-guide/models/totalanvi.md`）。

## 文档没说的

- 教程没有解释这些值：`empirical_protein_background_prior=False`、`dropout_rate_decoder=0.03`（默认 0.2）、`pro_recons_weight=0.3`、`lr=3e-3`、`batch_size=1024`、`n_epochs_kl_warmup=20`、`linear_classifier=True`、totalVI 用 `adversarial_classifier=True` 而 totalANVI 用 `False`、`num_cells_posterior=2000`、`dof=3.0`。`encode_covariates=True` 就是 `TOTALVAE` 的默认值（`api/scvi.module.TOTALVAE.md`）。
- 这篇教程最后运行的版本是 1.4.3，比其他多模态教程（1.5.2）旧；骨架在 1.5.3 上能跑通（实测）。
- `differential_abundance` 返回 `None`，结果只写进 `obsm["da_log_probs"]`；教程里 `da_results = ...` 接到的是 `None`（实测）。
- `labels_key` 那一列放在 RNA 模态的 obs 里就能被 `from_totalvi_model` 找到；`sample_key` 那一列教程先复制到了 `mdata.obs`（实测照此跑通）。
- 教程辅助函数的说明把 `gene_list` 写成模型必需的参数；按 API 文档它只限制返回哪些基因的表达，用来省内存，不传也能运行（实测）。
- 教程用 `rapids_singlecell` 算邻居和 UMAP、用 `scib-metrics` 打分，这个环境都没有。提醒：邻居和 UMAP 换成 `sc.pp.neighbors(mdata, use_rep="X_totalANVI")`、`sc.tl.umap(mdata)` 即可。
