---
id: cytovi-quick-start
title: CytoVI 入门：流式数据去批次、聚类和注释
category: atac-methylation-cytometry
class: scvi.external.CYTOVI
zh: 流式、质谱流式或 CITE-seq 的蛋白表达数据来自多个批次，要得到去批次的潜空间和校正后的 marker 表达，再聚类注释
en: Protein expression from flow cytometry, mass cytometry or CITE-seq spans several batches and you need a batch-corrected latent space and corrected marker expression for clustering and annotation
input: 每个批次一个 FCS 文件（已做荧光补偿、只保留活的单细胞）；读入后经 arcsinh 变换和逐 marker 缩放，模型用 scaled 层，不是 count
version: 1.5.2
tested: "yes | 自己造的两批流式强度（各 1500 细胞、20 个 marker，第二批整体偏移），scvi-tools 1.5.3，训练 2 轮，骨架第 3 到 6 块原样跑通（N_CELLS 改成 2000）；第 2 块 read_fcs 没有运行（环境里没有 readfcs 包），write_fcs 也没有运行（没有 fcswrite 包）"
sources:
  - references/tutorials/cytometry/CytoVI_batch_correction_tutorial.md
  - references/user-guide/models/cytovi.md
  - references/api/scvi.external.CYTOVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import scanpy as sc
import seaborn as sns   # registers the "mako" colormap used by matrixplot below
from scvi.external import cytovi

FCS_FILES = ["batch1.fcs", "batch2.fcs"]   # one file per batch
COFACTOR = 2000      # arcsinh cofactor: 2000 full spectrum, 100 conventional flow, 5 CyTOF or CITE-seq
N_CELLS = 20000      # cells kept in total, split evenly over the batches
```

```python
# Step: read each batch
# Input: FCS files
# Output: one AnnData per batch, raw intensities in .X and layers["raw"]
adata_batch1 = cytovi.read_fcs(FCS_FILES[0], remove_markers=["Time", "LD", "-"])
adata_batch2 = cytovi.read_fcs(FCS_FILES[1], remove_markers=["Time", "LD", "-"])
```

```python
# Step: arcsinh-transform and min-max scale each batch separately
# Input: AnnData objects with layers["raw"]
# Output: layers["transformed"] and layers["scaled"] in each
cytovi.transform_arcsinh(adata_batch1, global_scaling_factor=COFACTOR)
cytovi.scale(adata_batch1)
cytovi.transform_arcsinh(adata_batch2, global_scaling_factor=COFACTOR)
cytovi.scale(adata_batch2)
```

```python
# Step: merge the batches and subsample
# Input: preprocessed batches
# Output: adata with obs["batch"]
adata = cytovi.merge_batches([adata_batch1, adata_batch2])
adata = cytovi.subsample(adata, n_obs=N_CELLS, groupby="batch")
```

```python
# Step: register the scaled layer, build and train CytoVI
# Input: adata with layers["scaled"] and obs["batch"]
# Output: trained model
cytovi.CYTOVI.setup_anndata(adata, layer="scaled", batch_key="batch")
model = cytovi.CYTOVI(adata)
model.train(n_epochs_kl_warmup=50)
```

```python
# Step: latent space, UMAP, corrected expression, clusters and their marker profile
# Input: trained model
# Output: obsm["X_CytoVI"], layers["imputed"], obs["leiden_CytoVI"]
adata.obsm["X_CytoVI"] = model.get_latent_representation()
sc.pp.neighbors(adata, use_rep="X_CytoVI", transformer="pynndescent")
sc.tl.umap(adata)
adata.layers["imputed"] = model.get_normalized_expression()
sc.tl.leiden(adata, resolution=0.4, key_added="leiden_CytoVI", flavor="igraph")
sc.pl.matrixplot(
    adata, var_names=adata.var_names, groupby="leiden_CytoVI", layer="imputed",
    dendrogram=True, standard_scale="var", cmap="mako",
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `cytovi.transform_arcsinh(adata, global_scaling_factor=...)`、`cytovi.scale(adata)` | arcsinh 变换后的值；逐 marker 缩放到 0–1 的值 | `adata.layers["transformed"]`、`adata.layers["scaled"]` |
| `cytovi.merge_batches([...])` | 合并后的 AnnData，自动建批次列 | `adata.obs["batch"]` |
| `model.get_latent_representation()` | 细胞数 × `n_latent` 的 z；`n_latent` 不设时按 marker 数自动定（教程 41 个通道得到 20 维） | `adata.obsm["X_CytoVI"]` |
| `model.get_normalized_expression()` | 去噪并去批次的 marker 表达（DataFrame） | `adata.layers["imputed"]` |
| `model.history["elbo_train"]`、`["elbo_validation"]` | 训练曲线 | 不在 adata 里 |
| `adata.write(...)`、`cytovi.write_fcs(...)` | 保存 h5ad，或导出校正后的 FCS | 文件 |

## 要点

- 适用于抗体类的单细胞蛋白测量：流式（传统或全光谱）、质谱流式、CITE-seq 的蛋白。数据要先做荧光补偿并按常规预处理；输入是变换后（可再缩放）的表达矩阵（`tutorials/cytometry/CytoVI_batch_correction_tutorial.md`、`user-guide/models/cytovi.md`）。
- 教程的预处理两步：arcsinh 变换（低强度近似线性、高强度近似对数），再把每个 marker 缩放到 [0, 1]，用来抵消不同荧光素亮度和抗体亲和力的差别。CytoVI 也接受 logicle、biexponential 等变换后的数据（`CytoVI_batch_correction_tutorial.md`）。
- arcsinh cofactor 的常用起点：全光谱 2000，传统 PMT 流式 100，质谱流式和 CITE-seq 5。页面说 CytoVI 对这个值比较稳健，建议同一实验的所有 marker 用同一个 `global_scaling_factor`；也可以用 `scaling_dict` 按 marker 指定（`CytoVI_batch_correction_tutorial.md`）。
- 每个批次分别预处理，再用 `merge_batches` 合并；它自动建批次列，各批次的抗体面板不同时还会自动登记 `nan_layer`（`CytoVI_batch_correction_tutorial.md`）。
- `read_fcs` 的 `remove_markers` 去掉对下游没有信息的通道；原始值存在 `.X` 和 `layers["raw"]`（`CytoVI_batch_correction_tutorial.md`）。
- `setup_anndata` 还可以给 `labels_key`（已知的细胞类型，作为潜空间先验的弱信息）和 `sample_key`（细胞来自哪个样本）；教程只用了 `batch_key`（`CytoVI_batch_correction_tutorial.md`）。
- `get_normalized_expression` 默认对所有批次分别解码再取平均，所以返回的是去批次后的表达。默认的似然是 Gaussian，适合 arcsinh 或 log 变换后的数据；Beta 似然要求数据缩放到 [0, 1]（`user-guide/models/cytovi.md`）。

## 文档没说的

- 页面没有解释 `n_epochs_kl_warmup=50`；`CYTOVI.train` 的默认值是 `n_epochs_kl_warmup=400`、`max_epochs=1000`、早停开启（`api/scvi.external.CYTOVI.md`）。`resolution=0.4` 也没有解释，页面只说想要更细的簇就调大。
- 页面正文说全程用 GPU 加速版的 scanpy，代码用的是普通 scanpy 加 `transformer="pynndescent"`。
- `subsample(adata, n_obs=20000, groupby="batch")` 的 `n_obs` 是总数，按组平分，对应正文说的每批 10 000 个；试跑里 `n_obs=2000` 得到每批 1000 个（实测）。
- `read_fcs` 需要 `readfcs` 包，`write_fcs` 需要 `fcswrite` 包，这个环境都没有，调用时报 `ModuleNotFoundError`（实测）。
- `merge_batches` 建的 `batch` 列取值是 `"0"`、`"1"`，按列表里的顺序（实测）。
- `cmap="mako"` 是 seaborn 的色图，没有先 `import seaborn` 时 `sc.pl.matrixplot` 报 `ValueError: 'mako' is not a valid value for cmap`；教程里是前面的 `cytovi.plot_histogram` 顺带导入了 seaborn，骨架因此加了一行 `import seaborn`（实测）。
- 提醒：教程里簇编号到细胞类型的对照表只对那一次运行有效，页面自己也说要按实际结果调整；注释时看 `matrixplot` 里各簇的 marker 表达。
- 面板不同的数据、标签迁移和差异分析看 `cytovi-multi-panel` 这张卡。
