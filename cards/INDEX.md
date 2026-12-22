# 速查卡索引 / Index of quick-reference cards

共 62 张卡。由 scripts/build_card_index.py 生成；卡片格式见 cards/README.md。

## 准备数据（`data-prep`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/data-prep/load-and-register.md` | 手上有几个数据集，要读成 AnnData 或 MuData、合并、保留 count，再用 setup_anndata / setup_mudata 登记给模型 | `-` | 已跑通 |
| `cards/data-prep/preprocess-by-data-type.md` | 训练模型之前，按数据类型做选基因、过滤 peak、合并蛋白 panel、给单模态数据补空 modality | `-` | 已跑通 |

## 整合与图谱（`integration`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/integration/quick-start-workflow.md` | 第一次用 scvi-tools，或者要一份从预处理到差异表达的完整基本流程；所有模型的接口都是这一套 | `scvi.model.SCVI` | 已跑通 |
| `cards/integration/reference-mapping-scarches.md` | 已经有一个在参考数据上训练的模型，之后拿到新样本，要把它们放进同一个潜空间而不改动参考细胞的位置；用 scANVI 时还能预测新样本的细胞类型 | `scvi.model.SCVI` | 已跑通 |
| `cards/integration/scanvi-integration.md` | 数据已经有细胞类型标签（全部或一部分），想在 scVI 之上得到更保留生物学差异的潜空间，并用 scib-metrics 比较几种整合结果 | `scvi.model.SCANVI` | 已跑通 |
| `cards/integration/scvi.md` | 所有数据都在手上，要把多个样本或批次整合到同一个潜空间，再聚类、画 UMAP | `scvi.model.SCVI` | 已跑通 |
| `cards/integration/sysvi-strong-batch.md` | 要整合的数据之间批次效应很强（跨物种、跨技术如细胞和细胞核、原代组织和体外模型），普通 scVI 整合不好时用 | `scvi.external.SysVI` | 已跑通 |

## 注释与标签迁移（`annotation`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/annotation/cellassign.md` | 没有带标签的单细胞参考数据，只知道每种细胞类型有哪些 marker 基因，要把细胞分到事先定好的几种类型里 | `scvi.external.CellAssign` | 已跑通 |
| `cards/annotation/interpretability-ig.md` | scANVI 已经能预测细胞类型，想知道模型是靠哪些基因做出判断的（全部细胞或某一类细胞） | `scvi.model.SCANVI` | 未运行 |
| `cards/annotation/label-transfer-tabula-muris.md` | 一份数据有完整的细胞类型标签，另一份没有，两份都在手上，要一起整合并把标签迁移到没标签的那份（de novo 整合，不是参考映射） | `scvi.model.SCANVI` | 已跑通 |
| `cards/annotation/scanvi-classifier-options.md` | 用 scANVI 做注释时要决定分类器用默认的 MLP 还是线性层，要看分类损失、校准误差、准确率的曲线和验证集混淆矩阵，或者要解释旧版本（1.1.0 之前）结果为什么差 | `scvi.model.SCANVI` | 已跑通 |
| `cards/annotation/seed-labeling.md` | 没有带标签的参考数据，只能靠 marker 基因挑出每种类型里最有把握的少数细胞当种子，再让 scANVI 把标签传给全部细胞 | `scvi.model.SCANVI` | 已跑通 |

## 差异分析与样本比较（`differential`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/differential/contrastivevi.md` | 有对照细胞和处理（扰动、疾病）细胞，处理细胞的分群被细胞周期这类两组共有的变化盖住时用 | `scvi.external.ContrastiveVI` | 已跑通 |
| `cards/differential/de-scvi.md` | 已经有（或准备训练）scVI 模型，要比较两群细胞、每群对其余，或者在每个细胞类型内比较两个条件 | `scvi.model.SCVI` | 已跑通 |
| `cards/differential/mrvi-sample-level.md` | 有很多样本或供者，要在单细胞分辨率上看样本怎样分组、某个样本层面的协变量（疾病状态、处理）在哪些细胞里改变了表达或丰度 | `scvi.external.MRVI` | 已跑通 |
| `cards/differential/normalized-expression-transform-batch.md` | 要从训练好的模型取基因层面的标准化表达，或者要一个去掉批次效应的表达矩阵来画图、跨批次比较 | `scvi.model.SCVI` | 已跑通 |

## 质控：双细胞与环境 RNA（`qc`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/qc/scar-ambient-rna.md` | 液滴法数据里要去掉环境 RNA 的信号，得到去噪后的 count 矩阵；手上有未过滤的全部液滴（raw_feature_bc_matrix） | `scvi.external.SCAR` | 已跑通 |
| `cards/qc/solo-doublets.md` | 已经有（或反正要训练）scVI 模型，要给每个细胞一个双细胞概率；数据很大时也适用 | `scvi.external.SOLO` | 已跑通 |

## 多模态（`multimodal`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/multimodal/cite-plus-scrna-integration.md` | 一部分数据集是 CITE-seq、另一部分只有 RNA（或蛋白面板不同），所有数据都在手上，要整合到同一个潜空间并给没测蛋白的细胞补出蛋白表达 | `scvi.model.TOTALVI` | 已跑通 |
| `cards/multimodal/multivi.md` | 有配对的 RNA + ATAC（multiome）数据，还想把只有 RNA 或只有 ATAC 的数据并进同一个潜空间，并给单模态细胞补出另一个模态 | `scvi.model.MULTIVI` | 已跑通 |
| `cards/multimodal/totalanvi.md` | CITE-seq 数据里只有一部分细胞有类型标签，要给其余细胞预测类型，同时补缺失的蛋白、比较样本之间的细胞丰度 | `scvi.external.TOTALANVI` | 已跑通 |
| `cards/multimodal/totalvi-cite-seq.md` | 同一批细胞同时测了 RNA 和表面蛋白（CITE-seq），要得到联合潜空间、去噪后的 RNA 和蛋白，以及基因和蛋白一起的差异表达 | `scvi.model.TOTALVI` | 已跑通 |
| `cards/multimodal/totalvi-reference-mapping.md` | 已有 CITE-seq 参考，要把新的 CITE-seq（蛋白可以更少）或只有 RNA 的 query 映射进去，转移细胞类型标签，或补出 query 没测的蛋白 | `scvi.model.TOTALVI` | 已跑通 |

## ATAC、甲基化、流式（`atac-methylation-cytometry`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/atac-methylation-cytometry/cytovi-multi-panel.md` | 同一批样本用了两个只有部分 marker 相同的抗体面板，要整合起来、补出各面板没测的 marker、把一个面板的注释迁移到另一个，并找出和疾病分组相关的细胞状态 | `scvi.external.CYTOVI` | 已跑通 |
| `cards/atac-methylation-cytometry/cytovi-quick-start.md` | 流式、质谱流式或 CITE-seq 的蛋白表达数据来自多个批次，要得到去批次的潜空间和校正后的 marker 表达，再聚类注释 | `scvi.external.CYTOVI` | 已跑通 |
| `cards/atac-methylation-cytometry/methylvi.md` | 单细胞亚硫酸氢盐测序数据来自不同的实验方案或批次，要整合到同一个潜空间；有部分细胞标签时可以用 methylANVI 预测其余细胞 | `scvi.external.METHYLVI` | 已跑通 |
| `cards/atac-methylation-cytometry/peakvi.md` | 只有 scATAC-seq 的细胞 × peak 矩阵，要降维、聚类、去批次，并找出各簇特有的开放区域 | `scvi.model.PEAKVI` | 已跑通 |
| `cards/atac-methylation-cytometry/poissonvi.md` | scATAC-seq 想保留定量信息而不是二值化，用 fragment count 做降维、聚类和差异可及性 | `scvi.external.POISSONVI` | 已跑通 |
| `cards/atac-methylation-cytometry/scbasset.md` | scATAC-seq 想用每个 peak 的 DNA 序列来学细胞表示（可以同时去批次），并按 motif 给每个细胞算转录因子活性 | `scvi.external.SCBASSET` | 已跑通 |

## 其他 scRNA 模型（`other-scrna`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/other-scrna/amortized-lda.md` | 想不依赖参考数据找出基因模块（主题），并得到每个细胞在各主题上的比例时用 | `scvi.model.AmortizedLDA` | 已跑通 |
| `cards/other-scrna/autozi.md` | 想逐个基因（或逐个基因和细胞类型）判断它的零是否多于负二项分布能解释的程度时用 | `scvi.model.AUTOZI` | 已跑通 |
| `cards/other-scrna/decipher.md` | 要把不同条件（如正常对扰动）的样本放在一起分析，想要一个能直接画出来、可解释的二维表示，再配一个保留更多细胞状态信息的表示时用 | `scvi.external.Decipher` | 已跑通 |
| `cards/other-scrna/drvi.md` | 想要整合后的潜空间里每个维度各自对应一个可解释的变化方向（细胞身份、通路、应激等），并把维度和基因联系起来时用 | `scvi.external.DRVI` | 已跑通 |
| `cards/other-scrna/joint-embedding-scvi.md` | 数据里有很大一部分低 UMI 细胞，不想在质控时全部丢掉，同时又有足够多的高 UMI 细胞时用 | `scvi.external.JointEmbeddingSCVI` | 已跑通 |
| `cards/other-scrna/linear-decoder-ldvae.md` | 想知道每个潜变量维度和哪些基因一起变化，需要一个可解释的因子载荷矩阵时用 | `scvi.model.LinearSCVI` | 已跑通 |
| `cards/other-scrna/velovi.md` | 已经有 spliced 和 unspliced 两层数据并做完 scVelo 的预处理，要估计 velocity、latent time、动力学速率，并想知道 velocity 方向的不确定性时用 | `scvi.external.VELOVI` | 已跑通 |
| `cards/other-scrna/vivs.md` | 想知道哪些基因在扣除其他所有基因的信息之后，仍然和一个外部量（空间邻域的细胞组成、蛋白表达等）有关，并且要有 FDR 控制的 p 值时用 | `scvi.external.VIVS` | 已跑通 |

## 训练与评估（`training`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/training/autotune.md` | 想自动搜索 n_hidden、n_layers、学习率等超参数，按验证损失或按 scib-metrics 的整合分数挑最好的一组 | `-` | 未运行 |
| `cards/training/early-stopping-callbacks.md` | 想让训练在验证指标不再变好时自动停下，或者想在训练过程中保存指标最好的那个模型 | `scvi.train.SaveCheckpoint` | 已跑通 |
| `cards/training/model-criticism.md` | 模型训练完，想知道它生成的表达能不能用于下游，或者想比较两个模型哪个拟合得更好 | `scvi.criticism.PosteriorPredictiveCheck` | 已跑通 |
| `cards/training/multi-gpu.md` | 服务器上有多块 NVIDIA GPU，数据大，想用多块 GPU 一起训练来缩短时间 | `scvi.model.SCVI` | 未运行 |
| `cards/training/train-options-and-curves.md` | 要定训练轮数、batch 大小、用哪种设备、训练集和验证集的比例，或者要画训练和验证曲线判断欠拟合、过拟合 | `scvi.model.SCVI` | 已跑通 |
| `cards/training/training-configuration.md` | 想把训练设置写成可以保存、复用的配置对象，而不是零散的 plan_kwargs 和 trainer 关键字参数 | `scvi.train.TrainingPlanConfig` | 已跑通 |

## 保存、模型库、公开图谱（`saving-sharing`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/saving-sharing/cellxgene-census-model.md` | 想用 CELLxGENE Census 上训练好的 scVI 模型和它的 minified 数据，直接看潜空间、做差异表达，不自己下载全部 count 重新训练 | `scvi.hub.HubModel` | 未运行 |
| `cards/saving-sharing/hub-download.md` | 想直接用别人在 Hugging Face 上发布的 scvi-tools 预训练模型（例如公开图谱的模型），不自己从头训练 | `scvi.hub.HubModel` | 未运行 |
| `cards/saving-sharing/hub-upload.md` | 想把训练好的模型发布到 Hugging Face 供别人下载；注意默认会连同数据一起上传 | `scvi.hub.HubModel` | 未运行 |
| `cards/saving-sharing/minification.md` | 模型已经训练好，想把随模型保存或分享的数据变小（例如上传模型库之前），之后只做不需要原始 count 的分析 | `scvi.model.SCVI` | 已跑通 |
| `cards/saving-sharing/query-hlca.md` | 有新的肺单细胞样本，想映射到 HLCA 公开图谱上，并借图谱的各级注释给自己的细胞打标签 | `scvi.model.SCANVI` | 未运行 |
| `cards/saving-sharing/save-and-load.md` | 模型训练完要存到硬盘，之后在新的会话里读回来继续取结果、做参考映射或用来初始化 scANVI | `scvi.model.SCVI` | 已跑通 |
| `cards/saving-sharing/tahoe100m-hub-model.md` | 想在 Tahoe-100M 药物扰动数据上直接用已发布的 scVI 模型看潜空间、比较药物处理与对照，不自己处理 1 亿细胞 | `scvi.hub.HubModel` | 未运行 |

## 大数据（`scale`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/scale/annbatch.md` | 数据已经是一个或多个 h5ad 文件，想留在磁盘上训练（文档说可到 TB 级），又想保持和 setup_anndata 一样的写法 | `scvi.dataloaders.AnnbatchDataModule` | 未运行 |
| `cards/scale/anncollection.md` | 有几个 h5ad 文件，想用 backed 模式留在磁盘上，照平常的 setup_anndata 流程训练（教程用 scANVI） | `scvi.dataloaders.CollectionAdapter` | 已跑通 |
| `cards/scale/census-tiledb.md` | 数据在 CELLxGENE Census（TileDB-SOMA 格式）里，细胞数超过内存，要一边从查询里取 minibatch 一边训练 scVI 或 scANVI | `scvi.dataloaders.TileDBDataModule` | 未运行 |
| `cards/scale/lamin.md` | 数据是多个 AnnData 文件，登记成 LaminDB 的 Collection，要不合并读进内存就训练 scVI 或 scANVI | `scvi.dataloaders.MappedCollectionDataModule` | 未运行 |

## 在 R 里用（`r`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/r/peakvi-in-r.md` | scATAC 数据在 R 的 Signac / Seurat 对象里，想用 PeakVI 降维和做差异可及性，并用 scANVI 从带注释的 scRNA 数据迁移细胞类型标签 | `scvi.model.PEAKVI` | 未运行 |
| `cards/r/python-in-r-basics.md` | 要在 R 里调用 scvi-tools，先弄清 R 对象和 Python 对象怎么互相转换、怎么调用 Python 的函数、怎么把 Seurat 对象转成 AnnData | `-` | 未运行 |
| `cards/r/scvi-in-r.md` | 分析主要在 R（Seurat）里做，只想借 scVI 做整合、取潜空间和差异表达，再把结果放回 Seurat 对象 | `scvi.model.SCVI` | 未运行 |
| `cards/r/totalvi-in-r.md` | CITE-seq 数据在 R 的 SingleCellExperiment 里（Bioconductor 流程），想用 totalVI 得到同时包含 RNA 和蛋白信息的低维表示，再回到 scater / scran 聚类和画图 | `scvi.model.TOTALVI` | 未运行 |

## 内部结构（`dev`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/dev/data-registration.md` | 想知道 setup_anndata 往 adata 里写了什么、registry 里存了什么、新数据怎样沿用已有的登记，或者要给自己的模型写 setup_anndata、单独使用数据加载器 | `scvi.data.AnnDataManager` | 已跑通 |
| `cards/dev/model-class.md` | 要把一个 module 包成像 scvi.model.SCVI 那样能 setup_anndata、train、save、load、取结果的模型类，或者想自己指定哪些细胞进训练集、验证集、测试集 | `scvi.model.base.BaseModelClass` | 已跑通 |
| `cards/dev/module.md` | 想读懂 scVI 这类模型内部怎么算（编码、解码、损失），或者要自己写一个新概率模型的 module | `scvi.module.base.BaseModuleClass` | 已跑通 |

## 安装与版本（`project`）

| 卡片 | 什么时候用 | 类 | 试跑 |
|---|---|---|---|
| `cards/project/install-and-versions.md` | 要新装或升级 scvi-tools、确认某个环境里是哪个版本，或者想知道旧环境 scvi_env（1.3.3）和新环境 scvi-new（1.5.3）在写法和行为上有什么不同 | `-` | 未运行 |
