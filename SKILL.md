---
name: scvi
description: scvi-tools 全部模型和任务的速查手册与代码模板，内含官方文档的本地副本。覆盖：整合与去批次（scVI、scANVI、sysVI）、参考图谱与参考映射（scArches、模型库、人肺图谱、CELLxGENE）、细胞类型注释与标签迁移（scANVI、CellAssign）、差异表达与样本比较（differential_expression、MrVI、contrastiveVI）、双细胞与环境 RNA（Solo、scAR）、CITE-seq 与多模态（totalVI、MultiVI、TotalANVI）、scATAC、甲基化、流式（PeakVI、PoissonVI、scBasset、MethylVI、CytoVI）、训练参数与调参、保存与读取、大数据加载、在 R 里使用。A quick-reference handbook and code templates for every scvi-tools model and task, with a local copy of the official documentation. 只要用户提到 scVI、scANVI、scvi-tools、scArches、totalVI、MultiVI、MrVI、PeakVI、Solo、scAR、整合、去批次、batch correction、integration、图谱、atlas、参考映射、reference mapping、标签迁移、label transfer、X_scVI、setup_anndata、get_latent_representation，或者问 scvi-tools 的任何参数、默认值、报错、该用哪个模型，都先用这个 skill 读对应的速查卡，不要凭记忆回答。
---

# scvi-tools 速查手册 / scvi-tools handbook

## 这个 skill 是什么

scvi-tools 官方文档的本地副本，加上按任务整理好的速查卡。目的有两个：以后不用重新读文档；写代码和回答时直接从卡片取，更快也更准。

| 部分 | 内容 | 什么时候读 |
|---|---|---|
| `cards/<类别>/<id>.md` | 62 张速查卡。每张卡：什么时候用、输入要求、最小代码骨架、输出存在哪里、文档里的要点、文档没说的（含实测发现的问题） | **最先读**。大多数请求读一张卡就够 |
| `cards/INDEX.md` | 所有卡片的总表 | 下面的清单里找不到合适的卡时 |
| `references/code/` | 55 篇教程的纯代码版（只有标题和代码） | 卡片的骨架不够，需要教程里更多步骤时 |
| `references/tutorials/` | 55 篇教程的完整版（代码原样，文字输出截短） | 需要页面上的解释、输出或提示框时 |
| `references/user-guide/` | 每个模型的数学和代码对应、背景知识、用法专题 | 要讲原理或查某个变量的含义时 |
| `references/api/` | 51 个类和函数的签名与文档字符串（1.5.3） | 查某个参数的含义和默认值时 |
| `references/project/` | 安装、FAQ、更新日志、引用方式 | 安装、报错、版本差别 |
| `references/INDEX.md` | 教程和指南文件的总表 | 按标题或标签找原始页面 |

构建信息：2026-12-22，文档 `https://docs.scvi-tools.org/en/latest/`，教程大多最后运行于 1.5.2，API 和试跑用的是 1.5.3。

## 使用规则

1. **先读卡片。** 在下面的“任务 → 卡片”里找到对应的卡，读它，再写代码或回答。卡片里的骨架取自教程，
   大部分已经在 scvi-tools 1.5.3 上用模拟数据跑通（每张卡的 `tested` 一行写明跑了什么、没跑什么）。
   原样使用骨架时不必重读教程，也不必再试跑一遍。
2. **不够再往下读，而且只读需要的那一段。** 顺序是：卡片 → `references/code/` → `references/tutorials/` → 用户指南和 API。
   先用 Grep 找到小节、函数名或参数再读。`references/api/` 的文件每个有几万字符，一定先 Grep 方法名（例如 `### train`）。
3. **写明出处。** 回答里说清楚代码和说法出自哪张卡、哪篇教程或哪个页面。
4. **文档没说的就说没说。** 很多教程只给了参数而没有理由，卡片的“文档没说的”一节已经标出来。
   不要替文档补理由。卡片里标“（实测）”的是运行时观察到的行为，标“提醒”的是整理者的意见，引用时保持这个区分。
5. **改代码时只换变量名和列名。** 模型参数保持和卡片一致；要改参数时说明改了什么、依据是什么。
6. **代码风格**遵守 readable-coding skill 和 pysc 的约定：参数放在顶部，一块只做一件事，
   每块开头三行注释 `# Step:` / `# Input:` / `# Output:`，注释用英文。
7. **和 pysc 的分工。** QC、常规聚类注释、其他下游分析的模板在 pysc；这个 skill 负责 scvi-tools 本身。

## 运行环境（这台电脑）

- conda 环境 `scvi-new`：Python 3.13，scvi-tools 1.5.3，scanpy 1.13.1，anndata 0.14.0，mudata 0.4.2，leidenalg，scikit-misc，pynndescent，pooch。
  先确认版本：`conda run -n scvi-new python -c "import scvi; print(scvi.__version__)"`。
- 旧环境 `scvi_env`、`omicverse`、`spyder` 里是 scvi-tools 1.3.3（Python 3.10，不能原地升级到 1.5）。两个版本的差别见 `cards/project/install-and-versions.md`。
- `scvi-new` 里**没有装**的包，用到时先告诉用户，得到同意再装：`scib-metrics`（整合评估）、`huggingface_hub`（模型库）、
  `muon`、`scrublet`、`ray` 和 `hyperopt`（autotune）、`captum`（scANVI 的基因归因）、`scvelo` 和 `velovi`、`drvi-py`、`plotnine`、
  `genomepy`（scBasset）、`readfcs` 和 `fcswrite`（CytoVI 读写 FCS）、`lamindb`、`tiledbsoma`、`cellxgene_census`、`annbatch`、`boto3`、`mlflow`。
- GPU：这台 Mac 上 `model.train()` 默认（`accelerator="auto"`）用 CPU；写 `accelerator="mps"` 才用 Apple GPU（实测，两者都能跑）。

## 任务 → 卡片

先在这里找卡片。每行是一张卡和它适用的情况。

<!-- cards:start -->
**准备数据**
- `cards/data-prep/load-and-register.md`：手上有几个数据集，要读成 AnnData 或 MuData、合并、保留 count，再用 setup_anndata / setup_mudata 登记给模型
- `cards/data-prep/preprocess-by-data-type.md`：训练模型之前，按数据类型做选基因、过滤 peak、合并蛋白 panel、给单模态数据补空 modality

**整合与图谱**
- `cards/integration/quick-start-workflow.md`：第一次用 scvi-tools，或者要一份从预处理到差异表达的完整基本流程；所有模型的接口都是这一套
- `cards/integration/reference-mapping-scarches.md`：已经有一个在参考数据上训练的模型，之后拿到新样本，要把它们放进同一个潜空间而不改动参考细胞的位置；用 scANVI 时还能预测新样本的细胞类型
- `cards/integration/scanvi-integration.md`：数据已经有细胞类型标签（全部或一部分），想在 scVI 之上得到更保留生物学差异的潜空间，并用 scib-metrics 比较几种整合结果
- `cards/integration/scvi.md`：所有数据都在手上，要把多个样本或批次整合到同一个潜空间，再聚类、画 UMAP
- `cards/integration/sysvi-strong-batch.md`：要整合的数据之间批次效应很强（跨物种、跨技术如细胞和细胞核、原代组织和体外模型），普通 scVI 整合不好时用

**注释与标签迁移**
- `cards/annotation/cellassign.md`：没有带标签的单细胞参考数据，只知道每种细胞类型有哪些 marker 基因，要把细胞分到事先定好的几种类型里
- `cards/annotation/interpretability-ig.md`：scANVI 已经能预测细胞类型，想知道模型是靠哪些基因做出判断的（全部细胞或某一类细胞）
- `cards/annotation/label-transfer-tabula-muris.md`：一份数据有完整的细胞类型标签，另一份没有，两份都在手上，要一起整合并把标签迁移到没标签的那份（de novo 整合，不是参考映射）
- `cards/annotation/scanvi-classifier-options.md`：用 scANVI 做注释时要决定分类器用默认的 MLP 还是线性层，要看分类损失、校准误差、准确率的曲线和验证集混淆矩阵，或者要解释旧版本（1.1.0 之前）结果为什么差
- `cards/annotation/seed-labeling.md`：没有带标签的参考数据，只能靠 marker 基因挑出每种类型里最有把握的少数细胞当种子，再让 scANVI 把标签传给全部细胞

**差异分析与样本比较**
- `cards/differential/contrastivevi.md`：有对照细胞和处理（扰动、疾病）细胞，处理细胞的分群被细胞周期这类两组共有的变化盖住时用
- `cards/differential/de-scvi.md`：已经有（或准备训练）scVI 模型，要比较两群细胞、每群对其余，或者在每个细胞类型内比较两个条件
- `cards/differential/mrvi-sample-level.md`：有很多样本或供者，要在单细胞分辨率上看样本怎样分组、某个样本层面的协变量（疾病状态、处理）在哪些细胞里改变了表达或丰度
- `cards/differential/normalized-expression-transform-batch.md`：要从训练好的模型取基因层面的标准化表达，或者要一个去掉批次效应的表达矩阵来画图、跨批次比较

**质控：双细胞与环境 RNA**
- `cards/qc/scar-ambient-rna.md`：液滴法数据里要去掉环境 RNA 的信号，得到去噪后的 count 矩阵；手上有未过滤的全部液滴（raw_feature_bc_matrix）
- `cards/qc/solo-doublets.md`：已经有（或反正要训练）scVI 模型，要给每个细胞一个双细胞概率；数据很大时也适用

**多模态**
- `cards/multimodal/cite-plus-scrna-integration.md`：一部分数据集是 CITE-seq、另一部分只有 RNA（或蛋白面板不同），所有数据都在手上，要整合到同一个潜空间并给没测蛋白的细胞补出蛋白表达
- `cards/multimodal/multivi.md`：有配对的 RNA + ATAC（multiome）数据，还想把只有 RNA 或只有 ATAC 的数据并进同一个潜空间，并给单模态细胞补出另一个模态
- `cards/multimodal/totalanvi.md`：CITE-seq 数据里只有一部分细胞有类型标签，要给其余细胞预测类型，同时补缺失的蛋白、比较样本之间的细胞丰度
- `cards/multimodal/totalvi-cite-seq.md`：同一批细胞同时测了 RNA 和表面蛋白（CITE-seq），要得到联合潜空间、去噪后的 RNA 和蛋白，以及基因和蛋白一起的差异表达
- `cards/multimodal/totalvi-reference-mapping.md`：已有 CITE-seq 参考，要把新的 CITE-seq（蛋白可以更少）或只有 RNA 的 query 映射进去，转移细胞类型标签，或补出 query 没测的蛋白

**ATAC、甲基化、流式**
- `cards/atac-methylation-cytometry/cytovi-multi-panel.md`：同一批样本用了两个只有部分 marker 相同的抗体面板，要整合起来、补出各面板没测的 marker、把一个面板的注释迁移到另一个，并找出和疾病分组相关的细胞状态
- `cards/atac-methylation-cytometry/cytovi-quick-start.md`：流式、质谱流式或 CITE-seq 的蛋白表达数据来自多个批次，要得到去批次的潜空间和校正后的 marker 表达，再聚类注释
- `cards/atac-methylation-cytometry/methylvi.md`：单细胞亚硫酸氢盐测序数据来自不同的实验方案或批次，要整合到同一个潜空间；有部分细胞标签时可以用 methylANVI 预测其余细胞
- `cards/atac-methylation-cytometry/peakvi.md`：只有 scATAC-seq 的细胞 × peak 矩阵，要降维、聚类、去批次，并找出各簇特有的开放区域
- `cards/atac-methylation-cytometry/poissonvi.md`：scATAC-seq 想保留定量信息而不是二值化，用 fragment count 做降维、聚类和差异可及性
- `cards/atac-methylation-cytometry/scbasset.md`：scATAC-seq 想用每个 peak 的 DNA 序列来学细胞表示（可以同时去批次），并按 motif 给每个细胞算转录因子活性

**其他 scRNA 模型**
- `cards/other-scrna/amortized-lda.md`：想不依赖参考数据找出基因模块（主题），并得到每个细胞在各主题上的比例时用
- `cards/other-scrna/autozi.md`：想逐个基因（或逐个基因和细胞类型）判断它的零是否多于负二项分布能解释的程度时用
- `cards/other-scrna/decipher.md`：要把不同条件（如正常对扰动）的样本放在一起分析，想要一个能直接画出来、可解释的二维表示，再配一个保留更多细胞状态信息的表示时用
- `cards/other-scrna/drvi.md`：想要整合后的潜空间里每个维度各自对应一个可解释的变化方向（细胞身份、通路、应激等），并把维度和基因联系起来时用
- `cards/other-scrna/joint-embedding-scvi.md`：数据里有很大一部分低 UMI 细胞，不想在质控时全部丢掉，同时又有足够多的高 UMI 细胞时用
- `cards/other-scrna/linear-decoder-ldvae.md`：想知道每个潜变量维度和哪些基因一起变化，需要一个可解释的因子载荷矩阵时用
- `cards/other-scrna/velovi.md`：已经有 spliced 和 unspliced 两层数据并做完 scVelo 的预处理，要估计 velocity、latent time、动力学速率，并想知道 velocity 方向的不确定性时用
- `cards/other-scrna/vivs.md`：想知道哪些基因在扣除其他所有基因的信息之后，仍然和一个外部量（空间邻域的细胞组成、蛋白表达等）有关，并且要有 FDR 控制的 p 值时用

**训练与评估**
- `cards/training/autotune.md`：想自动搜索 n_hidden、n_layers、学习率等超参数，按验证损失或按 scib-metrics 的整合分数挑最好的一组
- `cards/training/early-stopping-callbacks.md`：想让训练在验证指标不再变好时自动停下，或者想在训练过程中保存指标最好的那个模型
- `cards/training/model-criticism.md`：模型训练完，想知道它生成的表达能不能用于下游，或者想比较两个模型哪个拟合得更好
- `cards/training/multi-gpu.md`：服务器上有多块 NVIDIA GPU，数据大，想用多块 GPU 一起训练来缩短时间
- `cards/training/train-options-and-curves.md`：要定训练轮数、batch 大小、用哪种设备、训练集和验证集的比例，或者要画训练和验证曲线判断欠拟合、过拟合
- `cards/training/training-configuration.md`：想把训练设置写成可以保存、复用的配置对象，而不是零散的 plan_kwargs 和 trainer 关键字参数

**保存、模型库、公开图谱**
- `cards/saving-sharing/cellxgene-census-model.md`：想用 CELLxGENE Census 上训练好的 scVI 模型和它的 minified 数据，直接看潜空间、做差异表达，不自己下载全部 count 重新训练
- `cards/saving-sharing/hub-download.md`：想直接用别人在 Hugging Face 上发布的 scvi-tools 预训练模型（例如公开图谱的模型），不自己从头训练
- `cards/saving-sharing/hub-upload.md`：想把训练好的模型发布到 Hugging Face 供别人下载；注意默认会连同数据一起上传
- `cards/saving-sharing/minification.md`：模型已经训练好，想把随模型保存或分享的数据变小（例如上传模型库之前），之后只做不需要原始 count 的分析
- `cards/saving-sharing/query-hlca.md`：有新的肺单细胞样本，想映射到 HLCA 公开图谱上，并借图谱的各级注释给自己的细胞打标签
- `cards/saving-sharing/save-and-load.md`：模型训练完要存到硬盘，之后在新的会话里读回来继续取结果、做参考映射或用来初始化 scANVI
- `cards/saving-sharing/tahoe100m-hub-model.md`：想在 Tahoe-100M 药物扰动数据上直接用已发布的 scVI 模型看潜空间、比较药物处理与对照，不自己处理 1 亿细胞

**大数据**
- `cards/scale/annbatch.md`：数据已经是一个或多个 h5ad 文件，想留在磁盘上训练（文档说可到 TB 级），又想保持和 setup_anndata 一样的写法
- `cards/scale/anncollection.md`：有几个 h5ad 文件，想用 backed 模式留在磁盘上，照平常的 setup_anndata 流程训练（教程用 scANVI）
- `cards/scale/census-tiledb.md`：数据在 CELLxGENE Census（TileDB-SOMA 格式）里，细胞数超过内存，要一边从查询里取 minibatch 一边训练 scVI 或 scANVI
- `cards/scale/lamin.md`：数据是多个 AnnData 文件，登记成 LaminDB 的 Collection，要不合并读进内存就训练 scVI 或 scANVI

**在 R 里用**
- `cards/r/peakvi-in-r.md`：scATAC 数据在 R 的 Signac / Seurat 对象里，想用 PeakVI 降维和做差异可及性，并用 scANVI 从带注释的 scRNA 数据迁移细胞类型标签
- `cards/r/python-in-r-basics.md`：要在 R 里调用 scvi-tools，先弄清 R 对象和 Python 对象怎么互相转换、怎么调用 Python 的函数、怎么把 Seurat 对象转成 AnnData
- `cards/r/scvi-in-r.md`：分析主要在 R（Seurat）里做，只想借 scVI 做整合、取潜空间和差异表达，再把结果放回 Seurat 对象
- `cards/r/totalvi-in-r.md`：CITE-seq 数据在 R 的 SingleCellExperiment 里（Bioconductor 流程），想用 totalVI 得到同时包含 RNA 和蛋白信息的低维表示，再回到 scater / scran 聚类和画图

**内部结构**
- `cards/dev/data-registration.md`：想知道 setup_anndata 往 adata 里写了什么、registry 里存了什么、新数据怎样沿用已有的登记，或者要给自己的模型写 setup_anndata、单独使用数据加载器
- `cards/dev/model-class.md`：要把一个 module 包成像 scvi.model.SCVI 那样能 setup_anndata、train、save、load、取结果的模型类，或者想自己指定哪些细胞进训练集、验证集、测试集
- `cards/dev/module.md`：想读懂 scVI 这类模型内部怎么算（编码、解码、损失），或者要自己写一个新概率模型的 module

**安装与版本**
- `cards/project/install-and-versions.md`：要新装或升级 scvi-tools、确认某个环境里是哪个版本，或者想知道旧环境 scvi_env（1.3.3）和新环境 scvi-new（1.5.3）在写法和行为上有什么不同
<!-- cards:end -->

几个常见情况的走法：

| 情况 | 读哪些卡 |
|---|---|
| 所有数据都在手上，整合、去批次、聚类 | `integration/scvi`；有标签时再读 `integration/scanvi-integration` |
| 建参考图谱，以后映射新样本 | `integration/reference-mapping-scarches`（参考模型从一开始就要按它的参数训练） |
| 把自己的数据映射到公开图谱 | `saving-sharing/query-hlca`、`saving-sharing/hub-download` |
| 比较对照和处理、不同供者 | `differential/de-scvi`、`differential/mrvi-sample-level` |
| 训练不正常、想看曲线或改轮数 | `training/train-options-and-curves`、`training/early-stopping-callbacks` |

## 检查清单

写完或拿到 scvi-tools 代码后逐条核对。括号里是依据。

1. **输入是原始 count。** `setup_anndata` 的 `layer` 指向整数 count。非整数只有确实是伪 count（如 SoupX 校正后）时才可以（`tutorials/quick_start/api_overview.md`）。
   例外：sysVI 要 log 标准化后的数据，CytoVI 要变换后的强度，VeloVI 要平滑后的 spliced 和 unspliced。
2. **改动 adata 之后重新 `setup_anndata`**，再建模型（同上）。
3. **`batch_key` 只放最主要的技术因素**，其余技术因素放 `categorical_covariate_keys`。想保留的生物学因素不要放进去（`project/faq.md`、`api/scvi.model.SCVI.md`）。
4. **批次和要比较的条件不能完全重合。** 这一条是提醒，文档没有专门讲。
5. **高变基因** 1,000 到 10,000 个，视数据而定；参考映射时只在 reference 上选（`api_overview.md`、`scarches_scvi_tools.md`）。
6. **邻居图用 z**：`sc.pp.neighbors(adata, use_rep="X_scVI")`。
7. **UMAP 只做定性观察**；整合质量同时看批次混合和生物学保留两类指标（`api_overview.md`、`harmonization.md`）。
8. **保存模型。** 训练结果在模型对象里，不在 adata 里；scvi-tools 的方法只返回结果，`obsm["X_scVI"]` 这些是自己赋值存进去的。

## 文档和实际行为不一致的地方（1.5.3）

这些都来自卡片的试跑记录，细节在括号里的卡片。写代码时优先按实测的行为。

| 文档的写法或说法 | 实际情况 |
|---|---|
| `gene_likelihood="negative_binomial"` | scVI 在 `train()` 报 `UnboundLocalError`；MultiVI 不报错，但 RNA 的重建损失一直是 0。都要写 `"nb"`（`integration/scvi`、`multimodal/multivi`） |
| 默认每轮都在验证集上评估 | 直接 `train()` 不记录验证集指标；要写 `check_val_every_n_epoch=1` 或打开早停（`training/train-options-and-curves`） |
| `TrainerConfig(early_stopping=True)`、`TrainerConfig(max_epochs=...)` | 单独写在 config 里不起作用，要写在 `model.train(...)` 里（`training/training-configuration`） |
| 找到 GPU 就会用 | 这台 Mac 上默认用 CPU，要写 `accelerator="mps"`（`training/train-options-and-curves`） |
| `get_normalized_expression()` | 默认 `n_samples=1`，两次调用结果不同；不加 `transform_batch` 不去批次；`transform_batch` 要求登记过 `batch_key`（`differential/normalized-expression-transform-batch`） |
| “每个细胞类型内比较两个条件”的示例 | 没写 `mode`，走 `"vanilla"`，结果里没有 `lfc_mean`；要这些列需加 `mode="change"`。LFC 的方向是 `idx1` 减 `idx2`（`differential/de-scvi`） |
| `SCAR.get_ambient_profile(adata=adata, ...)` | 报 `TypeError`，`adata` 要按位置传（`qc/scar-ambient-rna`） |
| `CellAssign(..., size_factor_key=...)`、`model.predict(adata)` | 都报错；`size_factor_key` 写在 `setup_anndata` 里，`predict()` 不带参数（`annotation/cellassign`） |
| 参考映射后 reference 的 z 不变 | scVI、scANVI、totalVI 成立；sysVI 的 reference 会移动（`integration/sysvi-strong-batch`） |
| 参考模型要用 scArches 的参数 | `load_query_data` 不检查，参考模型用默认参数训练也不报错不警告（`integration/reference-mapping-scarches`） |
| `create_criticism_report(model)` | 必须给 `save_folder`，否则报错（`training/model-criticism`） |
| PeakVI 的 `effect_size` | 是 group2 减 group1；PoissonVI 的 `emp_effect` 方向相反（`atac-methylation-cytometry/peakvi`、`poissonvi`） |
| 版本之间互相读取 | 1.3.3 保存的模型能在 1.5.3 里读；1.5.3 保存的模型在 1.3.3 的环境里读不了（`project/install-and-versions`） |

## 默认值速查（1.5.3，出自 `references/api/`）

| 项目 | 默认值 |
|---|---|
| `SCVI(...)` | `n_hidden=128, n_latent=10, n_layers=1, dropout_rate=0.1, dispersion='gene', gene_likelihood='zinb'` |
| 测序深度 | `use_observed_lib_size=True`，用交给模型的那些基因的 count 之和 |
| 协变量去向 | `encode_covariates=False`（只进解码器）；`TOTALVI` 的模块默认 `True` |
| `train()` | `batch_size=128`，`early_stopping=False`，默认切出约 10% 做验证集但不在上面评估 |
| 训练轮数 | `get_max_epochs_heuristic`：20,000 个细胞以内 400 轮，之后是 20000 ÷ 细胞数 × 400 |
| KL 权重 | `n_epochs_kl_warmup=400`，从 0 线性升到 1；用 `plan_kwargs={"n_epochs_kl_warmup": ...}` 改 |
| 优化器 | Adam，`lr=0.001`，`weight_decay=1e-06` |
| `differential_expression` | `mode='vanilla'`，`delta=0.25`；文档推荐 `mode="change"` |
| `gene_likelihood` 的取值 | `'zinb'`、`'nb'`、`'poisson'`、`'normal'` |

由训练轮数和 KL 权重两行可以推出（推论，不是文档原话）：细胞数很多时默认轮数少于 400，训练结束时 KL 权重没有升到 1；
15 万个细胞是 53 轮，最后一轮的权重是 0.13（实测）。

## 结果存在哪里

| 位置 | 内容 | 由谁写入 |
|---|---|---|
| `layers["counts"]` | 原始 count | 自己保存 |
| `obs["_scvi_batch"]`、`obs["_scvi_labels"]`、`uns["_scvi_uuid"]`、`uns["_scvi_manager_uuid"]` | 登记标记 | `setup_anndata`；query 是 `load_query_data` |
| `obsm["X_scVI"]`、`obsm["X_scANVI"]` | z，每个细胞一行 | 自己赋值 |
| `obsp["distances"]`、`obsp["connectivities"]`、`uns["neighbors"]` | 邻居图 | `sc.pp.neighbors` |
| `obs["leiden"]`、`uns["leiden"]` | 聚类 | `sc.tl.leiden` |
| `obsm["X_umap"]`、`uns["umap"]` | 二维坐标 | `sc.tl.umap` |
| `obs["predictions_scanvi"]` | 预测的细胞类型 | `predict()` 后自己赋值 |
| 不在 adata 里 | 模型权重（`model.save`）、训练曲线（`model.history`）、评估分数、差异表达结果（返回的表） | |

## 不在这里的内容

空间模型（DestVI、Tangram、resolVI、scVIVA、gimVI、Stereoscope、Cell2location、DiagVI）的教程在 scviva-tools 网站，
scGen 的在 pertpy 网站。网址列在 `references/INDEX.md` 末尾，需要时再去读，读之前告诉用户这部分不在本地副本里。

## 速查页面

同样的卡片和教程代码有一个可以搜索的网页版，给用户自己翻看：见本文件末尾“速查页面的地址”。
卡片改动之后要重新生成页面并更新它。

## 更新这个 skill

文档更新后，在 skill 文件夹里依次运行（会覆盖旧文件）：

```bash
python -I scripts/build_references.py .
```

```bash
conda run -n scvi-new python scripts/build_api_reference.py .
```

```bash
python -I scripts/build_code_digests.py .
```

```bash
python -I scripts/build_card_index.py .
```

前三条重新生成教程、指南、API 和纯代码版。第四条检查所有卡片的格式，重写 `cards/INDEX.md` 和本文件里的卡片清单。
卡片本身不会自动更新：文档有变化时，对照新的 reference 修改受影响的卡片，并重新试跑骨架。卡片的格式见 `cards/README.md`。

生成速查页面（输出文件夹里会有 `index.html`、`cards.json`、`code.json`）：

```bash
python -I scripts/build_handbook_page.py . <输出文件夹>
```

更新之后把上面“构建信息”“运行环境”“默认值速查”里的日期和版本改成新的。

## 速查页面的地址

https://claude.ai/artifact/KEcqQ6YNKVCKzGedkkiAhT （artifact 的 slug 是 `93ab3fa7-dff5-4c07-aec9-f722cc8d41e6`，只有用户自己能看到）。

更新页面：重新运行 `build_handbook_page.py`，再把输出文件夹里的 `index.html`、`cards.json`、`code.json` 发布到这个 slug 上。
