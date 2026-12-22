# 速查卡 / Quick-reference cards

一张卡对应一个模型或一类任务：什么时候用、输入要求、最小可运行的代码骨架、结果在哪里、要点、出处。
卡片是写代码和回答问题时最先读的东西；需要更多细节时再去读它列出的 reference。

## 文件位置

`cards/<category>/<id>.md`。类别固定为：

| category | 内容 |
|---|---|
| `data-prep` | 读入、合并、登记数据，各类数据的预处理 |
| `integration` | 整合、去批次、参考图谱、参考映射 |
| `annotation` | 细胞类型注释和标签迁移 |
| `differential` | 差异表达、差异丰度、样本或条件之间的比较 |
| `qc` | 双细胞、环境 RNA |
| `multimodal` | CITE-seq、RNA + ATAC |
| `atac-methylation-cytometry` | scATAC、甲基化、流式 |
| `other-scrna` | 其他 scRNA 模型 |
| `training` | 训练参数、早停、调参、模型评估 |
| `saving-sharing` | 保存、读取、缩小数据、模型库、公开图谱模型 |
| `scale` | 内存放不下的大数据 |
| `r` | 在 R 里使用 |
| `dev` | 内部结构和自定义模型 |
| `project` | 安装、版本差别、常见问题 |

## 卡片格式（必须严格遵守，页面生成脚本按它解析）

文件开头是一个元数据块，然后是四个固定标题的小节。

```markdown
---
id: scvi
title: scVI：整合与去批次
category: integration
class: scvi.model.SCVI
zh: 一句话，什么情况下用它
en: One sentence saying when to use it
input: 一句话，输入数据要满足什么
version: 教程最后运行的 scvi-tools 版本，取自 reference 文件开头的注释；没有写就填“页面未注明”
tested: "yes | 用什么数据、哪个版本、跑到哪一步"
sources:
  - references/tutorials/scrna/harmonization.md
  - references/api/scvi.model.SCVI.md
---

## 最小骨架

（一个或几个 python 代码块）

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|

## 要点

- 每条一行，句末括号里写出处文件。

## 文档没说的

- 文档没有解释的设置、实测发现的问题、自己的提醒。没有就写“无”。
```

规则：

1. **元数据块**里每个键占一行（`sources` 除外，它是一个列表）。值里有冒号或引号时，整个值用双引号括起来。
   `tested` 以 `yes |` 或 `no |` 开头，后面写说明；没有运行过就写 `no |` 加原因。`class` 没有对应的类时填 `-`。
2. **最小骨架**里的模型相关代码（`setup_anndata`、建模型、`train`、取结果）从 reference 里原样取，只换变量名和列名，
   不改参数。风格和 SKILL.md 的模板一致：参数用大写名字放在最前面，一块只做一件事，
   每块开头三行注释 `# Step:` / `# Input:` / `# Output:`，注释用英文。总长度尽量不超过 45 行。
   R 的卡片用 r 代码块。
3. **输出**表列出最常用的 3 到 6 个调用。
4. **要点** 3 到 7 条，只写文档里有的内容：页面上的 Important、Note、Warning，非默认参数和页面给的理由，适用范围和局限。
5. **文档没说的**：页面只给了参数而没有理由时在这里写明“页面没有解释”；实测和文档不一致的地方写“（实测）”；
   自己的提醒要写明是提醒。不要把推测写进“要点”。
6. 正文用中文，术语和代码保持英文原样。不用比喻。
