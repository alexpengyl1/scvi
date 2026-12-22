# scvi

scvi-tools 的速查手册，做成一个 Claude skill：按任务整理的速查卡，加上官方文档的本地副本。

A handbook for scvi-tools packaged as a Claude skill: task cards plus a local copy of the official documentation.

这是非官方的整理，与 scvi-tools 开发团队无关。

This is an unofficial collection and is not affiliated with the scvi-tools developers.

## 里面有什么 / What is inside

| 路径 / Path | 内容 / Content |
|---|---|
| `SKILL.md` | 入口：使用规则、任务到卡片的对照、检查清单、文档和实际行为不一致的地方。 Entry point: usage rules, task-to-card list, checklist, places where the docs and the actual behaviour differ. |
| `cards/` | 62 张速查卡，分 14 个类别。每张卡：什么时候用、输入要求、最小代码骨架、结果存在哪里、文档里的要点、文档没说的。 62 cards in 14 categories. Each card: when to use it, required input, a minimal code skeleton, where results are stored, key points from the docs, and what the docs leave out. |
| `references/code/` | 55 篇教程的纯代码版。 Code-only versions of 55 tutorials. |
| `references/tutorials/` | 55 篇教程：代码原样，文字输出截短，图省略。 55 tutorials: code verbatim, text output shortened, figures omitted. |
| `references/user-guide/` | 44 个用户指南页面：模型、背景知识、用法专题。 44 user guide pages: models, background, use cases. |
| `references/api/` | 51 个类和函数的签名与文档字符串。 Signatures and docstrings of 51 classes and functions. |
| `references/project/` | 安装、FAQ、更新日志、引用方式。 Installation, FAQ, changelog, citation. |
| `scripts/` | 重新生成 references、卡片索引和速查页面的脚本。 Scripts that rebuild the references, the card index and the handbook page. |
| `assets/handbook/` | 速查页面的模板。 Template of the handbook page. |
| `evals/` | 三个测试用例。 Three test cases. |

## 版本 / Versions

- 整理日期 2026-12-22，文档来源 <https://docs.scvi-tools.org/en/latest/>。
- 教程大多最后运行于 scvi-tools 1.5.2；API 和试跑用的是 1.5.3。

Built on 2026-12-22 from <https://docs.scvi-tools.org/en/latest/>. Most tutorials were last run on scvi-tools 1.5.2; the API files and the test runs use 1.5.3.

## 试跑情况 / What was test-run

62 张卡里有 46 张的代码骨架在 scvi-tools 1.5.3 上用模拟数据跑过，训练只跑几轮。这说明代码能运行，不说明结果好坏。
其余 16 张需要下载模型、缺少的包、R、NVIDIA 显卡或云端数据，没有完整运行。每张卡的 `tested` 一行写明跑了什么、没跑什么。

The skeletons of 46 of the 62 cards were run on synthetic data with scvi-tools 1.5.3, training for a few epochs only. This shows that the code runs and says nothing about the quality of results.
The other 16 need model downloads, missing packages, R, an NVIDIA GPU or cloud data and were not run in full. The `tested` line of each card states what was and was not run.

## 安装 / Install

```bash
git clone https://github.com/alexpengyl1/scvi.git ~/.claude/skills/scvi
```

`SKILL.md` 里“运行环境”一节写的是整理者自己电脑上的 conda 环境，换电脑后按实际情况改。

The "运行环境" (environment) section of `SKILL.md` describes the conda environments on the author's own computer; change it to match yours.

## 速查页面 / Handbook page

生成一个可以搜索的网页（卡片和教程代码），`preview.html` 可以直接从硬盘打开：

Build a searchable page of the cards and the tutorial code; `preview.html` opens straight from disk:

```bash
python -I scripts/build_handbook_page.py . handbook --inline
```

## 更新 / Updating

文档更新后重新生成 references 的命令在 `SKILL.md` 的“更新这个 skill”一节。卡片不会自动更新。

The commands that rebuild the references after a documentation update are in the "更新这个 skill" section of `SKILL.md`. The cards are not updated automatically.

## 不包括 / Not included

空间模型（DestVI、Tangram、resolVI、scVIVA、gimVI、Stereoscope、Cell2location、DiagVI）和 scGen 的教程在别的网站，不在这里；网址列在 `references/INDEX.md` 末尾。

The tutorials for the spatial models (DestVI, Tangram, resolVI, scVIVA, gimVI, Stereoscope, Cell2location, DiagVI) and for scGen live on other sites and are not included; the addresses are at the end of `references/INDEX.md`.

## 来源与许可 / Sources and licence

`references/` 里的内容取自 [scverse/scvi-tools](https://github.com/scverse/scvi-tools) 和 [scverse/scvi-tutorials](https://github.com/scverse/scvi-tutorials)，两者都以 BSD 3-Clause 许可发布。卡片里的代码骨架也取自这些教程。详见 [NOTICE.md](NOTICE.md)。

The content of `references/` comes from [scverse/scvi-tools](https://github.com/scverse/scvi-tools) and [scverse/scvi-tutorials](https://github.com/scverse/scvi-tutorials), both released under the BSD 3-Clause licence. The code skeletons on the cards are also taken from these tutorials. See [NOTICE.md](NOTICE.md).
