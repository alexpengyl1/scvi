---
tags: [skill-creator]
max_turns: 30
timeout_seconds: 900
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

我有 6 个供者的 10x scRNA-seq 数据，3 个对照、3 个照射后，每个供者一个 h5ad 文件（donor1.h5ad 到 donor6.h5ad），已经做完 QC，原始 count 在 .X，obs 里有 donor 和 condition 两列。请用 scVI 把它们整合起来，然后聚类、画 UMAP。把完整脚本写成 integrate_scvi.py，再写一个 answer.md 告诉我：batch_key 该用哪一列、为什么；整合结果存在 adata 的哪里；我怎么判断整合得好不好。数据文件现在不在这台电脑上，不需要真的运行训练。
