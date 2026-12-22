---
tags: [skill-creator]
max_turns: 30
timeout_seconds: 900
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

我有 15 万个细胞，用 scvi.model.SCVI 的默认参数建模型，然后直接 model.train()，不写任何参数。它会训练多少轮？KL warmup 默认是多少轮，这对我的数据意味着什么？gene_likelihood 默认是什么，有哪些可选值？如果我想看验证集的 loss 曲线要怎么写？请把回答写到 answer.md，每一条都说明依据来自哪里。
