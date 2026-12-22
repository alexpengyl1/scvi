---
tags: [skill-creator]
max_turns: 30
timeout_seconds: 900
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

我想用手上 8 个已经注释好的样本（合并在 ref.h5ad，原始 count 在 layers['counts']，obs 有 sample 和 cell_type）建一个参考图谱。以后每来一批新样本（比如 new_batch.h5ad，没有注释），我想直接映射进去并得到每个细胞的预测类型，不想每次把全部数据重新训练。请把建参考模型和映射新样本的完整代码分别写成 build_reference.py 和 map_query.py，并在 answer.md 里说明哪些参数必须在建参考模型时就定好、映射时有什么要注意的。数据文件现在不在这台电脑上，不需要真的运行训练。
