---
id: velovi
title: veloVI：RNA velocity 的变分推断（带不确定性）
category: other-scrna
class: scvi.external.VELOVI
zh: 已经有 spliced 和 unspliced 两层数据并做完 scVelo 的预处理，要估计 velocity、latent time、动力学速率，并想知道 velocity 方向的不确定性时用
en: Spliced and unspliced layers are available and preprocessed the scVelo way, and you want velocities, latent time, kinetic rates and the uncertainty of velocity direction
input: layers 里有预处理后的 spliced 和 unspliced 两层（教程是 scVelo 的 moments：Ms、Mu），是连续值，不是原始 count
version: 页面未注明
tested: "yes | 模型部分：scvi.data.synthetic_iid（600 细胞，60 基因），自己造了两层 0 到 1 之间的连续值当作 Ms 和 Mu，scvi-tools 1.5.3 的 scvi.external.VELOVI，max_epochs 改成 3；骨架全部跑通。没有运行的部分：scVelo 预处理、velovi 包的 preprocess_data、scv.tl.velocity_graph、流线图、extrinsic uncertainty（这个环境没有 scvelo 和单独的 velovi 包）"
sources:
  - references/tutorials/scrna/velovi.md
  - references/user-guide/models/velovi.md
  - references/api/scvi.external.VELOVI.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
import numpy as np
import torch
from scvi.external import VELOVI

SPLICED_LAYER, UNSPLICED_LAYER = "Ms", "Mu"    # scVelo moments
LABELS_KEY = "clusters"
```

```python
# Step: register the two layers, build and train veloVI
# Input: adata after scVelo preprocessing, with layers["Ms"] and layers["Mu"]
# Output: trained model
VELOVI.setup_anndata(adata, spliced_layer=SPLICED_LAYER, unspliced_layer=UNSPLICED_LAYER)
vae = VELOVI(adata)
vae.train()
```

```python
# Step: write latent time, velocity and rates back into adata (function from the tutorial)
# Input: trained model
# Output: layers["velocity"], layers["latent_time_velovi"], layers["fit_t"], var["fit_*"]
def add_velovi_outputs_to_adata(adata, vae):
    latent_time = vae.get_latent_time(n_samples=25)
    velocities = vae.get_velocity(n_samples=25, velo_statistic="mean")
    t = latent_time
    scaling = 20 / t.max(0)
    adata.layers["velocity"] = velocities / scaling
    adata.layers["latent_time_velovi"] = latent_time
    adata.var["fit_alpha"] = vae.get_rates()["alpha"] / scaling
    adata.var["fit_beta"] = vae.get_rates()["beta"] / scaling
    adata.var["fit_gamma"] = vae.get_rates()["gamma"] / scaling
    adata.var["fit_t_"] = (
        torch.nn.functional.softplus(vae.module.switch_time_unconstr).detach().cpu().numpy()
    ) * scaling
    adata.layers["fit_t"] = latent_time.values * scaling.to_numpy()[np.newaxis, :]
    adata.var["fit_scaling"] = 1.0

add_velovi_outputs_to_adata(adata, vae)
```

```python
# Step: intrinsic uncertainty per cell, permutation score per gene
# Input: trained model, obs[LABELS_KEY]
# Output: obs["directional_*"] (log10), var["permutation_score"]
uncertainty_df, _ = vae.get_directional_uncertainty(n_samples=100)
for c in uncertainty_df.columns:
    adata.obs[c] = np.log10(uncertainty_df[c].values)
perm_df, _ = vae.get_permutation_scores(labels_key=LABELS_KEY)
adata.var["permutation_score"] = perm_df.max(1).values
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `vae.get_velocity(n_samples=25, velo_statistic="mean")` | DataFrame，细胞 × 基因的 velocity | `adata.layers["velocity"]`（除以 scaling 之后） |
| `vae.get_latent_time(n_samples=25)` | DataFrame，细胞 × 基因的 latent time | `adata.layers["latent_time_velovi"]` |
| `vae.get_rates()` | 字典：`beta`（剪接）、`gamma`（降解）、`alpha`、`alpha_1`（转录开、关状态）、`lambda_alpha`（切换速率） | `adata.var["fit_alpha"]` 等 |
| `vae.get_directional_uncertainty(n_samples=100)` | 每个细胞 velocity 方向的不确定性，5 列（`directional_cosine_sim_variance` 等） | `adata.obs[...]`（取 log10） |
| `vae.get_permutation_scores(labels_key=...)` | 基因 × 细胞类型的 permutation 分数 | `adata.var["permutation_score"]`（每行取最大） |
| `vae.get_latent_representation()` | 潜空间，默认 10 维 | `adata.obsm["X_velovi"]` |

## 要点

- veloVI 对成对的 spliced、unspliced 丰度建模，推断 latent time、每个基因的动力学速率、每个细胞的 velocity、表达拟合值和 velocity 的不确定性；velocity 有后验采样（`user-guide/models/velovi.md`）。
- 两层输入被当作预处理后的连续值，不是原始 count；它不是基于 count 的表达模型，不能代替 scVI 这类通用模型（`velovi.md`）。
- 教程的预处理顺序：`scv.pp.filter_and_normalize(adata, min_shared_counts=30)`、`sc.pp.log1p`、`sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)`、`sc.pp.pca(adata, n_comps=30)`、`sc.pp.neighbors(adata, n_pcs=30, n_neighbors=30)`、`scv.pp.moments(adata, n_pcs=None, n_neighbors=None)`，最后 `adata = preprocess_data(adata)`。代码注释说明：scvelo 0.3 起 `filter_and_normalize` 不再选高变基因、不再做 log；近邻图要由 scanpy 提供（`tutorials/scrna/velovi.md`）。
- 每个基因按诱导和抑制两个阶段的动力学建模，decoder 给出四种状态的混合权重：induction、induction steady state、repression、repression steady state；动力学解释是否成立取决于所选基因是否符合这个假设（`velovi.md`）。
- `get_latent_time` 和 `get_velocity` 都支持后验采样和只取部分基因；`get_state_assignment` 给出四种状态的概率，`get_expression_fit` 给出拟合的 spliced、unspliced 值（`velovi.md`）。
- `get_directional_uncertainty` 从后验采样 velocity，计算每个细胞方向上的不确定性；`get_permutation_scores` 把 spliced、unspliced 两层在细胞类型内打乱后和原数据的拟合作比较，得到基因 × 细胞类型的动力学分数（`velovi.md`）。

## 文档没说的

- 教程是从单独的 `velovi` 包导入的（`from velovi import VELOVI, preprocess_data`），还要 `scvelo`；这个环境两者都没有。骨架改用用户指南写的 `scvi.external.VELOVI`，模型相关的每一行在 1.5.3 上都能运行（实测）。`preprocess_data` 不在 scvi-tools 里（实测，`scvi/external/velovi/` 里没有这个函数）。
- 教程页面除了小节标题没有任何文字说明，也没有记录最后运行的版本；输出来自很旧的环境（Python 3.9）。`n_samples=25`、`n_samples=100`、`scaling = 20 / t.max(0)`、对不确定性取 log10 都没有解释。
- 1.5.3 里 `VELOVI.train` 的默认值是 `max_epochs=500, lr=0.01, weight_decay=0.01, batch_size=256, early_stopping=True`，默认就记录验证集指标（实测，函数签名和 `vae.history` 的键）。
- 形状：`get_state_assignment()` 返回的第一个元素是（细胞，基因，4）；`get_expression_fit()` 返回两个（细胞，基因）的数组；`perm_df` 是基因 × 标签类别（实测）。
- extrinsic uncertainty 那段没有运行（需要 scvelo）。它从 `velovi._model` 导入 `_compute_directional_statistics_tensor`；1.5.3 的 `scvi/external/velovi/_model.py` 里有同名函数（看了源码，没有运行）。
- 提醒：`add_velovi_outputs_to_adata` 写入的 `fit_alpha`、`fit_t` 等列名是 scVelo 的命名，目的是让后面的 `scv.tl.velocity_graph(adata)` 和 `scv.pl.velocity_embedding_stream(adata, basis="umap")` 能直接用。
- 提醒（凭记忆，没有在这个环境核对）：`velovi` 包的 `preprocess_data` 会对两层做 min-max 缩放，并按 scVelo 稳态模型的拟合结果筛掉一部分基因，所以它之后基因数会变少。用之前看一下该包的说明。
