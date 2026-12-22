<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/velovi.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/velovi.ipynb -->
<!-- last run with scvi-tools: not shown on the page; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Variational inference for RNA velocity with VeloVI

```python
!pip install --quiet scvi-colab
!pip install --quiet scvelo velovi
from scvi_colab import install

install()
```

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
import seaborn as sns
import torch
from velovi import VELOVI, preprocess_data

sc.settings.n_jobs = -1
```

Output:

```text
Global seed set to 0
```

## Load and preprocess data

```python
adata = scv.datasets.pancreas()
```

```python
# scvelo >= 0.3 no longer selects highly variable genes or log-transforms here
scv.pp.filter_and_normalize(adata, min_shared_counts=30)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
# scvelo now expects the neighbor graph to come from scanpy
sc.pp.pca(adata, n_comps=30)
sc.pp.neighbors(adata, n_pcs=30, n_neighbors=30)
scv.pp.moments(adata, n_pcs=None, n_neighbors=None)
```

Output:

```text
Filtered out 21611 genes that are detected 30 counts (shared).
Normalized count data: X, spliced, unspliced.
Extracted 2000 highly variable genes.
Logarithmized X.
computing neighbors
    finished (0:00:03) --> added
    'distances' and 'connectivities', weighted adjacency matrices (adata.obsp)
computing moments based on connectivities
    finished (0:00:00) --> added
    'Ms' and 'Mu', moments of un/spliced abundances (adata.layers)
```

```python
adata = preprocess_data(adata)
```

Output:

```text
computing velocities
    finished (0:00:00) --> added
    'velocity', velocity vectors for each individual cell (adata.layers)
```

## Train and apply model

```python
VELOVI.setup_anndata(adata, spliced_layer="Ms", unspliced_layer="Mu")
vae = VELOVI(adata)
vae.train()
```

Output:

```text
/home/adam/miniconda3/envs/velovi_conda/lib/python3.9/site-packages/torch/distributed/_sharded_tensor/__init__.py:8: DeprecationWarning: torch.distributed._sharded_tensor will be deprecated, use torch.distributed._shard.sharded_tensor instead
  warnings.warn(
GPU available: True, used: True
TPU available: False, using: 0 TPU cores
IPU available: False, using: 0 IPUs
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

Epoch 405/500:  81%|████████  | 405/500 [01:16<00:17,  5.31it/s, loss=-2.4e+03, v_num=1]
Monitored metric elbo_validation did not improve in the last 45 records. Best score: -2330.793. Signaling Trainer to stop.
```

```python
fig, ax = plt.subplots()
vae.history["elbo_train"].iloc[20:].plot(ax=ax, label="train")
vae.history["elbo_validation"].iloc[20:].plot(ax=ax, label="validation")
plt.legend()
```

Output:

```text
<matplotlib.legend.Legend at 0x7f8ddba28d90>
[figure]
```

### Get model outputs

```python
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
scv.tl.velocity_graph(adata)
```

Output:

```text
computing velocity graph (using 1/20 cores)

  0%|          | 0/3696 [00:00<?, ?cells/s]
    finished (0:00:05) --> added
    'velocity_graph', sparse matrix with cosine correlations (adata.uns)
```

```python
scv.pl.velocity_embedding_stream(adata, basis="umap")
```

Output:

```text
computing velocity embedding
    finished (0:00:00) --> added
    'velocity_umap', embedded velocity vectors (adata.obsm)

[figure]
```

### Intrinsic uncertainty

```python
uncertainty_df, _ = vae.get_directional_uncertainty(n_samples=100)
uncertainty_df.head()
```

Output:

```text
INFO     velovi: Sampling from model...
INFO     velovi: Computing the uncertainties...

[Parallel(n_jobs=-1)]: Using backend LokyBackend with 20 concurrent workers.
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
Global seed set to 0
[Parallel(n_jobs=-1)]: Done  88 tasks      | elapsed:    5.3s
[Parallel(n_jobs=-1)]: Done 808 tasks      | elapsed:    5.9s
[Parallel(n_jobs=-1)]: Done 3537 tasks      | elapsed:    7.8s
[Parallel(n_jobs=-1)]: Done 3657 out of 3696 | elapsed:    7.9s remaining:    0.1s
[Parallel(n_jobs=-1)]: Done 3696 out of 3696 | elapsed:    7.9s finished

[output shortened]
```

```python
for c in uncertainty_df.columns:
    adata.obs[c] = np.log10(uncertainty_df[c].values)
```

```python
sc.pl.umap(
    adata,
    color="directional_cosine_sim_variance",
    cmap="Greys",
    vmin="p1",
    vmax="p99",
)
```

Output:

```text
[figure]
```

### Extrinsic uncertainty

```python
def compute_extrinisic_uncertainty(adata, vae, n_samples=25) -> pd.DataFrame:
    import io
    from contextlib import redirect_stdout

    from scvi.utils import track
    from velovi._model import _compute_directional_statistics_tensor

    extrapolated_cells_list = []
    for i in track(range(n_samples)):
        with io.StringIO() as buf, redirect_stdout(buf):
            vkey = f"velocities_velovi_{i}"
            v = vae.get_velocity(n_samples=1, velo_statistic="mean")
            adata.layers[vkey] = v
            scv.tl.velocity_graph(adata, vkey=vkey, sqrt_transform=False, approx=True)
            t_mat = scv.utils.get_transition_matrix(
                adata, vkey=vkey, self_transitions=True, use_negative_cosines=True
            )
            extrapolated_cells = np.asarray(t_mat @ adata.layers["Ms"])
            extrapolated_cells_list.append(extrapolated_cells)
    extrapolated_cells = np.stack(extrapolated_cells_list)
    df = _compute_directional_statistics_tensor(extrapolated_cells, n_jobs=-1, n_cells=adata.n_obs)
    return df
```

```python
ext_uncertainty_df = compute_extrinisic_uncertainty(adata, vae)
```

Output:

```text
Working...:   0%|          | 0/25 [00:00<?, ?it/s]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:   4%|▍         | 1/25 [00:01<00:36,  1.53s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:   8%|▊         | 2/25 [00:03<00:35,  1.55s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  12%|█▏        | 3/25 [00:04<00:33,  1.54s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  16%|█▌        | 4/25 [00:06<00:32,  1.54s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  20%|██        | 5/25 [00:07<00:31,  1.56s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  24%|██▍       | 6/25 [00:09<00:29,  1.56s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  28%|██▊       | 7/25 [00:10<00:28,  1.56s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  32%|███▏      | 8/25 [00:12<00:26,  1.56s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  36%|███▌      | 9/25 [00:14<00:24,  1.56s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  40%|████      | 10/25 [00:15<00:23,  1.54s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  44%|████▍     | 11/25 [00:17<00:21,  1.55s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  48%|████▊     | 12/25 [00:18<00:20,  1.61s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  52%|█████▏    | 13/25 [00:20<00:18,  1.57s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
Working...:  56%|█████▌    | 14/25 [00:21<00:17,  1.55s/it]
  0%|          | 0/3696 [00:00<?, ?cells/s]
[output shortened]
```

```python
for c in ext_uncertainty_df.columns:
    adata.obs[c + "_extrinisic"] = np.log10(ext_uncertainty_df[c].values)
```

```python
sc.pl.umap(
    adata,
    color="directional_cosine_sim_variance_extrinisic",
    vmin="p1",
    vmax="p99",
)
```

Output:

```text
[figure]
```

### Permutation score

```python
perm_df, _ = vae.get_permutation_scores(labels_key="clusters")
adata.var["permutation_score"] = perm_df.max(1).values
```

Output:

```text
INFO     Input AnnData not setup with scvi-tools. attempting to transfer AnnData setup
INFO     Input AnnData not setup with scvi-tools. attempting to transfer AnnData setup
```

```python
sns.kdeplot(data=adata.var, x="permutation_score")
```

Output:

```text
<AxesSubplot:xlabel='permutation_score', ylabel='Density'>
[figure]
```
