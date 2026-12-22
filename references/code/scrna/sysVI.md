<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/scrna/sysVI.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/scrna/sysVI.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/scrna/sysVI.md; prose and outputs removed -->

# Integration of scRNA-seq data with substantial batch effects using sysVI

```python
import os
import tempfile

import matplotlib.pyplot as plt
import scanpy as sc

# Reproducibility
import scvi
from scvi.external import SysVI

sc.settings.n_jobs = -1

scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

## Prepare data for integration

### Prepare features

### Prepare covariates

```python
# Load data
# Save dir may be changed as desired
save_dir = tempfile.TemporaryDirectory()
adata_path = os.path.join(save_dir.name, "mouse-human_pancreas_subset10000.h5ad")
adata = sc.read(
    adata_path,
    backup_url="https://github.com/theislab/cross_system_integration/raw/main/tutorials/data/mouse-human_pancreas_subset10000.h5ad",
)
adata
```

```python
# Setup adata for training
SysVI.setup_anndata(
    adata=adata,
    batch_key="system",
    categorical_covariate_keys=["batch"],
)
```

## Train the model

```python
# Example showing how to turn on embedding of all categorical covariates
model = SysVI(
    adata=adata,
    embed_categorical_covariates=True,
)
```

```python
# Example showing how to adjust loss weights
model.train(
    plan_kwargs={
        "kl_weight": 1,
        "z_distance_cycle_weight": 0
        # Add additional parameters, such as number of epochs
    }
)
```

```python
# Change the seed
scvi.settings.seed = 1

# Now initialise and train the model
model = SysVI(adata=adata)
model.train()
```

```python
# Initialise the model
model = SysVI(adata=adata)
# Train
max_epochs = 200
model.train(
    max_epochs=max_epochs, check_val_every_n_epoch=1, plan_kwargs={"z_distance_cycle_weight": 5}
)
```

### Inspect the losses to assess if the training was succesful

```python
# Plot loses
# The plotting code below was specifically adapted to the above-specified model and its training
# If changing the model or training the plotting functions may need to be adapted accordingly

# Make detailed plot after N epochs
epochs_detail_plot = 100

# Losses to plot
losses = [
    "reconstruction_loss_train",
    "kl_local_train",
    "cycle_loss_train",
]
fig, axs = plt.subplots(2, len(losses), figsize=(len(losses) * 3, 4))
for ax_i, l_train in enumerate(losses):
    l_val = l_train.replace("_train", "_validation")
    l_name = l_train.replace("_train", "")
    # Change idx of epochs to start with 1
    l_val_values = model.trainer.logger.history[l_val].copy()
    l_val_values.index = l_val_values.index + 1
    l_train_values = model.trainer.logger.history[l_train].copy()
    l_train_values.index = l_train_values.index + 1
    for l_values, c, alpha, dp in [
        (l_train_values, "tab:blue", 1, epochs_detail_plot),
        (l_val_values, "tab:orange", 0.5, epochs_detail_plot),
    ]:
        axs[0, ax_i].plot(l_values.index, l_values.values.ravel(), c=c, alpha=alpha)
        axs[0, ax_i].set_title(l_name)
        axs[1, ax_i].plot(l_values.index[dp:], l_values.values.ravel()[dp:], c=c, alpha=alpha)

fig.tight_layout()
```

## Integrated embedding

```python
# Get embedding - save it into X of new AnnData
embed = model.get_latent_representation(adata=adata)
embed = sc.AnnData(embed, obs=adata.obs)
# Make system categorical for plotting below
embed.obs["system"] = embed.obs["system"].map({0: "mouse", 1: "human"})
```

```python
# Compute UMAP
sc.pp.neighbors(embed, use_rep="X")
sc.tl.umap(embed)
```

```python
# Plot UMAP embedding

# Obs columns to color by
cols = ["system", "cell_type_eval"]

# One plot per obs column used for coloring
fig, axs = plt.subplots(len(cols), 1, figsize=(3, 3 * len(cols)))
for col, ax in zip(cols, axs, strict=False):
    sc.pl.embedding(
        embed,
        "X_umap",
        color=col,
        s=10,
        ax=ax,
        show=False,
        sort_order=False,
        frameon=False,
    )
```

```python
# Plot UMAP embedding per system
systems = sorted(embed.obs.system.unique())
ncols = len(systems)
# Plot systms side by side
fig, axs = plt.subplots(1, ncols, figsize=(3 * ncols, 3))
for i, system in enumerate(systems):
    ax = axs[i]
    # Plot all cells as background and on top cells from one system colored by cell type
    sc.pl.umap(embed, ax=ax, show=False, s=5, frameon=False)
    sc.pl.umap(
        embed[embed.obs.system == system, :],
        color="cell_type_eval",
        ax=ax,
        show=False,
        s=10,
        frameon=False,
        title=system,
    )
    # Keep legend only on the last plot (assuming this legend contains all categories)
    if i != ncols - 1:
        ax.get_legend().remove()
```

## Reference mapping

```python
# Load data
# Save dir may be changed as desired
save_dir = tempfile.TemporaryDirectory()
adata_path = os.path.join(save_dir.name, "mouse-human_pancreas_subset10000.h5ad")
adata = sc.read(
    adata_path,
    backup_url="https://github.com/theislab/cross_system_integration/raw/main/tutorials/data/mouse-human_pancreas_subset10000.h5ad",
)
adata
```

```python
# Split into query and reference for the purpose of the tutorial
# The split is based on study from which the data originates
# Each study contains multiple samples used as additional categorical covariates
adata_q = adata[adata.obs.mm_study == "VSG"].copy()
adata_r = adata[adata.obs.mm_study != "VSG"].copy()
```

```python
# Build reference model

# Setup reference data for training
SysVI.setup_anndata(
    adata=adata_r,
    batch_key="system",
    categorical_covariate_keys=["batch"],
)
# Initialise the reference model
model_r = SysVI(adata=adata_r)
# Train the reference model
max_epochs = 200
model_r.train(
    max_epochs=max_epochs,
    check_val_every_n_epoch=1,
    plan_kwargs={"z_distance_cycle_weight": 2},
)
```

### Build the model for reference mapping of the query data

```python
# Build the model for reference mapping of the query data

# Setup query data for training
SysVI.prepare_query_anndata(adata_q, model_r)
# Initialise the model for reference mapping of the query data
model_q = SysVI.load_query_data(adata_q, model_r)
# Train the model
model_q.train(
    max_epochs=max_epochs, check_val_every_n_epoch=1, plan_kwargs={"z_distance_cycle_weight": 2}
)
```

```python
# Plot loses
# The plotting code below was specifically adapted to the above-specified model and its training
# If changing the model or training the plotting functions may need to be adapted accordingly

# Make detailed plot after N epochs
epochs_detail_plot = 100

# Losses to plot
losses = [
    "reconstruction_loss_train",
    "kl_local_train",
    "cycle_loss_train",
]
fig, axs = plt.subplots(2, len(losses), figsize=(len(losses) * 3, 4))
for ax_i, l_train in enumerate(losses):
    l_val = l_train.replace("_train", "_validation")
    l_name = l_train.replace("_train", "")
    # Change idx of epochs to start with 1
    l_val_values = model_q.trainer.logger.history[l_val].copy()
    l_val_values.index = l_val_values.index + 1
    l_train_values = model_q.trainer.logger.history[l_train].copy()
    l_train_values.index = l_train_values.index + 1
    for l_values, c, alpha, dp in [
        (l_train_values, "tab:blue", 1, epochs_detail_plot),
        (l_val_values, "tab:orange", 0.5, epochs_detail_plot),
    ]:
        axs[0, ax_i].plot(l_values.index, l_values.values.ravel(), c=c, alpha=alpha)
        axs[0, ax_i].set_title(l_name)
        axs[1, ax_i].plot(l_values.index[dp:], l_values.values.ravel()[dp:], c=c, alpha=alpha)

fig.tight_layout()
```

### Reference-mapped embedding

```python
# Get embedding of the whole dataset (query and reference) using the reference-mapping model
# Save it into X of new AnnData
embed = model_q.get_latent_representation(adata=adata)
embed = sc.AnnData(embed, obs=adata.obs)

# Add information on query and reference cells
embed.obs["query"] = embed.obs_names.isin(adata_q.obs_names)
# Make system categorical for plotting below
embed.obs["system"] = embed.obs["system"].map({0: "mouse", 1: "human"})
```

```python
# Compute UMAP
sc.pp.neighbors(embed, use_rep="X")
sc.tl.umap(embed)
```

```python
# Plot UMAP embedding

# Obs columns to color by
cols = ["query", "system", "cell_type_eval"]

# One plot per obs column used for coloring
fig, axs = plt.subplots(len(cols), 1, figsize=(3, 3 * len(cols)))
for col, ax in zip(cols, axs, strict=False):
    sc.pl.embedding(
        embed,
        "X_umap",
        color=col,
        s=10,
        ax=ax,
        show=False,
        sort_order=False,
        frameon=False,
    )
```

```python
# Plot UMAP embedding per system and query/reference status
systems = sorted(embed.obs.system.unique())
ncols = len(systems)
nrows = 2
# Plot systms side by side
fig, axs = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
for i, system in enumerate(systems):
    for j, query in enumerate([True, False]):
        ax = axs[j, i]
        # Plot all cells as background and
        # on top cells from one system and query/reference colored by cell type
        sc.pl.umap(embed, ax=ax, show=False, s=5, frameon=False)
        sc.pl.umap(
            embed[
                (embed.obs["system"] == system).values & (embed.obs["query"] == query).values, :
            ],
            color="cell_type_eval",
            ax=ax,
            show=False,
            s=10,
            frameon=False,
            title=f"{system} - {'query' if query else 'reference'}",
        )
        # Keep legend only on one plot (assuming this legend contains all categories)
        if i != ncols - 1 or j == 0:
            ax.get_legend().remove()
```

#### Reference-only embedding

```python
# Get embedding of the reference dataset with the reference model
# Save it into X of new AnnData
embed = model_r.get_latent_representation(adata=adata_r)
embed = sc.AnnData(embed, obs=adata_r.obs)

# Make system categorical for plotting below
embed.obs["system"] = embed.obs["system"].map({0: "mouse", 1: "human"})
```

```python
# Compute UMAP
sc.pp.neighbors(embed, use_rep="X")
sc.tl.umap(embed)
```

```python
# Plot UMAP embedding

# Obs columns to color by
cols = ["system", "cell_type_eval"]

# One plot per obs column used for coloring
fig, axs = plt.subplots(len(cols), 1, figsize=(3, 3 * len(cols)))
for col, ax in zip(cols, axs, strict=False):
    sc.pl.embedding(
        embed,
        "X_umap",
        color=col,
        s=10,
        ax=ax,
        show=False,
        sort_order=False,
        frameon=False,
    )
```

```python
# Plot UMAP embedding per system
systems = sorted(embed.obs.system.unique())
ncols = len(systems)
# Plot systms side by side
fig, axs = plt.subplots(1, ncols, figsize=(3 * ncols, 3))
for i, system in enumerate(systems):
    ax = axs[i]
    # Plot all cells as background and on top cells from one system colored by cell type
    sc.pl.umap(embed, ax=ax, show=False, s=5, frameon=False)
    sc.pl.umap(
        embed[embed.obs.system == system, :],
        color="cell_type_eval",
        ax=ax,
        show=False,
        s=10,
        frameon=False,
        title=system,
    )
    # Keep legend only on the last plot (assuming this legend contains all categories)
    if i != ncols - 1:
        ax.get_legend().remove()
```

```python
SysVI.setup_anndata(
    adata=adata,
    batch_key="system",
    categorical_covariate_keys=["batch"],
)
```
