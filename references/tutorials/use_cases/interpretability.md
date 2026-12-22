<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/use_cases/interpretability.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/use_cases/interpretability.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Using SHAP values and IntegratedGradients for cell type classification interpretability

Previously we saw semi-supervised models, like SCANVI being used for tasks like cell type classification, enabling researchers to uncover complex biological patterns. However, as these models become more sophisticated, it is essential to understand not just the predictions they make, but why they make them. This is where interpretability methods like [SHAP (SHapley Additive exPlanations)](https://shap.readthedocs.io/en/latest/generated/shap.DeepExplainer.html#shap.DeepExplainer) and [CAPTUM IntegratedGradients](https://captum.ai/api/integrated_gradients.html) come into play. By providing insights into the influence of individual features on model predictions, these methods help us trust and validate our models in critical biological contexts. 

In this tutorial, we'll explore the significance of interpretability techniques in supervised cell classification using ScanVI, which are now avialble as part of SCVI-Tools.

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import seaborn as sns
import torch

sc.settings.n_jobs = -1

torch.set_float32_matmul_precision("high")
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.5.2
```

## Load data and train scanvi

In this tutorial we will be using the dataset of peripheral blood mononuclear cells from 10x Genomics, [PBMC dataset](https://docs.scvi-tools.org/en/stable/api/reference/scvi.data.pbmc_dataset.html#scvi.data.pbmc_dataset)

```python
adata = scvi.data.pbmc_dataset()
adata.layers["counts"] = adata.X.copy()
adata.obs["batch"] = adata.obs["batch"].astype("category")
adata
```

Output:

```text
INFO     Downloading file at data/gene_info_pbmc.csv

Downloading...:   0%|          | 0/908.0 [00:00<?, ?it/s]
INFO     Downloading file at data/pbmc_metadata.pickle

Downloading...:   0%|          | 0/4000.0 [00:00<?, ?it/s]
INFO     Downloading file at data/pbmc8k/filtered_gene_bc_matrices.tar.gz

Downloading...:   0%|          | 0/37558.0 [00:00<?, ?it/s]
INFO     Extracting tar file

/usr/local/lib/python3.13/site-packages/scvi/data/_built_in_data/_dataset_10x.py:133: FutureWarning: Import from `scanpy.io` instead
  adata = scanpy.read_10x_mtx(path_to_data_folder, **scanpy_read_10x_kwargs)

INFO     Removing extracted data at data/pbmc8k/filtered_gene_bc_matrices

INFO     Downloading file at data/pbmc4k/filtered_gene_bc_matrices.tar.gz

Downloading...:   0%|          | 0/18424.0 [00:00<?, ?it/s]
INFO     Extracting tar file

/usr/local/lib/python3.13/site-packages/scvi/data/_built_in_data/_dataset_10x.py:133: FutureWarning: Import from `scanpy.io` instead
  adata = scanpy.read_10x_mtx(path_to_data_folder, **scanpy_read_10x_kwargs)

INFO     Removing extracted data at data/pbmc4k/filtered_gene_bc_matrices

AnnData object with n_obs × n_vars = 12039 × 3346
    obs: 'n_counts', 'batch', 'labels', 'str_labels'
    var: 'gene_symbols', 'n_counts'
    uns: 'cell_types'
[output shortened]
```

```python
adata.var_names = adata.var["gene_symbols"]
```

```python
adata.obs.str_labels.value_counts()  # list of classes and their observations
```

Output:

```text
str_labels
CD4 T cells          5024
CD14+ Monocytes      2237
B cells              1625
CD8 T cells          1452
Other                 464
NK cells              459
FCGR3A+ Monocytes     351
Dendritic Cells       339
Megakaryocytes         88
Name: count, dtype: int64
```

```python
print("# cells, # genes before filtering:", adata.shape)

sc.pp.filter_genes(adata, min_counts=3)
sc.pp.filter_cells(adata, min_counts=3)
```

Output:

```text
# cells, # genes before filtering: (12039, 3346)
```

```python
# We select a small number of genes here, so our later interpretability analysis will be fast
sc.pp.highly_variable_genes(
    adata,
    n_top_genes=200,
    subset=True,
    layer="counts",
    flavor="seurat_v3",
    batch_key="batch",
)
print("# cells, # genes after filtering:", adata.shape)
```

Output:

```text
/tmp/ipykernel_382/3776750405.py:2: FutureWarning: The argument layer is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.highly_variable_genes(
/tmp/ipykernel_382/3776750405.py:2: FutureWarning: The argument batch_key is deprecated and will be removed in the future. Use `batch` instead, e.g. `batch=A.obs['b']` for `batch_key='b'`.
  sc.pp.highly_variable_genes(

# cells, # genes after filtering: (12039, 200)
```

```python
scvi.model.SCANVI.setup_anndata(
    adata,
    layer="counts",
    batch_key="batch",
    labels_key="str_labels",
    unlabeled_category="unknown",
)
```

```python
model = scvi.model.SCANVI(adata)
model
```

Output:

```text
ScanVI Model with the following params:
unlabeled_category: unknown, n_hidden: 128, n_latent: 10, n_layers: 1, dropout_rate: 0.1, dispersion: gene,
gene_likelihood: zinb
Training status: Not Trained
Model's adata is minified?: False
```

```python
model.train(
    max_epochs=100,
    early_stopping=True,
    check_val_every_n_epoch=1,
    train_size=0.8,
    validation_size=0.2,
    # accelerator="gpu",
    # devices=-1,
    # strategy="ddp_notebook_find_unused_parameters_true",
)
```

Output:

```text
INFO     Training for 100 epochs.

GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/100 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=100` reached.
```

## Inspect scanvi training and test performance

```python
adata.obsm["X_scANVI"] = model.get_latent_representation()
```

```python
# use scVI latent space for UMAP generation
sc.pp.neighbors(adata, use_rep="X_scANVI", n_neighbors=30)
```

Output:

```text
/tmp/ipykernel_382/126931925.py:2: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep="X_scANVI", n_neighbors=30)
```

```python
sc.tl.umap(adata, min_dist=0.3)
```

```python
sc.pl.umap(adata, color=["str_labels", "batch"], ncols=2, wspace=0.4)
```

Output:

```text
[figure]
```

Next we will apply the 2 techniques for features interpretability and compare between them

## Integrated Gradients

Integrated Gradients is a robust interpretability technique that attributes the output of a model to its input features by calculating the cumulative sum of gradients along a path from a baseline (typically zero or a neutral input) to the actual input. This approach provides a way to measure how each feature contributes to the model's output in a smooth and consistent manner.

It is availble for any semi supervised model in SCVI-Tools by passing the ig_interpretability=True flag to the predict function.

```python
predictions, attributions = model.predict(ig_interpretability=True)
```

The method works relatievely fast and we can then plot the gene table with their importnace mean and variance, overall for all cell - types

```python
n_plot = 15
attributions.head(n_plot)
```

Output:

```text
      feature  feature_idx modality  attribution_mean  attribution_std  cells
35        LTB           78     None          1.271842         2.335368  12039
80       CD74           70     None          1.240697         4.869640  12039
54       NKG7          186     None          1.005577         3.145333  12039
126      IL32          148     None          0.938749         1.290944  12039
15     S100A9           15     None          0.855339         2.214601  12039
170    S100A4           18     None          0.766264         2.226460  12039
10     TYROBP          179     None          0.717566         1.852861  12039
5      S100A6           17     None          0.612922         0.984353  12039
142  HLA-DPB1           81     None          0.554740         1.500062  12039
20       IL7R           61     None          0.459087         0.874585  12039
187     CD79A          180     None          0.381317         1.133981  12039
18       CST3          166     None          0.338923         1.040074  12039
46     FCER1G           22     None          0.332336         1.112051  12039
40       MNDA           20     None          0.307797         0.727671  12039
134      CSTA           41     None          0.262041         0.609006  12039
```

```python
df = attributions.head(n_plot)
ci = 1.96 * df["attribution_std"] / np.sqrt(df["cells"])
fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5, 2), dpi=200)
sns.barplot(ax=ax, data=df, x="feature", y="attribution_mean", hue="feature", dodge=False)
ax.set_yticks([])
plt.tick_params(axis="x", which="major", labelsize=8, labelrotation=90)
ax.errorbar(
    df["feature"].values,
    df["attribution_mean"].values,
    yerr=ci,
    ecolor="black",
    fmt="none",
)
if ax.get_legend() is not None:
    ax.get_legend().remove()
```

Output:

```text
[figure]
```

We can repeat for specific class ('Dendritic Cells'):

```python
predictions_class, attributions_class = model.predict(
    indices=np.where(adata.obs.str_labels == "Dendritic Cells")[0].tolist(),
    ig_interpretability=True,
)
```

```python
attributions_class.head(n_plot)
```

Output:

```text
      feature  feature_idx modality  attribution_mean  attribution_std  cells
73   HLA-DPB1           81     None          5.023197         0.706998    339
148      CD74           70     None          4.970536         1.196818    339
98        VIM          117     None          3.941536         0.820182    339
162      CST3          166     None          3.823141         0.946521    339
189    FCER1A           21     None          2.312033         1.256543    339
198   S100A10           13     None          1.544367         0.462072    339
10    HLA-DMB           79     None          1.177269         0.455159    339
4        MNDA           20     None          1.167950         0.482100    339
166      GPX1           39     None          1.142792         0.363628    339
67    CLEC10A          157     None          0.893026         0.910402    339
0     HLA-DMA           80     None          0.466304         0.246963    339
55      FCGRT          182     None          0.461530         0.212776    339
176    S100A4           18     None          0.433080         0.506257    339
147     ALDH2          130     None          0.344259         0.247532    339
12     S100A6           17     None          0.328217         0.402022    339
```

```python
df_class = attributions_class.head(n_plot)
ci = 1.96 * df_class["attribution_std"] / np.sqrt(df_class["cells"])
fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5, 2), dpi=200)
sns.barplot(ax=ax, data=df_class, x="feature", y="attribution_mean", hue="feature", dodge=False)
ax.set_yticks([])
plt.tick_params(axis="x", which="major", labelsize=8, labelrotation=90)
ax.errorbar(
    df_class["feature"].values,
    df_class["attribution_mean"].values,
    yerr=ci,
    ecolor="black",
    fmt="none",
)
if ax.get_legend() is not None:
    ax.get_legend().remove()
```

Output:

```text
[figure]
```

As expected, for a specific class, we can see different important genes, altough S100A4 is still the top contributer

More generally we would like to see a more general view of top genes to contribute to our celltype groups classification.

```python
classes = adata.obs.str_labels.cat.categories
features = adata.var_names
attributions_class_pos_agg = pd.DataFrame()
n_cols = 3
top_n = 5
nrows = round(classes.size / n_cols)
fig, ax = plt.subplots(nrows, n_cols, sharex=False, figsize=(20, 20))
for idx, ct in enumerate(classes):
    _, attributions_class = model.predict(
        indices=np.where(adata.obs.str_labels == ct)[0].tolist(),
        ig_interpretability=True,
    )
    positive = attributions_class.head(top_n)
    positive["contribution"] = "positive"
    negative = attributions_class.tail(top_n)
    negative["contribution"] = "negative"
    avg = pd.concat([positive, negative])
    title = f"IG importance for: {ct}"

    # also keep the positive contributions
    attributions_class_pos = attributions_class[attributions_class.attribution_mean > 0]
    attributions_class_pos["class"] = ct
    attributions_class_pos_agg = pd.concat([attributions_class_pos_agg, attributions_class_pos])

    sns.barplot(
        x="attribution_mean",
        y="feature",
        hue="contribution",
        palette=["blue", "red"],
        data=avg,
        ax=ax[idx // n_cols, idx % n_cols],
    )

    ax[idx // n_cols, idx % n_cols].set_title(title)
    ax[idx // n_cols, idx % n_cols].legend(title="IG Contribution", loc="lower right")

_ = [fig.delaxes(ax_) for ax_ in ax.flatten() if not ax_.has_data()]

fig.tight_layout()
```

Output:

```text
[figure]
```

And we can also show the positive contribution of each gene being aggregated per cell type group

```python
top_n = 20
# Pivot the data so that each group becomes a column for stacking
pivot_df = attributions_class_pos_agg.pivot_table(
    index="feature", columns="class", values="attribution_mean", aggfunc="sum"
)

# Sort by the total sum of each feature (sum across all groups)
pivot_df["total"] = pivot_df.sum(axis=1)  # Calculate the total sum for each feature
pivot_df = pivot_df.sort_values(by="total", ascending=False)  # Sort by the total value
pivot_df = pivot_df.head(top_n)  # Select the top 10 features

# Plotting the horizontal stacked bar plot
ax = pivot_df.drop("total", axis=1).plot(
    kind="barh", stacked=True, figsize=(10, 6), colormap="tab20"
)

# Add labels and title
ax.set_xlabel("IG Contribution Value")
ax.set_ylabel("Gene")
ax.set_title("Top 10 Stacked IG Contributions by Cell Type per Gene")

# Display the plot
plt.tight_layout()
plt.show()
```

Output:

```text
[figure]
```

## SHAP

SHAP (SHapley Additive exPlanations) values are a popular interpretability technique based on cooperative game theory. The core idea is to fairly allocate the "credit" for a model's prediction to each feature, by considering all possible combinations of features and their impact on the prediction. SHAP values are additive, meaning the sum of the SHAP values for all features equals the difference between the model’s output and the average prediction. This method works for any model type, providing a consistent way to explain individual predictions, making it highly versatile and widely applicable. Deep SHAP is an extension of the SHAP method designed specifically for deep learning models, such as the ones in SCVI-Tools. For more information see [this](https://www.nature.com/articles/s41592-024-02511-3)

SHAP-based attributions are not currently implemented in scvi-tools. For feature attributions, use Integrated Gradients as shown above.
