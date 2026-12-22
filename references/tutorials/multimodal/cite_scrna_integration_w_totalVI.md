<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/multimodal/cite_scrna_integration_w_totalVI.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/multimodal/cite_scrna_integration_w_totalVI.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Integration of CITE-seq and scRNA-seq data

Here we demonstrate how to integrate CITE-seq and scRNA-seq datasets with totalVI. The same principles here can be used to integrate CITE-seq datasets with different sets of measured proteins.

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotnine as p9
import scanpy as sc
import scvi
import seaborn as sns
import torch
from scipy.stats import pearsonr

sc.settings.n_jobs = -1
```

## Imports and data loading

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.5.2
```

```{note}
You can modify `save_dir` below to change where the data files for this tutorial are saved.
```

```python
sc.set_figure_params(figsize=(6, 6), frameon=False)
sns.set_theme()
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()

%config InlineBackend.print_figure_kwargs={"facecolor": "w"}
%config InlineBackend.figure_format="retina"
```

Here we focus on two CITE-seq datasets of peripheral blood mononuclear cells from 10x Genomics and used in the totalVI manuscript. We have already filtered these datasets for doublets and low-quality cells and genes.

The quality of totalVI's protein imputation is somewhat reliant on how well the datasets mix in the latent space. In other words, it's assumed here the datasets largely share the same cell subpopulations.

```python
adata = scvi.data.pbmcs_10x_cite_seq(save_path=save_dir.name)
```

Output:

```text
INFO     Downloading file at /tmp/tmpy8bz8cb9/pbmc_10k_protein_v3.h5ad

Downloading...:   0%|          | 0/24937.0 [00:00<?, ?it/s]
INFO     Downloading file at /tmp/tmpy8bz8cb9/pbmc_5k_protein_v3.h5ad

Downloading...:   0%|          | 0/18295.0 [00:00<?, ?it/s]
/usr/local/lib/python3.13/site-packages/scvi/data/_built_in_data/_cite_seq.py:47: ImplicitModificationWarning: Setting element `.obsm['protein_expression']` of view, initializing view as actual.

/usr/local/lib/python3.13/site-packages/scvi/data/_built_in_data/_cite_seq.py:52: ImplicitModificationWarning: Setting element `.obsm['protein_expression']` of view, initializing view as actual.

/usr/local/lib/python3.13/site-packages/scvi/data/_built_in_data/_cite_seq.py:60: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
```

```python
# batch 0 corresponds to dataset_10k, batch 1 corresponds to dataset_5k
batch = adata.obs.batch.values.ravel()
adata.obs.batch
```

Output:

```text
index
AAACCCAAGATTGTGA-1    PBMC10k
AAACCCACATCGGTTA-1    PBMC10k
AAACCCAGTACCGCGT-1    PBMC10k
AAACCCAGTATCGAAA-1    PBMC10k
AAACCCAGTCGTCATA-1    PBMC10k
                       ...
TTTGGTTGTACGAGTG-1     PBMC5k
TTTGTTGAGTTAACAG-1     PBMC5k
TTTGTTGCAGCACAAG-1     PBMC5k
TTTGTTGCAGTCTTCC-1     PBMC5k
TTTGTTGCATTGCCGG-1     PBMC5k
Name: batch, Length: 10849, dtype: str
```

Now we hold-out the proteins of the 5k dataset. To do so, we can replace all the values with 0s. We will store the original values to validate after training.

```python
held_out_proteins = adata.obsm["protein_expression"][batch == "PBMC5k"].copy()
adata.obsm["protein_expression"].loc[batch == "PBMC5k"] = np.zeros_like(
    adata.obsm["protein_expression"][batch == "PBMC5k"]
)
```

```python
sc.pp.highly_variable_genes(
    adata, batch_key="batch", flavor="seurat_v3", n_top_genes=4000, subset=True
)
```

Output:

```text
/tmp/ipykernel_383/116611286.py:1: FutureWarning: The argument batch_key is deprecated and will be removed in the future. Use `batch` instead, e.g. `batch=A.obs['b']` for `batch_key='b'`.

/usr/local/lib/python3.13/site-packages/scanpy/preprocessing/_highly_variable_genes.py:196: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.

/usr/local/lib/python3.13/site-packages/scanpy/preprocessing/_highly_variable_genes.py:325: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
/usr/local/lib/python3.13/site-packages/scanpy/preprocessing/_highly_variable_genes.py:325: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
```

```{important}
scvi-tools will automatically detect proteins as missing in a certain batch if the protein has 0 counts for each cell in the batch. In other words, to indicate a protein is missing in a certain batch, please set it to 0 for each cell.
```

```python
scvi.model.TOTALVI.setup_anndata(
    adata, batch_key="batch", protein_expression_obsm_key="protein_expression"
)
```

Output:

```text
INFO     Using column names from columns of adata.obsm['protein_expression']

INFO     Found batches with missing protein expression

/tmp/ipykernel_383/1447945926.py:1: DeprecationWarning: We recommend using setup_mudata for multi-modal data.It does not influence model performance
```

## Prepare and run model

```python
model = scvi.model.TOTALVI(adata, latent_distribution="normal", n_layers_decoder=2)
```

Output:

```text
INFO     Computing empirical prior initialization for protein background.

/tmp/ipykernel_383/3261033344.py:1: UserWarning: Some proteins have all 0 counts in some batches. These proteins will be treated as missing measurements; however, this can occur due to experimental design/biology. Reinitialize the model with `override_missing_proteins=True`,to override this behavior.
```

```python
model.train()
```

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/core/optimizer.py:317: The lr scheduler dict contains the key(s) ['monitor'], but the keys will be ignored. You need to call `lr_scheduler.step()` manually in manual optimization.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/400 [00:00<?, ?it/s]
Monitored metric elbo_validation did not improve in the last 45 records. Best score: 1220.628. Signaling Trainer to stop.
```

```python
plt.plot(model.history["elbo_train"], label="train")
plt.plot(model.history["elbo_validation"], label="val")
plt.title("Negative ELBO over training epochs")
plt.ylim(1100, 1500)
plt.legend()
```

Output:

```text
<matplotlib.legend.Legend at 0x7f403869b770>
[figure]
```

## Analyze outputs

Again, we rely on Scanpy.

```python
TOTALVI_LATENT_KEY = "X_totalVI"
PROTEIN_FG_KEY = "protein_fg_prob"

adata.obsm[TOTALVI_LATENT_KEY] = model.get_latent_representation()
adata.obsm[PROTEIN_FG_KEY] = model.get_protein_foreground_probability(transform_batch="PBMC10k")

rna, protein = model.get_normalized_expression(
    transform_batch="PBMC10k", n_samples=25, return_mean=True
)
```

```{note}
`transform_batch` is a powerful parameter. Setting this allows one to predict the expression of cells as if they came from the inputted batch. In this case, we've observed protein expression in batch "PBMC10k" (batch categories from original adata object), but we have no protein expression in batch "PBMC5k". We'd like to take the cells of batch "PBMC5k" and make a counterfactual prediction: "What would the expression look like if my batch "PBMC5k" cells came from batch "PBMC10k"?"
```

```python
protein.iloc[:5, :5]
```

Output:

```text
                    CD3_TotalSeqB  CD4_TotalSeqB  CD8a_TotalSeqB  \
index
AAACCCAAGATTGTGA-1      44.978271     527.834167        4.206029
AAACCCACATCGGTTA-1      68.329514     479.564606        4.957868
AAACCCAGTACCGCGT-1      41.778416    1010.518311       21.091850
AAACCCAGTATCGAAA-1       3.962566       1.521828       41.089046
AAACCCAGTCGTCATA-1       2.881107       0.159250      115.189804

                    CD14_TotalSeqB  CD15_TotalSeqB
index
AAACCCAAGATTGTGA-1     2196.122803      273.476624
AAACCCACATCGGTTA-1     1828.279785      267.108185
AAACCCAGTACCGCGT-1     3313.533936      313.368774
AAACCCAGTATCGAAA-1        1.144886      267.850739
AAACCCAGTCGTCATA-1        0.063901      262.243439
```

```{important}
The following is for illustrative purposes. In the code blocks above, we have the denoised protein values for each cell. These values have the expected protein background component removed. However, to compare to the held out protein values, we must include both protein foreground and background. We recommend using the values above for downstream tasks.
```

```python
_, protein_means = model.get_normalized_expression(
    n_samples=25,
    transform_batch="PBMC10k",
    include_protein_background=True,
    sample_protein_mixing=False,
    return_mean=True,
)
```

```python
TOTALVI_CLUSTERS_KEY = "leiden_totalVI"

sc.pp.neighbors(adata, use_rep=TOTALVI_LATENT_KEY)
sc.tl.umap(adata, min_dist=0.4)
sc.tl.leiden(adata, key_added=TOTALVI_CLUSTERS_KEY)
```

Output:

```text
/tmp/ipykernel_383/681923621.py:3: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.

/tmp/ipykernel_383/681923621.py:5: FutureWarning: The argument key_added is deprecated and will be removed in the future. Use `out` instead.
/usr/local/lib/python3.13/site-packages/scverse_misc/_deprecated/__init__.py:117: FutureWarning: The `igraph` and `networkit` implementations of leiden clustering are *orders of magnitude faster*. Set the flavor argument to (and install if needed) 'igraph' or 'networkit' to use them.
In the future, the default backend for leiden will be igraph instead of leidenalg. To achieve the future defaults please pass: `flavor='igraph'` and `n_iterations=2`.
```

```python
perm_inds = np.random.permutation(len(adata))
sc.pl.umap(
    adata[perm_inds],
    color=[TOTALVI_CLUSTERS_KEY, "batch"],
    ncols=1,
    frameon=False,
)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scanpy/_utils/__init__.py:501: ImplicitModificationWarning: Trying to modify attribute `.obs` of view, initializing view as actual.
/usr/local/lib/python3.13/contextlib.py:141: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.
/usr/local/lib/python3.13/contextlib.py:148: UserWarning: Observation names are not unique. To make them unique, call `.obs_names_make_unique`.

[figure]
```

```python
batch = adata.obs.batch.values.ravel()
combined_protein = np.concatenate(
    [adata.obsm["protein_expression"].values[batch == "PBMC10k"], held_out_proteins],
    axis=0,
)

# cleaner protein names
parsed_protein_names = [p.split("_")[0] for p in adata.obsm["protein_expression"].columns]
for i, p in enumerate(parsed_protein_names):
    adata.obs[f"{p} imputed"] = protein_means.iloc[:, i]
    adata.obs[f"{p} observed"] = combined_protein[:, i]
```

```python
viz_keys = []
for p in parsed_protein_names:
    viz_keys.append(p + " imputed")
    viz_keys.append(p + " observed")

sc.pl.umap(
    adata[adata.obs.batch == "PBMC5k"],
    color=viz_keys,
    ncols=2,
    vmax="p99",
    frameon=False,
    add_outline=True,
    wspace=0.1,
)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scanpy/_utils/__init__.py:501: ImplicitModificationWarning: Trying to modify attribute `.obs` of view, initializing view as actual.

[figure]
```

## Imputed vs denoised correlations

```python
imputed_pros = protein_means[batch == "PBMC5k"]
held_vs_denoised = pd.DataFrame()
held_vs_denoised["Observed (log)"] = np.log1p(held_out_proteins.values.ravel())
held_vs_denoised["Imputed (log)"] = np.log1p(imputed_pros.to_numpy().ravel())
protein_names_corrs = []
for i in range(len(parsed_protein_names)):
    protein_names_corrs.append(
        parsed_protein_names[i]
        + ": Corr="
        + str(np.round(pearsonr(held_out_proteins.values[:, i], imputed_pros.iloc[:, i])[0], 3))
    )
held_vs_denoised["Protein"] = protein_names_corrs * len(held_out_proteins)
held_vs_denoised.head()
```

Output:

```text
   Observed (log)  Imputed (log)           Protein
0        3.258097       4.510752    CD3: Corr=0.79
1        5.105945       6.979350   CD4: Corr=0.871
2        2.833213       4.400945  CD8a: Corr=0.803
3        6.546785       8.185022  CD14: Corr=0.909
4        2.995732       5.763134  CD15: Corr=0.084
```

We notice that CD15 has a really low correlation (imputation accuracy). Recall that imputation involves a counterfactual query -- "what would the protein expression have been for these cells if they came from the PBMC10k dataset?" Thus, any technical issues with proteins in CD15 in PBMC10k will be reflected in the imputed values. It's the case here that CD15 was not captured as well in the PBMC10k dataset compared to the PBMC5k dataset.

```python
p9.theme_set(p9.theme_classic)
(
    p9.ggplot(held_vs_denoised, p9.aes("Observed (log)", "Imputed (log)"))
    + p9.geom_point(size=0.5)
    + p9.facet_wrap("~Protein", scales="free")
    + p9.theme(
        figure_size=(10, 10),
        panel_spacing=0.05,
    )
)
```

Output:

```text
[figure]
```
