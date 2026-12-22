<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/atac/PeakVI.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/atac/PeakVI.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# PeakVI: Analyzing scATACseq data

PeakVI is used for analyzing scATACseq data. This tutorial walks through how to read, set-up and train the model, accessing and visualizing the latent space, and differential accessibility. We use the 5kPBMC sample dataset from 10X but these steps can be easily adjusted for other datasets.

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scvi
import torch

sc.settings.n_jobs = -1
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

```{note}
You can modify `save_dir` below to change where the data files for this tutorial are saved.
```

```python
sc.set_figure_params(figsize=(4, 4), frameon=False)
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()

%config InlineBackend.print_figure_kwargs={"facecolor" : "w"}
%config InlineBackend.figure_format="retina"
```

## Download and preprocess data

In this tutorial, we use an already preprocessed dataset of 5k PBMCs from 10X Genomics. To see the exact preprocessing that was done, or to preprocess your own scATAC-seq dataset for use with scvi-tools models, see our [preprocessing tutorial](https://docs.scvi-tools.org/en/stable/tutorials/notebooks/use_cases/preprocessing.html#scatac-seq).

```python
# download preprocessed dataset
adata_path = os.path.join(save_dir.name, "atac_pbmc_5k_preprocessed.h5ad")

adata = sc.read(
    adata_path,
    backup_url="https://exampledata.scverse.org/scvi-tools/atac_pbmc_5k_preprocessed.h5ad",
)
adata
```

Output:

```text
/tmp/ipykernel_383/4141683096.py:4: FutureWarning: Import from `scanpy.io` instead
  adata = sc.read(
Downloading file 'atac_pbmc_5k_preprocessed.h5ad' from 'https://exampledata.scverse.org/scvi-tools/atac_pbmc_5k_preprocessed.h5ad' to '/tmp/tmphu_iqhip'.

  0%|                                               | 0.00/383M [00:00<?, ?B/s]
AnnData object with n_obs × n_vars = 4585 × 33142
    obs: 'batch_id'
    var: 'chr', 'start', 'end', 'n_cells'
    layers: None (.X)
```

## Set up, train, save, and load the model

We can now set up the AnnData object with PeakVI, which will ensure everything the model needs is in place for training.

This is also the stage where we can condition the model on additional covariates, which encourages the model to remove the impact of those covariates from the learned latent space. Our sample data is a single batch, so we won't demonstrate this directly, but it can be done simply by setting the `batch_key` argument to the annotation to be used as a batch covariate (must be a valid key in `adata.obs`) .

```python
scvi.model.PEAKVI.setup_anndata(adata)
```

We can now create a PeakVI model object and train it!

```{important}
The default `max_epochs` is set to `500`, but in practice PeakVI stops early once the model converges (we quantify convergence with the model's validation reconstruction loss). This is especially the case for larger datasets, which require fewer training epochs to converge since each epoch lets the model view more data.

This means that the estimated training runtime is usually an overestimate of the actual runtime. For the data used in this tutorial, it typically converges with around half of `max_epochs`!
```

```python
model = scvi.model.PEAKVI(adata)
model.train()
```

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/500 [00:00<?, ?it/s]
Monitored metric reconstruction_loss_validation did not improve in the last 50 records. Best score: 13008.721. Signaling Trainer to stop.
```

Since training a model can take a while, we recommend saving the trained model after training, just in case.

```python
model_dir = os.path.join(save_dir.name, "peakvi_pbmc")
model.save(model_dir, overwrite=True)
```

We can then load the model later, which require providing an AnnData object that is structured similarly to the one used for training (or, in most cases, the same one):

```python
model = scvi.model.PEAKVI.load(model_dir, adata=adata)
```

Output:

```text
INFO     File /tmp/tmphu_iqhip/peakvi_pbmc/model.pt already downloaded
```

## Visualizing and analyzing the latent space

We can now use the trained model to visualize, cluster, and analyze the data. We first extract the latent representation from the model, and save it back into our AnnData object:

```python
PEAKVI_LATENT_KEY = "X_peakvi"

latent = model.get_latent_representation()
adata.obsm[PEAKVI_LATENT_KEY] = latent
latent.shape
```

Output:

```text
(4585, 13)
```

We can now use Scanpy to cluster and visualize our latent space:

```python
PEAKVI_CLUSTERS_KEY = "clusters_peakvi"

# compute the k-nearest-neighbor graph that is used in both clustering and umap algorithms
sc.pp.neighbors(adata, use_rep=PEAKVI_LATENT_KEY)
# compute the umap
sc.tl.umap(adata, min_dist=0.2)
# cluster the space (we use a lower resolution to get fewer clusters than the default)
sc.tl.leiden(adata, key_added=PEAKVI_CLUSTERS_KEY, resolution=0.2)
```

Output:

```text
/tmp/ipykernel_383/192297472.py:4: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep=PEAKVI_LATENT_KEY)

/tmp/ipykernel_383/192297472.py:8: FutureWarning: The argument key_added is deprecated and will be removed in the future. Use `out` instead.
  sc.tl.leiden(adata, key_added=PEAKVI_CLUSTERS_KEY, resolution=0.2)
/usr/local/lib/python3.13/site-packages/scverse_misc/_deprecated/__init__.py:117: FutureWarning: The `igraph` and `networkit` implementations of leiden clustering are *orders of magnitude faster*. Set the flavor argument to (and install if needed) 'igraph' or 'networkit' to use them.
In the future, the default backend for leiden will be igraph instead of leidenalg. To achieve the future defaults please pass: `flavor='igraph'` and `n_iterations=2`.
  return func(*args, **kwargs)
```

```python
sc.pl.umap(adata, color=PEAKVI_CLUSTERS_KEY)
```

Output:

```text
[figure]
```

## Differential accessibility

Finally, we can use PeakVI to identify regions that are differentially accessible. There are many different ways to run this analysis, but the simplest is comparing one cluster against all others, or comparing two clusters to each other. In the first case we'll be looking for marker-regions, so we'll mostly want a one-sided test (the significant regions will only be the ones preferentially accessible in our target cluster). In the second case we'll use a two-sided test to find regions that are differentially accessible, regardless of direction.

We demonstrate both of these next, and do this in two different ways: (1) more convenient but less flexible: using an existing factor to group the cells, and then comparing groups. (2) more flexible: using cell indices directly.

```{important}
If the data includes multiple batches, we encourage setting `batch_correction=True` so the model will sample from multiple batches when computing the differential signal. We do this below despite the data only having a single batch, as a demonstration.
```

```python
# (1.1) using a known factor to compare two clusters
da_res11 = model.differential_accessibility(
    groupby=PEAKVI_CLUSTERS_KEY, group1="3", group2="0", test_mode="two"
)

# (1.2) using a known factor to compare a cluster against all other clusters
## if we only provide group1, group2 is all other cells by default
da_res12 = model.differential_accessibility(groupby=PEAKVI_CLUSTERS_KEY, group1="3")

# (2.1) using indices to compare two clusters
## we can use boolean masks or integer indices for the `idx1` and `idx2` arguments
da_res21 = model.differential_accessibility(
    idx1=adata.obs[PEAKVI_CLUSTERS_KEY] == "3",
    idx2=adata.obs[PEAKVI_CLUSTERS_KEY] == "0",
    test_mode="two",
)
# (2.2) using indices to compare a cluster against all other clusters
## if we don't provide idx2, it uses all other cells as the contrast
da_res22 = model.differential_accessibility(
    idx1=np.where(adata.obs[PEAKVI_CLUSTERS_KEY] == "3"),
)

da_res22.head()
```

Output:

```text
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
DE...:   0%|          | 0/1 [00:00<?, ?it/s]
                          prob_da  is_da_fdr  bayes_factor  effect_size  \
chr3:107842774-107845286      1.0       True     18.420681    -0.518630
chr3:105572643-105573420      1.0       True     18.420681    -0.757586
chr8:28195531-28197587        1.0       True     18.420681    -0.856017
chr3:193821164-193822665      1.0       True     18.420681    -0.810914
chr11:95448639-95449682       1.0       True     18.420681    -0.789159

                          emp_effect  est_prob1  est_prob2  emp_prob1  \
chr3:107842774-107845286   -0.429612   0.986012   0.467382   0.701327
chr3:105572643-105573420   -0.378320   0.791779   0.034193   0.393805
chr8:28195531-28197587     -0.540865   0.942922   0.086905   0.590708
chr3:193821164-193822665   -0.454892   0.887184   0.076270   0.493363
chr11:95448639-95449682    -0.456133   0.806979   0.017821   0.464602

                          emp_prob2
chr3:107842774-107845286   0.271715
chr3:105572643-105573420   0.015485
chr8:28195531-28197587     0.049843
chr3:193821164-193822665   0.038471
chr11:95448639-95449682    0.008468
```

Note that `da_res11` and `da_res21` are equivalent, as are `da_res12` and `da_res22`.
The return value is a pandas DataFrame with the differential results and basic properties of the comparison:

`prob_da` in our case is the probability of cells from cluster 0 being more than 0.05 (the default minimal effect) more accessible than cells from the rest of the data.

`is_da_fdr` is a conservative classification (True/False) of whether a region is differential accessible. This is one way to threshold the results.

`bayes_factor` is a statistical significance score. It doesn't have a commonly acceptable threshold (e.g 0.05 for p-values), bu we demonstrate below that it's well calibrated to the effect size.

`effect_size` is the effect size, calculated as `est_prob2 - est_prob1`.

`emp_effect` is the empirical effect size, calculated as `emp_prob2 - emp_prob1`.

`est_prob{1,2}` are the estimated probabilities of accessibility in group1 and group2.

`emp_prob{1,2}` are the empirical probabilities of detection (how many cells in group X was the region detected in).

We can make sure the probability of DA is well calibrated, and look at the regions that are identified as differentially accessible:

```python
plt.scatter(da_res22.effect_size, da_res22.prob_da, s=1)
plt.xlabel("effect size")
plt.ylabel("probability of DA")
plt.show()

da_res22.loc[da_res22.is_da_fdr].sort_values("prob_da", ascending=False).head(10)
```

Output:

```text
[figure]
                           prob_da  is_da_fdr  bayes_factor  effect_size  \
chr3:107842774-107845286       1.0       True     18.420681    -0.518630
chr3:105572643-105573420       1.0       True     18.420681    -0.757586
chr8:28195531-28197587         1.0       True     18.420681    -0.856017
chr3:193821164-193822665       1.0       True     18.420681    -0.810914
chr11:95448639-95449682        1.0       True     18.420681    -0.789159
chr10:126289468-126291985      1.0       True     18.420681    -0.884827
chr9:37408865-37409992         1.0       True     18.420681    -0.873741
chr11:60222766-60223569        1.0       True     18.420681    -0.917490
chr15:79048532-79050206        1.0       True     18.420681    -0.667945
chr2:47951226-47952150         1.0       True     18.420681    -0.856908

                           emp_effect  est_prob1  est_prob2  emp_prob1  \
chr3:107842774-107845286    -0.429612   0.986012   0.467382   0.701327
chr3:105572643-105573420    -0.378320   0.791779   0.034193   0.393805
chr8:28195531-28197587      -0.540865   0.942922   0.086905   0.590708
chr3:193821164-193822665    -0.454892   0.887184   0.076270   0.493363
chr11:95448639-95449682     -0.456133   0.806979   0.017821   0.464602
chr10:126289468-126291985   -0.486555   0.922977   0.038150   0.506637
chr9:37408865-37409992      -0.501940   0.956617   0.082876   0.546460
chr11:60222766-60223569     -0.516629   0.937367   0.019877   0.526549
chr15:79048532-79050206     -0.343441   0.705305   0.037360   0.360619
chr2:47951226-47952150      -0.447561   0.881949   0.025041   0.457965

                           emp_prob2
chr3:107842774-107845286    0.271715
chr3:105572643-105573420    0.015485
chr8:28195531-28197587      0.049843
chr3:193821164-193822665    0.038471
[output shortened]
```

We can now examine these regions to understand what is happening in the data, using various different annotation and enrichment methods. For instance, `chr11:60222766-60223569`, one of the regions preferentially accessible in cluster 0, is the promoter region of [`MS4A1`](https://www.genecards.org/cgi-bin/carddisp.pl?gene=MS4A1), also known as `CD20`, a known B-cell surface marker, indicating that cluster 0 are probably B-cells.
