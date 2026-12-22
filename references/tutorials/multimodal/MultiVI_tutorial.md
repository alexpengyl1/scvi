<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/multimodal/MultiVI_tutorial.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/multimodal/MultiVI_tutorial.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Joint analysis of paired and unpaired multiomic data with MultiVI

MultiVI is used for the joint analysis of scRNA and scATAC-seq datasets that were jointly profiled (multiomic / paired) and single-modality datasets (only scRNA or only scATAC). MultiVI uses the paired data as an anchor to align and merge the latent spaces learned from each individual modality.

This tutorial walks through how to read multiomic data, create a joint object with paired and unpaired data, set-up and train a MultiVI model, visualize the resulting latent space, and run differential analyses.

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import os
import tempfile

import muon
import numpy as np
import requests
import scanpy as sc
import scvi
import seaborn as sns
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
sc.set_figure_params(figsize=(6, 6), frameon=False)
sns.set_theme()
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()

%config InlineBackend.print_figure_kwargs={"facecolor": "w"}
%config InlineBackend.figure_format="retina"
```

## Data acquisition

First we download a sample multiome dataset from 10X, which we have preprocessed in a way similar to what is demonstrated in the scvi-tools [preprocessing tutorial](https://docs.scvi-tools.org/en/stable/tutorials/notebooks/use_cases/preprocessing.html#multiome) (Note: the exact dataset was not used in the preprocessing tutorial). We'll use this throughout this tutorial.
Importantly, MultiVI assumes that there are shared features between the datasets. This is trivial for gene expression datasets, which generally use the same set of genes as features. For ATAC-seq peaks, this is less trivial, and often requires preprocessing steps with other tools to get all datasets to use a shared set of peaks. That can be achieved with tools like SnapATAC, ArchR, and CellRanger in the case of 10X data.

```{important}
MultiVI requires the datasets to use shared features. scATAC-seq datasets need to be processed to use a shared set of peaks.
```

```{note}
The original 10X dataset has been modified to remove some modality specific data such that 1/3 of the cells contain just gene expression data, 1/3 contain both gene expression and peaks data, and the remaining 1/3 of cells contain just peaks. The modification was done in order to demonstrate MultiVI's ability to mix multimodal and single-modal data. The dataset has 12012 cells total
```

Below we download the already preprocessed dataset.

```python
# download preprocessed dataset
mdata_path = os.path.join(save_dir.name, "pbmc_10k_preprocessed.h5mu")

# direct download URL
url = "https://exampledata.scverse.org/scvi-tools/pbmc_10k_preprocessed.h5mu"

# Download only if file doesn't already exist
if not os.path.exists(mdata_path):
    print(f"Downloading MuData file to {mdata_path}...")
    r = requests.get(url)
    with open(mdata_path, "wb") as f:
        f.write(r.content)

# Load the MuData object
mdata = muon.read_h5mu(mdata_path)
```

Output:

```text
Downloading MuData file to /tmp/tmp7flgrka1/pbmc_10k_preprocessed.h5mu...
```

```python
# alternatively load the local preprocessed multivi data
# mdata_path = "scvi-tutorials/use_cases/pbmc_multi_preprocessed.h5mu" #preprocessed file
# Load the MuData object
# mdata = muon.read_h5mu(mdata_path)
```

```{important}
MultiVI requires the features to be ordered so that genes appear before genomic regions. This must be enforced by the user.
```

## Setup and Training MultiVI

We can now set up and train the MultiVI model!

First, we need to setup the Anndata object using the `setup_mudata` function. At this point we specify any batch annotation that the model would account for.
**Importantly**, the main batch annotation, specific by `batch_key`, should correspond to the modality of the cells.

Other batch annotations (e.g if there are multiple ATAC batches) should be provided using the `categorical_covariate_keys`.

The actual values of categorical covariates (include `batch_key`) are not important, as long as they are different for different samples.
I.e it is not important to call the expression-only samples "expression", as long as they are called something different than the multi-modal and accessibility-only samples.

```{important}
MultiVI requires the main batch annotation to correspond to the modality of the samples. Other batch annotation, such as in the case of multiple RNA-only batches, can be specified using `categorical_covariate_keys`.
```

```python
mdata
```

Output:

```text
MuData object with n_obs × n_vars = 12012 × 8000
  var:	'gene_ids', 'feature_types', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
  2 modalities
    rna_subset:	12012 × 4000
      var:	'gene_ids', 'feature_types', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
      uns:	'hvg'
      layers:	None
    atac_subset:	12012 × 4000
      var:	'gene_ids', 'feature_types', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
      uns:	'hvg'
      layers:	None
```

```python
scvi.model.MULTIVI.setup_mudata(
    mdata,
    modalities={
        "rna_layer": "rna_subset",
        "atac_layer": "atac_subset",
    },
)
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/data/fields/_layer_field.py:115: UserWarning: Training will be faster when sparse matrix is formatted as CSR. It is safe to cast before model initialization.
  _verify_and_correct_data_format(adata, self.attr_name, self.attr_key)
```

When creating the object, we need to specify how many of the features are genes, and how many are genomic regions. This is so MultiVI can determine the exact architecture for each modality.

```python
model = scvi.model.MULTIVI(
    mdata,
    n_genes=len(mdata.mod["rna_subset"].var),
    n_regions=len(mdata.mod["atac_subset"].var),
)

model.view_anndata_setup()
```

Output:

```text
/usr/local/lib/python3.13/site-packages/torch/nn/modules/linear.py:124: UserWarning: Initializing zero-element tensors is a no-op
  init.kaiming_uniform_(self.weight, a=math.sqrt(5))

Anndata setup with scvi-tools version 1.5.2.

Setup via `MULTIVI.setup_anndata` with arguments:

{
│   'rna_layer': None,
│   'atac_layer': None,
│   'protein_layer': None,
│   'batch_key': None,
│   'size_factor_key': None,
│   'categorical_covariate_keys': None,
│   'continuous_covariate_keys': None,
│   'idx_layer': None,
│   'modalities': {'rna_layer': 'rna_subset', 'atac_layer': 'atac_subset'}
}

         Summary Statistics
┏━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┓
┃     Summary Stat Key     ┃ Value ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━┩
│          n_atac          │ 4000  │
│         n_batch          │   1   │
│         n_cells          │ 12012 │
│ n_extra_categorical_covs │   0   │
│ n_extra_continuous_covs  │   0   │
│         n_labels         │   1   │
│      n_size_factor       │   0   │
[output shortened]
```

```python
# For our sparse matrices, we want CSR rather than CSC as training will be faster
# We convert here since our downloaded dataset uses CSC (might not be the case for other datasets)
mdata.mod["rna_subset"].X = mdata.mod["rna_subset"].X.tocsr()
mdata.mod["atac_subset"].X = mdata.mod["atac_subset"].X.tocsr()
mdata.update()
```

```python
model.train()
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/model/_multivi.py:338: UserWarning: Disabling adversarial classifier.
  training_plan = self._training_plan_cls(self.module, **plan_kwargs)
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/500 [00:00<?, ?it/s]
Monitored metric reconstruction_loss_validation did not improve in the last 50 records. Best score: 928.074. Signaling Trainer to stop.
```

## Save and Load MultiVI models

Saving and loading models is similar to all other scvi-tools models, and is very straight forward:

```python
model_dir = os.path.join(save_dir.name, "multivi_pbmc10k")

model.save(model_dir, overwrite=True)
```

```python
model = scvi.model.MULTIVI.load(model_dir, adata=mdata)
```

Output:

```text
INFO     File /tmp/tmp7flgrka1/multivi_pbmc10k/model.pt already downloaded

/usr/local/lib/python3.13/site-packages/torch/nn/modules/linear.py:124: UserWarning: Initializing zero-element tensors is a no-op
  init.kaiming_uniform_(self.weight, a=math.sqrt(5))
/usr/local/lib/python3.13/site-packages/scvi/model/base/_base_model.py:1053: FutureWarning: The method mod_names is deprecated and will be removed in the future. Use `mod.keys()` instead.
  first_mod = adata[adata.mod_names[0]]
```

```python
mdata = model.adata
```

```python
model = scvi.model.MULTIVI.load(model_dir, adata=mdata)
```

Output:

```text
INFO     File /tmp/tmp7flgrka1/multivi_pbmc10k/model.pt already downloaded
```

```python
mdata
```

Output:

```text
MuData object with n_obs × n_vars = 12012 × 8000
  obs:	'_indices', '_scvi_batch', '_scvi_labels'
  var:	'gene_ids', 'feature_types', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
  uns:	'_scvi_uuid', '_scvi_manager_uuid'
  2 modalities
    rna_subset:	12012 × 4000
      var:	'gene_ids', 'feature_types', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
      uns:	'hvg'
      layers:	None
    atac_subset:	12012 × 4000
      var:	'gene_ids', 'feature_types', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
      uns:	'hvg'
      layers:	None
```

## Extracting and visualizing the latent space

We can now use the `get_latent_representation` to get the latent space from the trained model, and visualize it using scanpy functions:

```python
# Below we an cell annotations for modality, so we can color the UMAP

MULTIVI_LATENT_KEY = "X_multivi"

mdata.obsm[MULTIVI_LATENT_KEY] = model.get_latent_representation()
sc.pp.neighbors(mdata, use_rep=MULTIVI_LATENT_KEY)
sc.tl.umap(mdata, min_dist=0.2)

n = mdata.n_obs // 3

# initialize the column first
mdata.obs["modality"] = ""

# set modality of first third to rna
mdata.obs.iloc[:n, mdata.obs.columns.get_loc("modality")] = "expression"

# set modality of second third to both
mdata.obs.iloc[n : 2 * n, mdata.obs.columns.get_loc("modality")] = "paired"

# set modality of last third to atac
mdata.obs.iloc[2 * n :, mdata.obs.columns.get_loc("modality")] = "accessibility"

sc.pl.umap(mdata, color="modality")
```

Output:

```text
/tmp/ipykernel_384/2110965071.py:6: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(mdata, use_rep=MULTIVI_LATENT_KEY)

[figure]
```

## Impute missing modalities

In a well-mixed space, MultiVI can seamlessly impute the missing modalities for single-modality cells.
First, imputing expression and accessibility is done with `get_normalized_expression` and `get_normalized_accessibility`, respectively.

We'll demonstrate this by imputing gene expression for all cells in the dataset (including those that are ATAC-only cells):

```python
imputed_expression = model.get_normalized_expression()
imputed_expression
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/model/_multivi.py:736: FutureWarning: The method mod_names is deprecated and will be removed in the future. Use `mod.keys()` instead.
  columns=adata[adata.mod_names[0]].var_names[: self.n_genes][gene_mask],

                     PLEKHN1      HES4     ISG15  TNFRSF18   TNFRSF4  \
AAACAGCCAAAGCCTC-1  0.000005  0.000029  0.000290  0.000026  0.000017
AAACAGCCAGAATGAC-1  0.000052  0.000045  0.000167  0.000012  0.000036
AAACAGCCAGCTACGT-1  0.000038  0.000067  0.000326  0.000015  0.000016
AAACAGCCAGGCCTTG-1  0.000043  0.000059  0.000207  0.000012  0.000045
AAACAGCCATAAGGAC-1  0.000005  0.000104  0.001164  0.000020  0.000043
...                      ...       ...       ...       ...       ...
TTTGTTGGTACGCGCA-1  0.000037  0.000023  0.000370  0.000058  0.000042
TTTGTTGGTATTTGCC-1  0.000039  0.000067  0.000380  0.000011  0.000016
TTTGTTGGTGATTACG-1  0.000021  0.000027  0.000298  0.000039  0.000018
TTTGTTGGTTTCAGGA-1  0.000002  0.000039  0.000300  0.000026  0.000013
TTTGTTGGTTTCCACG-1  0.000031  0.000111  0.000440  0.000015  0.000017

                      TAS1R3       ANKRD65    PRDM16         SMIM1     AJAP1  \
AAACAGCCAAAGCCTC-1  0.000021  5.511532e-07  0.000005  2.007222e-04  0.000018
AAACAGCCAGAATGAC-1  0.000005  1.155825e-05  0.000011  4.824220e-07  0.000024
AAACAGCCAGCTACGT-1  0.000002  7.865262e-06  0.000002  2.270501e-06  0.000033
AAACAGCCAGGCCTTG-1  0.000005  1.294457e-05  0.000024  6.966086e-07  0.000023
AAACAGCCATAAGGAC-1  0.000017  8.587816e-07  0.000007  2.371709e-05  0.000022
...                      ...           ...       ...           ...       ...
TTTGTTGGTACGCGCA-1  0.000012  5.129129e-07  0.000002  1.294951e-04  0.000016
TTTGTTGGTATTTGCC-1  0.000002  4.050138e-06  0.000005  8.791625e-07  0.000019
TTTGTTGGTGATTACG-1  0.000014  3.959581e-07  0.000004  1.951672e-04  0.000016
TTTGTTGGTTTCAGGA-1  0.000019  6.120607e-07  0.000008  2.248470e-04  0.000020
TTTGTTGGTTTCCACG-1  0.000002  5.044988e-06  0.000006  1.203147e-06  0.000015

                    ...     SRPK3      SSR4     RPL10     CLIC2  LINC00278  \
[output shortened]
```

```python
imputed_accesssibility = model.get_normalized_accessibility()
imputed_accesssibility
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/model/_multivi.py:619: FutureWarning: The method mod_names is deprecated and will be removed in the future. Use `mod.keys()` instead.
  columns=adata[adata.mod_names[1]].var_names[: self.n_regions][region_mask]

                    chr1:633579-634475  chr1:1098926-1099916  \
AAACAGCCAAAGCCTC-1            0.682424              0.652213
AAACAGCCAGAATGAC-1            0.590133              0.005635
AAACAGCCAGCTACGT-1            0.423444              0.007415
AAACAGCCAGGCCTTG-1            0.734120              0.008581
AAACAGCCATAAGGAC-1            0.739880              0.346511
...                                ...                   ...
TTTGTTGGTACGCGCA-1            0.679501              0.502482
TTTGTTGGTATTTGCC-1            0.467622              0.005510
TTTGTTGGTGATTACG-1            0.639215              0.558845
TTTGTTGGTTTCAGGA-1            0.649023              0.674234
TTTGTTGGTTTCCACG-1            0.475358              0.003674

                    chr1:1143891-1144761  chr1:1216752-1217590  \
AAACAGCCAAAGCCTC-1              0.568993              0.026023
AAACAGCCAGAATGAC-1              0.034935              0.025165
AAACAGCCAGCTACGT-1              0.024257              0.011928
AAACAGCCAGGCCTTG-1              0.087691              0.020065
AAACAGCCATAAGGAC-1              0.226188              0.010659
...                                  ...                   ...
TTTGTTGGTACGCGCA-1              0.535876              0.115329
TTTGTTGGTATTTGCC-1              0.020226              0.010138
TTTGTTGGTGATTACG-1              0.571210              0.055734
TTTGTTGGTTTCAGGA-1              0.639977              0.034053
TTTGTTGGTTTCCACG-1              0.021218              0.009883

                    chr1:1371321-1371887  chr1:1629782-1630675  \
[output shortened]
```

```python
model.differential_accessibility(groupby="modality", group1="accessibility").sort_values("prob_da")
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scvi/model/_multivi.py:817: FutureWarning: The method mod_names is deprecated and will be removed in the future. Use `mod.keys()` instead.
  col_names = adata[adata.mod_names[1]].var_names[: self.n_regions]

DE...:   0%|          | 0/1 [00:00<?, ?it/s]
/usr/local/lib/python3.13/site-packages/scvi/model/_multivi.py:619: FutureWarning: The method mod_names is deprecated and will be removed in the future. Use `mod.keys()` instead.
  columns=adata[adata.mod_names[1]].var_names[: self.n_regions][region_mask]
/usr/local/lib/python3.13/site-packages/scvi/model/_multivi.py:619: FutureWarning: The method mod_names is deprecated and will be removed in the future. Use `mod.keys()` instead.
  columns=adata[adata.mod_names[1]].var_names[: self.n_regions][region_mask]

                           prob_da  is_da_fdr  bayes_factor   effect_size  \
chr20:29124775-29125699     0.1252      False     -1.944083 -8.906881e-09
chr1:16644267-16645178      0.2620      False     -1.035599  1.728594e-03
chr12:123972581-123973483   0.2806      False     -0.941487 -4.071712e-03
chr20:50730818-50731721     0.2870      False     -0.909999 -1.299381e-04
chr10:12348918-12349781     0.3032      False     -0.832106  7.737875e-04
...                            ...        ...           ...           ...
chr5:158189492-158190140    0.5238      False      0.095272 -1.417477e-03
chr20:30921873-30922544     0.5244      False      0.097678 -2.025977e-03
chr4:121706383-121707273    0.5248      False      0.099281  1.187399e-04
chr15:101062432-101063348   0.5254      False      0.101688 -1.203101e-03
chr11:19777082-19777941     0.5272      False      0.108908 -8.788817e-04

                           emp_effect     est_prob1     est_prob2  emp_prob1  \
chr20:29124775-29125699     -0.000250  6.462353e-08  5.571665e-08   0.000250
chr1:16644267-16645178      -0.276973  9.235177e-01  9.252463e-01   0.559940
chr12:123972581-123973483   -0.233267  8.226674e-01  8.185956e-01   0.474026
chr20:50730818-50731721     -0.253122  8.281100e-01  8.279801e-01   0.501998
chr10:12348918-12349781     -0.183317  7.893816e-01  7.901554e-01   0.395854
...                               ...           ...           ...        ...
chr5:158189492-158190140    -0.000375  6.009348e-03  4.591871e-03   0.001249
[output shortened]
```

We can demonstrate this on some known marker genes:

First, T-cell marker CD3.

```python
mdata.mod["rna_subset"].var.index
```

Output:

```text
Index(['PLEKHN1', 'HES4', 'ISG15', 'TNFRSF18', 'TNFRSF4', 'TAS1R3', 'ANKRD65',
       'PRDM16', 'SMIM1', 'AJAP1',
       ...
       'SRPK3', 'SSR4', 'RPL10', 'CLIC2', 'LINC00278', 'PRKY', 'UTY', 'TTTY14',
       'EIF1AY', 'AC233755.2'],
      dtype='str', length=4000)
```

```python
np.where(mdata.mod["rna_subset"].var.index == "CD3G")
```

Output:

```text
(array([2489]),)
```

```python
gene_idx = np.where(mdata.mod["rna_subset"].var.index == "CD3G")[0]
mdata.obs["CD3G_imputed"] = imputed_expression.iloc[:, gene_idx]
sc.pl.umap(mdata, color="CD3G_imputed")
```

Output:

```text
[figure]
```

Next, NK-Cell marker gene NCAM1 (CD56):

```python
gene_idx = np.where(mdata.var.index == "NCAM1")[0]
mdata.obs["NCAM1_imputed"] = imputed_expression.iloc[:, gene_idx]
sc.pl.umap(mdata, color="NCAM1_imputed")
```

Output:

```text
[figure]
```

Finally, B-Cell Marker MS4A1:

```python
gene_idx = np.where(mdata.var.index == "MS4A1")[0]
mdata.obs["MS4A1_imputed"] = imputed_expression.iloc[:, gene_idx]
sc.pl.umap(mdata, color="MS4A1_imputed")
```

Output:

```text
[figure]
```

All three marker genes clearly identify their respective populations. Importantly, the imputed gene expression profiles are stable and consistent within that population, **even though many of those cells only measured the ATAC profile of those cells**.

Finaly lets see the most lowly expressed region as was found in the DE above:

```python
region_idx = np.where(mdata.var.index == "chr20:29124775-29125699")[0] - 4000
mdata.obs["chr20:29124775-29125699_imputed"] = imputed_accesssibility.iloc[:, region_idx]
sc.pl.umap(mdata, color="chr20:29124775-29125699_imputed")
```

Output:

```text
[figure]
```
