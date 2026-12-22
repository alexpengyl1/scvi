<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/quick_start/data_loading.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/quick_start/data_loading.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/quick_start/data_loading.md; prose and outputs removed -->

# Data loading and preparation

```python
import os
import tempfile

import anndata
import muon
import numpy as np
import pooch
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

```python
save_dir = tempfile.TemporaryDirectory()
```

## Loading data

### PBMC3k

```python
pbmc3k_path = os.path.join(save_dir.name, "pbmc3k.h5ad")

pbmc3k = sc.read(filename=pbmc3k_path, backup_url="http://falexwolf.de/data/pbmc3k_raw.h5ad")
pbmc3k
```

```python
pbmc3k.var.head()
```

### PBMC5k

```python
def download_data(
    save_path: str, fname: str = "pbmc5k_protein_filtered_feature_bc_matrix.h5"
) -> str:
    """Download the data files."""
    return pooch.retrieve(
        url="https://cf.10xgenomics.com/samples/cell-exp/3.0.2/5k_pbmc_protein_v3/5k_pbmc_protein_v3_filtered_feature_bc_matrix.h5",
        known_hash="7695e6b1888bdae6f53b3a28a99f0a0cdf387d1685e330a597cdd4b5541f8abd",
        fname=fname,
        path=save_path,
    )
```

```python
h5_path = download_data(save_dir.name)
```

```python
pbmc5k = muon.read_10x_h5(h5_path)
```

```python
pbmc5k
```

```python
pbmc5k.var_names_make_unique()
```

### Concatenate the datasets

```python
adata = anndata.concat([pbmc3k, pbmc5k.mod["rna"]], join="inner", label="batch")
```

```python
adata.obs.sample(n=5)
```

## Preprocessing the data

```python
print("# cells, # genes before filtering:", adata.shape)

sc.pp.filter_genes(adata, min_counts=3)
sc.pp.filter_cells(adata, min_counts=3)

print("# cells, # genes after filtering:", adata.shape)
```

```python
adata.layers["counts"] = adata.X.copy()
```

```python
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
```

```python
adata.raw = adata
```

```python
mdata = muon.MuData({"rna": adata.copy(), "log_norm_rna": adata.copy()}, axis=-1)
# Now rna is count-based and log_norm_rna is log-normalized
mdata.mod["rna"].X = mdata.mod["rna"].layers["counts"]
del mdata.mod["rna"].raw
del mdata.mod["rna"].layers["counts"]
del mdata.mod["log_norm_rna"].layers["counts"]
mdata
```

## Register the data with scvi-tools

### Basic case

```python
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="batch")
```

### CITE-seq case

#### `setup_mudata`

```python
# totalVI requires dense protein data
pbmc5k.mod["prot"].X = (
    np.asarray(pbmc5k.mod["prot"].X.A)
    if hasattr(pbmc5k.mod["prot"].X, "A")
    else np.asarray(pbmc5k.mod["prot"].X.toarray())
)
scvi.model.TOTALVI.setup_mudata(
    pbmc5k,
    protein_layer=None,
    rna_layer=None,
    modalities={"protein_layer": "prot", "rna_layer": "rna"},
)
```

#### `setup_anndata`

```python
adata_pbm5k = pbmc5k.mod["rna"]
adata_pbm5k.obsm["prot"] = pbmc5k.mod["prot"].to_df()

scvi.model.TOTALVI.setup_anndata(
    adata_pbm5k,
    protein_expression_obsm_key="prot",
)
```

### Viewing the scvi-tools data setup

```python
model = scvi.model.TOTALVI(adata_pbm5k)
model.view_anndata_setup(adata_pbm5k)
```
