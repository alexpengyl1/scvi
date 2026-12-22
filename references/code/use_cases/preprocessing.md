<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/use_cases/preprocessing.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/use_cases/preprocessing.ipynb -->
<!-- last run with scvi-tools: 1.4.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/use_cases/preprocessing.md; prose and outputs removed -->

# Preprocessing datasets for analysis with scvi-tools

## Dependencies

## Imports and preparing files

```python
import os
import tempfile
from pathlib import Path

import anndata as ad
import mudata as md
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

## scRNA-seq

### Relevant scRNA-seq Tutorials:

### Preprocessing

```python
adata_path = os.path.join(save_dir.name, "lung_atlas.h5ad")

adata = sc.read(
    adata_path,
    backup_url="https://exampledata.scverse.org/scvi-tools/lung_atlas.h5ad",
)
adata
```

```python
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
```

```python
adata.raw = adata  # keep full dimension safe
sc.pp.highly_variable_genes(
    adata,
    n_top_genes=2000,
    flavor="seurat_v3",
    layer="counts",
    subset=True,
    batch_key="batch",  # Change depending on the batch key for your dataset
)
```

```python
# Save preprocessed data for later use
adata.write_h5ad("lung_atlas_preprocessed.h5ad")
```

## scATAC-seq

### Relevant scATAC-seq tutorials:

### Preprocessing

```python
def download_data(save_path: str, fname: str = "atac_pbmc_5k") -> str:
    """Download the data files."""
    data_paths = pooch.retrieve(
        url="https://cf.10xgenomics.com/samples/cell-atac/1.2.0/atac_pbmc_5k_nextgem/atac_pbmc_5k_nextgem_filtered_peak_bc_matrix.tar.gz",
        known_hash="78e536a1508108fa5bd3b411a7484809c011f3403800369b20db05bdbfeb2284",
        fname=fname,
        path=save_path,
        processor=pooch.Untar(),
        progressbar=True,
    )
    return str(Path(data_paths[0]).parent)
```

```python
data_path = download_data(save_dir.name)
```

```python
adata = scvi.data.read_10x_atac(data_path)
adata
```

```python
print("# regions before filtering:", adata.shape[-1])

# compute the threshold: 5% of the cells
min_cells = int(adata.shape[0] * 0.05)
# in-place filtering of regions
sc.pp.filter_genes(adata, min_cells=min_cells)

print("# regions after filtering:", adata.shape[-1])
```

```python
adata.write_h5ad("atac_pbmc_5k_preprocessed.h5ad")
```

## CITE-seq

### Relevant CITE-seq Tutorials

### Preprocessing

```python
def download_data(save_path: str, fname: str = "CITE-seq_pbmc_10k") -> str:
    """Download the data files."""
    if fname == "CITE-seq_pbmc_10k":
        hash = "md5:26d53ffe08b5f7d3b28df61b592d51fb"
        url = "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_protein_v3/pbmc_10k_protein_v3_filtered_feature_bc_matrix.tar.gz"
    else:
        hash = "md5:9be3d672b0445b944ca06a507c3d780b"
        url = "https://cf.10xgenomics.com/samples/cell-exp/3.1.0/5k_pbmc_protein_v3/5k_pbmc_protein_v3_filtered_feature_bc_matrix.tar.gz"

    data_paths = pooch.retrieve(
        url=url,
        known_hash=hash,
        fname=fname,
        path=save_path,
        processor=pooch.Untar(),
        progressbar=True,
    )
    return str(Path(data_paths[0]).parent)
```

```python
data_path1 = download_data(save_dir.name)
data_path2 = download_data(save_dir.name, "CITE-seq_pbmc_5k")
```

```python
mdata1 = muon.read_10x_mtx(data_path1)
mdata2 = muon.read_10x_mtx(data_path2)
```

```python
# Create batch annotations
mdata1.mod["rna"].obs["batch"] = "10kpbmc"
mdata2.mod["rna"].obs["batch"] = "5kpbmc"
```

```python
mdata1
```

```python
mdata2
```

```python
# Make variable names unique
mdata1.mod["rna"].var_names_make_unique()
mdata2.mod["rna"].var_names_make_unique()

# Filter to shared genes and proteins between the two datasets with an inner join
rna_c = ad.concat([mdata1.mod["rna"], mdata2.mod["rna"]])
rna_c.obs_names_make_unique()

prot_c = ad.concat([mdata1.mod["prot"], mdata2.mod["prot"]])
prot_c.obs_names_make_unique()
mdata = md.MuData({"rna": rna_c, "prot": prot_c})
```

```python
mdata
```

```python
def filter_pbmc(mdata):
    # mdata.mod["rna"].var_names_make_unique()
    mdata.mod["rna"].layers["counts"] = mdata.mod["rna"].X.copy()
    sc.pp.normalize_total(mdata.mod["rna"])
    sc.pp.log1p(mdata.mod["rna"])

    sc.pp.highly_variable_genes(
        mdata.mod["rna"],
        n_top_genes=4000,
        flavor="seurat_v3",
        layer="counts",
    )
    # Place subsetted counts in a new modality
    mdata.mod["rna_subset"] = mdata.mod["rna"][:, mdata.mod["rna"].var["highly_variable"]].copy()
    mdata = md.MuData(mdata.mod)

    return mdata
```

```python
mdata = filter_pbmc(mdata)
```

```python
mdata
```

```python
mdata.write("CITE-seq_pbmc_combined_preprocessed.h5mu")
```

## Multiome

### Relevant Multiome Tutorials

### Preprocessing

```python
def load_10x_mudata(url, filename=None, cache_dir=None, hash=None):
    if filename is None:
        filename = url.split("/")[-1]
    path = pooch.retrieve(
        url=url,
        known_hash=hash,
        fname=filename,
        path=cache_dir,
    )
    mdata = muon.read_10x_h5(path)

    return mdata
```

```python
mdata_multiome = load_10x_mudata(
    url="https://cf.10xgenomics.com/samples/cell-arc/2.0.0/10k_PBMC_Multiome_nextgem_Chromium_X/10k_PBMC_Multiome_nextgem_Chromium_X_filtered_feature_bc_matrix.h5",
    hash="md5:cee000a98c8a05d0456add3ff864cdb0",
    cache_dir=save_dir.name,
)
```

```python
mdata_expr = load_10x_mudata(
    url="https://cf.10xgenomics.com/samples/cell-exp/9.0.0/5k_Human_Donor3_PBMC_3p_gem-x_5k_Human_Donor3_PBMC_3p_gem-x/5k_Human_Donor3_PBMC_3p_gem-x_5k_Human_Donor3_PBMC_3p_gem-x_count_sample_filtered_feature_bc_matrix.h5",
    hash="md5:be6fbc95481d813c8113b696ca3c3efd",
    cache_dir=save_dir.name,
)
```

```python
mdata_multiome
```

```python
mdata_expr
```

```python
# Make var names unique
for m in [mdata_expr, mdata_multiome]:
    m.var_names_make_unique()
    m.update()
```

```python
# Create a zero-filled ATAC AnnData with same variables as multiome ATAC
empty_atac = ad.AnnData(
    X=np.zeros((mdata_expr.n_obs, mdata_multiome.mod["atac"].n_vars)),
    var=mdata_multiome.mod["atac"].var.copy(),
    obs=mdata_expr.obs.copy(),
)

# Add ATAC modality to the RNA-only MuData
mdata_expr.mod["atac"] = empty_atac
```

```python
mdata = md.concat([mdata_multiome, mdata_expr], label="dataset")
```

```python
mdata
```

```python
print(mdata.mod["rna"].shape)
sc.pp.filter_genes(mdata.mod["rna"], min_cells=int(mdata.mod["rna"].shape[0] * 0.1))
print(mdata.mod["rna"].shape)
```

```python
print(mdata.mod["atac"].shape)
sc.pp.filter_genes(mdata.mod["atac"], min_cells=int(mdata.mod["atac"].shape[0] * 0.1))
print(mdata.mod["atac"].shape)
```

```python
mdata
```

```python
# save preprocessed data
mdata.write("pbmc_multi_preprocessed.h5mu")
```

## Spatial transcriptomics
