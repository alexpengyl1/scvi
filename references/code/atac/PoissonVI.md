<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/atac/PoissonVI.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/atac/PoissonVI.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/atac/PoissonVI.md; prose and outputs removed -->

# PoissonVI: Analyzing quantitative scATAC-seq fragment counts

```python
import os
import tempfile
from pathlib import Path

import pooch
import scanpy as sc
import scvi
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

## Download and preprocess data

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
(adata.X == 1).sum()
```

```python
(adata.X == 2).sum()
```

```python
scvi.data.reads_to_fragments(adata)
```

```python
adata
```

```python
(adata.layers["fragments"] == 1).sum()
```

```python
(adata.layers["fragments"] == 2).sum()
```

```python
print("# regions before filtering:", adata.shape[-1])

# compute the threshold: 5% of the cells
min_cells = int(adata.shape[0] * 0.05)
# in-place filtering of regions
sc.pp.filter_genes(adata, min_cells=min_cells)

print("# regions after filtering:", adata.shape[-1])
```

## Set up, train, save, and load the model

```python
scvi.external.POISSONVI.setup_anndata(adata, layer="fragments")
```

```python
model = scvi.external.POISSONVI(adata)
model.train()
```

```python
model_dir = os.path.join(save_dir.name, "poissonvi_pbmc")
```

```python
model.save(model_dir, overwrite=True)
```

```python
model = scvi.external.POISSONVI.load(model_dir, adata=adata)
```

## Visualizing and analyzing the latent space

```python
POISSONVI_LATENT_KEY = "X_poissonvi"

latent = model.get_latent_representation()
adata.obsm[POISSONVI_LATENT_KEY] = latent
latent.shape
```

```python
POISSONVI_CLUSTERS_KEY = "clusters_poissonvi"

# compute the k-nearest-neighbor graph that is used in both clustering and umap algorithms
sc.pp.neighbors(adata, use_rep=POISSONVI_LATENT_KEY)
# compute the umap
sc.tl.umap(adata, min_dist=0.2)
# cluster the space (we use a lower resolution to get fewer clusters than the default)
sc.tl.leiden(adata, key_added=POISSONVI_CLUSTERS_KEY, resolution=0.2)
```

```python
sc.pl.umap(adata, color=POISSONVI_CLUSTERS_KEY)
```

## Differential accessibility

```python
da_peaks = model.differential_accessibility(
    adata, groupby=POISSONVI_CLUSTERS_KEY, group1="3", mode="vanilla", two_sided=False
)
```

```python
da_peaks_filt = da_peaks[(da_peaks.emp_prob1 >= 0.05)]
```

```python
da_peaks_filt.head(10)
```

```python
sc.pl.umap(adata, color=da_peaks_filt.index[:4], layer="fragments", vmax="p99.0")
```
