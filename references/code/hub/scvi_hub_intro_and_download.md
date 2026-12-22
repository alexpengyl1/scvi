<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/hub/scvi_hub_intro_and_download.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/hub/scvi_hub_intro_and_download.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/hub/scvi_hub_intro_and_download.md; prose and outputs removed -->

# Using scvi-hub to download pretrained scvi-tools models

```python
import tempfile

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

## Overview

### What is Hugging Face 🤗?

### What is scvi-hub?

### Anatomy of a pretrained scvi-tools model on the HF model hub

### \_scvi_required_metadata.json

### Glossary

### Code overview

## Download models

```python
from scvi.hub import HubModel
```

```python
hmo = HubModel.pull_from_huggingface_hub(
    repo_name="scvi-tools/test-scvi",
    cache_dir=save_dir.name,
    revision="main",
)
```

```python
hmo.model
```

```python
hmo.adata
```

## Large training data

## Versioning

## Next steps
