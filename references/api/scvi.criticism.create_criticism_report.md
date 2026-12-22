# scvi.criticism.create_criticism_report

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.criticism.create_criticism_report(model: scvi.model.base._base_model.BaseModelClass, adata: anndata.AnnData | mudata._core.mudata.MuData | None = None, skip_metrics: list = (), n_samples: int = 5, label_key: str | None = None, save_folder: str | None = None) -> dict
```

```text
Helper function to compute and store criticism metrics for a model.

Parameters
----------
model
    Model to compute metrics on.
adata
    AnnOrMuData to compute metrics on.
skip_metrics
    List of metrics to skip. Can be one of ["cv_cell", "cv_gene", "diff_exp"].
n_samples
    Number of samples to use for posterior predictive check.
label_key
    Key in adata.obs to use as cell type labels. If None, will use the original label key from
    the model.
save_folder
    Path to folder for storing the metrics. Preferred to store in save_path folder of model.
```
