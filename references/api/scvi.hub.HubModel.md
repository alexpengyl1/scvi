# scvi.hub.HubModel

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.hub.HubModel(local_dir: 'str', repo_name: 'str | None' = None, metadata: 'HubMetadata | str | None' = None, model_card: 'HubModelCardHelper | ModelCard | str | None' = None)
```

```text
Wrapper for :class:`~scvi.model.base.BaseModelClass` backed by HuggingFace Hub.

Parameters
----------
repo_name
    ID of the huggingface repo where this model is uploaded
local_dir
    Local directory where the data and pre-trained model reside.
metadata
    Either an instance of :class:`~scvi.hub.HubMetadata` that contains the required metadata
    for this model, or a path to a file on disk where this metadata can be read from.
model_card
    The model card for this pre-trained model. Model card is a Markdown file that describes the
    pre-trained model/data and is displayed on HuggingFace. This can be either an instance of
    :class:`~huggingface_hub.ModelCard` or an instance of :class:`~scvi.hub.HubModelCardHelper`
    that wraps the model card or a path to a file on disk where the model card can be read
    from.

Notes
-----
See further usage examples in the following tutorials:

1. :doc:`/tutorials/notebooks/hub/scvi_hub_intro_and_download`
2. :doc:`/tutorials/notebooks/hub/scvi_hub_upload_and_large_files`
```

## Main methods

### save

```python
HubModel.save(self, overwrite: 'bool' = False) -> 'None'
```

```text
Save the model card and metadata to the model directory.

Parameters
----------
overwrite
    Whether to overwrite existing files.
```

## Other methods

- `load_model(self, adata: 'AnnData | None' = None, accelerator: 'str' = 'auto', device: 'str | int | None' = 'auto')`: Loads the model.
- `pull_from_huggingface_hub(repo_name: 'str', cache_dir: 'str | None' = None, revision: 'str | None' = None, pull_anndata: 'bool' = True, **kwargs)`: Download the given model repo from huggingface.
- `pull_from_s3(s3_bucket: 'str', s3_path: 'str', pull_anndata: 'bool' = True, cache_dir: 'str | None' = None, unsigned: 'bool' = False, **kwargs) -> 'HubModel'`: Download a :class:`~scvi.hub.HubModel` from an S3 bucket.
- `push_to_huggingface_hub(self, repo_name: 'str', repo_token: 'str | None' = None, repo_create: 'bool' = False, repo_create_kwargs: 'dict | None' = None, collection_name: 'str | None' = None, push_anndata: 'bool' = True, **kwargs)`: Push this model to huggingface.
- `push_to_s3(self, s3_bucket: 'str', s3_path: 'str', push_anndata: 'bool' = True, **kwargs)`: Upload the :class:`~scvi.hub.HubModel` to an S3 bucket.
- `read_adata(self) -> 'None'`: Reads the data from disk (``self._adata_path``).
- `read_large_training_adata(self) -> 'None'`: Downloads the large training adata.
- `read_mudata(self) -> 'None'`: Reads the data from disk (``self._mudata_path``).
