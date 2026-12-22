# scvi.hub.HubMetadata

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.hub.HubMetadata(scvi_version: 'str', anndata_version: 'str', model_cls_name: 'str', training_data_url: 'str | None' = None, model_parent_module: 'str' = 'scvi.model') -> None
```

```text
Encapsulates the required metadata for `scvi-tools` hub models.

Parameters
----------
scvi_version
    The version of `scvi-tools` that the model was trained with.
anndata_version
    The version of anndata used during model training.
model_cls_name
    The name of the model class.
training_data_url
    Link to the training data used to train the model, if it is too large to be uploaded to the
    hub. This can be a cellxgene explorer session url. However it cannot be a self-hosted
    session -- it must be from the cellxgene portal (https://cellxgene.cziscience.com/).
model_parent_module
    The parent module of the model class. Defaults to `scvi.model`. Change this if you are
    using a model class that is not in the `scvi.model` module, for example, if you are using a
    model class from a custom module.
```

## Main methods

### save

```python
HubMetadata.save(self, save_path: 'str', overwrite: 'bool' = False) -> 'None'
```

```text
Save the metadata to a JSON file.

Parameters
----------
save_path
    The path to which to save the metadata as a JSON file.
overwrite
    Whether to overwrite the file if it already exists.
```

## Other methods

- `from_dir(local_dir: 'str', anndata_version: 'str', map_location: 'torch.device | str | dict | None' = 'cpu', **kwargs)`: Create a `HubMetadata` object from a local directory.
