# scvi.hub.HubModelCardHelper

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.hub.HubModelCardHelper(license_info: 'str', model_cls_name: 'str', model_init_params: 'dict', model_setup_anndata_args: 'dict', model_summary_stats: 'dict', model_data_registry: 'dict', scvi_version: 'str', anndata_version: 'str', data_modalities: 'list[str]' = <factory>, tissues: 'list[str]' = <factory>, data_is_annotated: 'bool | None' = None, data_is_minified: 'bool | None' = None, training_data_url: 'str | None' = None, training_code_url: 'str | None' = None, model_parent_module: 'str' = 'scvi.model', description: 'str' = 'To be added...', references: 'str' = 'To be added...', metrics_report: 'str | None' = None) -> None
```

```text
A helper for creating a `ModelCard` for `scvi-tools` hub models.

Parameters
----------
license_info
    The license information for the model.
model_cls_name
    The name of the model class.
model_init_params
    The model initialization parameters.
model_setup_anndata_args
    The arguments used to call ``setup_anndata`` during model training.
model_summary_stats
    The model summary statistics.
model_data_registry
    The model data registry.
scvi_version
    The version of `scvi-tools` that the model was trained with.
anndata_version
    The version of anndata used during model training.
data_modalities
    The modalities of the training data.
tissues
    The tissues of the training data.
data_is_annotated
    Whether the training data is annotated.
data_is_minified
    Whether the training data uploaded with the model has been minified.
training_data_url
    Link to the training data used to train the model, if it is too large to be uploaded to the
    hub. This can be a cellxgene explorer session url. However it cannot be a self-hosted
    session -- it must be from the cellxgene portal (https://cellxgene.cziscience.com/).
training_code_url
    Link to the code used to train the model.
model_parent_module
    The parent module of the model class. Defaults to `scvi.model`. Change this if you are
    using a model class that is not in the `scvi.model` module, for example, if you are using a
    model class from a custom module.
description
    A description of the model.
references_
    A list of references for the model.
metrics_report
    A dictionary containing the metrics report for the model.

Notes
-----
It is not required to use this class to create a `ModelCard`. But this helps you do so in a way
that is consistent with most other `scvi-tools` hub models. You can think of this as a
template. The actual template string used can be found in ``scvi.template``. The resulting
huggingface :class:`~huggingface_hub.ModelCard` can be accessed via the
:meth:`~scvi.hub.HubModel.model_card` property.
```

## Other methods

- `from_dir(local_dir: 'str', license_info: 'str', anndata_version: 'str', metrics_report: 'str | None' = None, data_is_minified: 'bool | None' = None, map_location: 'torch.device | str | dict | None' = 'cpu', **kwargs)`: Create a `HubModelCardHelper` object from a local directory.
