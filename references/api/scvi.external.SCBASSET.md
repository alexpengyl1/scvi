# scvi.external.SCBASSET

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.SCBASSET(adata: 'AnnData', n_bottleneck_layer: 'int' = 32, l2_reg_cell_embedding: 'float' = 0.0, **model_kwargs)
```

```text
Reimplementation of scBasset :cite:p:`Yuan2022`.

Performs representation learning of scATAC-seq data. Original implementation:
https://github.com/calico/scBasset.

We are working to measure the performance of this model compared to the original.

Parameters
----------
adata
    single-cell AnnData object that has been registered via
    :meth:`~scvi.external.SCBASSET.setup_anndata`.
n_bottleneck_layer
    Size of the bottleneck layer
l2_reg_cell_embedding
    L2 regularization for the cell embedding layer. A value, e.g. 1e-8 can be used to improve
    integration performance.
**model_kwargs
    Keyword args for :class:`~scvi.external.scbasset.ScBassetModule`

Examples
--------
>>> adata = anndata.read_h5ad(path_to_sc_anndata)
>>> scvi.data.add_dna_sequence(adata)
>>> adata = adata.transpose()  # regions by cells
>>> scvi.external.SCBASSET.setup_anndata(adata, dna_code_key="dna_code")
>>> model = scvi.external.SCBASSET(adata)
>>> model.train()
>>> adata.varm["X_scbasset"] = model.get_latent_representation()

Notes
-----
See further usage examples in the following tutorials:

1. :doc:`/tutorials/notebooks/atac/scbasset`
2. :doc:`/tutorials/notebooks/atac/scbasset_batch`
```

## Main methods

### setup_anndata

```python
SCBASSET.setup_anndata(adata: 'AnnData', dna_code_key: 'str', layer: 'str | None' = None, batch_key: 'str | None' = None, **kwargs)
```

```text
Sets up the :class:`~anndata.AnnData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
adata
    AnnData object. Rows represent cells, columns represent features.
dna_code_key
    Key in `adata.obsm` with dna sequences encoded as integer code.
layer
    if not `None`, uses this as the key in `adata.layers` for raw count data.
batch_key
    key in `adata.var` for batch information. Categories will automatically be converted
    into integer categories and saved to `adata.var['_scvi_batch']`. If `None`, assigns the
    same batch to all the data.

Notes
-----
The adata object should be in the regions by cells' format. This is due to scBasset
considering regions as observations and cells as variables. This can be simply achieved
by transposing the data, `bdata = adata.transpose()`.
```

### train

```python
SCBASSET.train(self, max_epochs: 'int' = 1000, lr: 'float' = 0.01, accelerator: 'str' = 'auto', devices: 'int | list[int] | str' = 'auto', train_size: 'float | None' = None, validation_size: 'float | None' = None, shuffle_set_split: 'bool' = True, batch_size: 'int' = 128, early_stopping: 'bool' = True, early_stopping_monitor: 'str' = 'auroc_train', early_stopping_mode: "Literal['min', 'max']" = 'max', early_stopping_min_delta: 'float' = 1e-06, datasplitter_kwargs: 'dict | None' = None, plan_kwargs: 'dict | None' = None, **trainer_kwargs)
```

```text
Train the model.

Parameters
----------
max_epochs
    Number of epochs to train for
lr
    Learning rate for optimization.
accelerator
    Supports passing different accelerator types `("cpu", "gpu", "tpu", "ipu", "hpu",
    "mps, "auto")` as well as custom accelerator instances.
devices
    The devices to use. Can be set to a non-negative index (`int` or `str`), a sequence
    of device indices (`list` or comma-separated `str`), the value `-1` to indicate all
    available devices, or `"auto"` for automatic selection based on the chosen
    `accelerator`. If set to `"auto"` and `accelerator` is not determined to be `"cpu"`,
    then `devices` will be set to the first available device.
train_size
    Size of the training set in the range [0.0, 1.0].
validation_size
    Size of the test set. If `None`, defaults to 1 - `train_size`. If
    `train_size + validation_size < 1`, the remaining cells belong to a test set.
shuffle_set_split
    Whether to shuffle indices before splitting. If `False`, the val, train, and test set
    are split in the sequential order of the data according to `validation_size` and
    `train_size` percentages.
batch_size
    Minibatch size to use during training.
early_stopping
    Perform early stopping. Additional arguments can be passed in `**kwargs`.
    See :class:`~scvi.train.Trainer` for further options.
early_stopping_monitor
    Metric logged during validation set epoch. The available metrics will depend on
    the training plan class used. We list the most common options here in the typing.
early_stopping_mode
    In 'min' mode, training will stop when the quantity monitored has stopped decreasing,
    and in 'max' mode it will stop when the quantity monitored has stopped increasing.
early_stopping_min_delta
    Minimum change in the monitored quantity to qualify as an improvement,
    i.e., an absolute change of less than min_delta, will count as no improvement.
datasplitter_kwargs
    Additional keyword arguments passed into :class:`~scvi.dataloaders.DataSplitter`.
plan_kwargs
    Keyword args for :class:`~scvi.train.TrainingPlan`. Keyword arguments passed to
    `train()` will overwrite values present in `plan_kwargs`, when appropriate.
**trainer_kwargs
    Other keyword args for :class:`~scvi.train.Trainer`.
```

### get_latent_representation

```python
SCBASSET.get_latent_representation(self) -> 'np.ndarray'
```

```text
Returns the latent representation of the cells.

Returns
-------
latent representation (n_cells, n_latent)
```

### get_normalized_expression

```python
SCBASSET.get_normalized_expression(self, *args, **kwargs)
```

```text
Not implemented for this model class.

Available in RNA models that inherit from
:class:`~scvi.model.base.RNASeqMixin`.

Raises
------
NotImplementedError
```

### differential_abundance

```python
SCBASSET.differential_abundance(self, *args, **kwargs)
```

```text
Not implemented for this model class.

Available in models that inherit from
:class:`~scvi.model.base.VAEMixin`.

Raises
------
NotImplementedError
```

### save

```python
SCBASSET.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
```

```text
Save the state of the model.

Neither the trainer optimizer state nor the trainer history are saved.
Model files are not expected to be reproducibly saved and loaded across versions
until we reach version 1.0.

Parameters
----------
dir_path
    Path to a directory.
prefix
    Prefix to prepend to saved file names.
overwrite
    Overwrite existing data or not. If `False` and directory
    already exists at `dir_path`, an error will be raised.
save_anndata
    If True, also saves the anndata
save_kwargs
    Keyword arguments passed into :func:`~torch.save`.
legacy_mudata_format
    If ``True``, saves the model ``var_names`` in the legacy format if the model was
    trained with a :class:`~mudata.MuData` object. The legacy format is a flat array with
    variable names across all modalities concatenated, while the new format is a dictionary
    with keys corresponding to the modality names and values corresponding to the variable
    names for each modality.
datamodule
    ``EXPERIMENTAL`` A :class:`~lightning.pytorch.core.LightningDataModule` instance to use
    for training in place of the default :class:`~scvi.dataloaders.DataSplitter`. Can only
    be passed in if the model was not initialized with :class:`~anndata.AnnData`.
anndata_write_kwargs
    Kwargs for :meth:`~anndata.AnnData.write`
```

### load

```python
SCBASSET.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
```

```text
Instantiate a model from the saved output.

Parameters
----------
dir_path
    Path to saved outputs.
adata
    AnnData organized in the same way as data used to train model.
    It is not necessary to run setup_anndata,
    as AnnData is validated against the saved `scvi` setup dictionary.
    If None, will check for and load anndata saved with the model.
    If False, will load the model without AnnData.
accelerator
    Supports passing different accelerator types `("cpu", "gpu", "tpu", "ipu", "hpu",
    "mps, "auto")` as well as custom accelerator instances.
device
    The device to use. Can be set to a non-negative index (`int` or `str`) or `"auto"`
    for automatic selection based on the chosen accelerator. If set to `"auto"` and
    `accelerator` is not determined to be `"cpu"`, then `device` will be set to the
    first available device.
prefix
    Prefix of saved file names.
backup_url
    URL to retrieve saved outputs from if not present on disk.
datamodule
    ``EXPERIMENTAL`` A :class:`~lightning.pytorch.core.LightningDataModule` instance to use
    for training in place of the default :class:`~scvi.dataloaders.DataSplitter`. Can only
    be passed in if the model was not initialized with :class:`~anndata.AnnData`.
allowed_classes_names_list
    list of allowed classes names to be loaded (besides the original class name)

Returns
-------
Model with loaded state dictionaries.

Examples
--------
>>> model = ModelClass.load(save_path, adata)
>>> model.get_....
```

## Other methods

- `convert_legacy_save(dir_path: 'str', output_dir_path: 'str', overwrite: 'bool' = False, prefix: 'str | None' = None, **save_kwargs) -> 'None'`: Converts a legacy saved model (<v0.15.0) to the updated save format.
- `data_registry(self, registry_key: 'str') -> 'np.ndarray | pd.DataFrame'`: Returns the object in AnnData associated with the key in the data registry.
- `deregister_manager(self, adata: 'AnnData | None' = None)`: Deregisters the :class:`~scvi.data.AnnDataManager` instance associated with `adata`.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_cell_bias(self) -> 'np.ndarray'`: Returns the cell-specific bias term.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
- `get_tf_activity(self, tf: 'str', genome: 'str' = 'human', motif_dir: 'str | None' = None, lib_size_norm: 'bool | None' = True, batch_size: 'int' = 256) -> 'np.ndarray'`: Infer transcription factor activity using a motif injection procedure.
- `get_var_names(self, legacy_mudata_format=False) -> 'dict'`: Variable names of input data.
- `load_registry(dir_path: 'str', prefix: 'str | None' = None) -> 'dict'`: Return the full registry saved with the model.
- `register_manager(adata_manager: 'AnnDataManager')`: Registers an :class:`~scvi.data.AnnDataManager` instance with this model class.
- `setup_annbatch(collection_path: 'str | None' = None, paths: 'list[str] | None' = None, batch_key: 'str | None' = None, labels_key: 'str | None' = None, sample_key: 'str | None' = None, unlabeled_category: 'str' = 'Unknown', layer: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, rebuild: 'bool' = True, batch_size: 'int' = 4096, chunk_size: 'int' = 256, preload_nchunks: 'int' = 32, preload_to_gpu: 'bool' = True, dataset_size: 'int | str' = '20GB', shuffle: 'bool' = False, var_subset: 'list[str] | None' = None, merge: "Literal['same', 'unique', 'first', 'only'] | None" = None, adatas: 'list[AnnData] | None' = None, use_class_sampler: 'bool' = False, class_sampler_key: 'str | None' = None, class_weights=None)`: Set up a model from on-disk AnnData files via the annbatch streaming loader.
- `to_device(self, device: 'str | int | torch.device')`: Move the model to the device.
- `transfer_fields(self, adata: 'AnnOrMuData', **kwargs) -> 'AnnData'`: Transfer fields from a model to an AnnData object.
- `update_setup_method_args(self, setup_method_args: 'dict')`: Update setup method args.
- `view_anndata_setup(self, adata: 'AnnOrMuData | None' = None, hide_state_registries: 'bool' = False) -> 'None'`: Print summary of the setup for the initial AnnData or a given AnnData object.
- `view_registry(self, hide_state_registries: 'bool' = False) -> 'None'`: Prints summary of the registry.
- `view_setup_args(dir_path: 'str', prefix: 'str | None' = None) -> 'None'`: Print args used to setup a saved model.
- `view_setup_method_args(self) -> 'None'`: Prints setup kwargs used to produce a given registry.
