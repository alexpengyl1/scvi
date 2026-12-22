# scvi.model.AmortizedLDA

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.model.AmortizedLDA(adata: 'AnnData', n_topics: 'int' = 20, n_hidden: 'int' = 128, cell_topic_prior: 'float | Sequence[float] | None' = None, topic_feature_prior: 'float | Sequence[float] | None' = None)
```

```text
Amortized Latent Dirichlet Allocation :cite:p:`Blei03`.

Parameters
----------
adata
    AnnData object that has been registered via :meth:`~scvi.model.AmortizedLDA.setup_anndata`.
n_topics
    Number of topics to model.
n_hidden
    Number of nodes in the hidden layer of the encoder.
cell_topic_prior
    Prior of cell topic distribution. If `None`, defaults to `1 / n_topics`.
topic_feature_prior
    Prior of topic feature distribution. If `None`, defaults to `1 / n_topics`.

Examples
--------
>>> adata = anndata.read_h5ad(path_to_anndata)
>>> scvi.model.AmortizedLDA.setup_anndata(adata)
>>> model = scvi.model.AmortizedLDA(adata)
>>> model.train()
>>> feature_by_topic = model.get_feature_by_topic()
>>> adata.obsm["X_LDA"] = model.get_latent_representation()

Notes
-----
See further usage examples in the following tutorial:

1. :doc:`/tutorials/notebooks/scrna/amortized_lda`
```

## Main methods

### setup_anndata

```python
AmortizedLDA.setup_anndata(adata: 'AnnData', layer: 'str | None' = None, **kwargs) -> 'AnnData | None'
```

```text
Sets up the :class:`~anndata.AnnData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
adata
    AnnData object. Rows represent cells, columns represent features.
layer
    if not `None`, uses this as the key in `adata.layers` for raw count data.
```

### train

```python
AmortizedLDA.train(self, max_epochs: 'int | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', train_size: 'float | None' = None, validation_size: 'float | None' = None, shuffle_set_split: 'bool' = True, batch_size: 'int' = 128, early_stopping: 'bool' = False, lr: 'float | None' = None, training_plan: 'PyroTrainingPlan | None' = None, datasplitter_kwargs: 'dict | None' = None, plan_config: 'KwargsLike | None' = None, plan_kwargs: 'KwargsLike | None' = None, trainer_config: 'KwargsLike | None' = None, **trainer_kwargs)
```

```text
Train the model.

Parameters
----------
max_epochs
    Number of passes through the dataset. If `None`, defaults to
    `np.min([round((20000 / n_cells) * 400), 400])`
accelerator
    Supports passing different accelerator types `("cpu", "gpu", "tpu", "ipu", "hpu",
    "mps, "auto")` as well as custom accelerator instances.
device
    The device to use. Can be set to a non-negative index (`int` or `str`) or `"auto"`
    for automatic selection based on the chosen accelerator. If set to `"auto"` and
    `accelerator` is not determined to be `"cpu"`, then `device` will be set to the
    first available device.
train_size
    Size of training set in the range [0.0, 1.0].
validation_size
    Size of the test set. If `None`, defaults to 1 - `train_size`. If
    `train_size + validation_size < 1`, the remaining cells belong to a test set.
shuffle_set_split
    Whether to shuffle indices before splitting. If `False`, the val, train, and test set
    are split in the sequential order of the data according to `validation_size` and
    `train_size` percentages.
batch_size
    Minibatch size to use during training. If `None`, no minibatching occurs and all
    data is copied to device (e.g., GPU).
early_stopping
    Perform early stopping. Additional arguments can be passed in `**kwargs`.
    See :class:`~scvi.train.Trainer` for further options.
lr
    Optimiser learning rate (default optimiser is :class:`~pyro.optim.clipped_adam.ClippedAdam`).
    Specifying optimiser via plan_kwargs overrides this choice of lr.
training_plan
    Training plan :class:`~scvi.train.PyroTrainingPlan`.
datasplitter_kwargs
    Additional keyword arguments passed into :class:`~scvi.dataloaders.DataSplitter`.
plan_kwargs
    Keyword args for :class:`~scvi.train.PyroTrainingPlan`. Keyword arguments passed to
    `train()` will overwrite values present in `plan_kwargs`, when appropriate.
plan_config
    Configuration object or mapping used to build
    :class:`~scvi.train.PyroTrainingPlan`. Values in ``plan_kwargs`` and explicit arguments
    take precedence.
trainer_config
    Configuration object or mapping used to build :class:`~scvi.train.Trainer`. Values in
    ``trainer_kwargs`` and explicit arguments take precedence.
**trainer_kwargs
    Other keyword args for :class:`~scvi.train.Trainer`.
```

### get_latent_representation

```python
AmortizedLDA.get_latent_representation(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, n_samples: 'int' = 5000) -> 'pd.DataFrame'
```

```text
Converts a count matrix to an inferred topic distribution.

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData. If `None`, defaults to the
    AnnData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
n_samples
    Number of samples to take for the Monte-Carlo estimate of the mean.

Returns
-------
A `n_obs x n_topics` Pandas DataFrame containing the normalized estimate
of the topic distribution for each observation.
```

### get_normalized_expression

```python
AmortizedLDA.get_normalized_expression(self, *args, **kwargs)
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
AmortizedLDA.differential_abundance(self, *args, **kwargs)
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
AmortizedLDA.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
AmortizedLDA.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None) -> 'float'`: Return the ELBO for the data.
- `get_feature_by_topic(self, n_samples=5000) -> 'pd.DataFrame'`: Gets a Monte-Carlo estimate of the expectation of the feature by topic matrix.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_perplexity(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None) -> 'float'`: Computes approximate perplexity for `adata`.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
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
