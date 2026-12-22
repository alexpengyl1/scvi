# scvi.external.Decipher

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.Decipher(adata: anndata.AnnData, **kwargs)
```

```text
Decipher model for single-cell data analysis :cite:p:`Nazaret24`.

Parameters
----------
adata
    AnnData object that has been registered via
    :meth:`~scvi.external.Decipher.setup_anndata`.
dim_v
    Dimension of the interpretable latent space v.
dim_z
    Dimension of the intermediate latent space z.
layers_v_to_z
    Hidden layer sizes for the v to z decoder network.
layers_z_to_x
    Hidden layer sizes for the z to x decoder network.
beta
    Regularization parameter for the KL divergence.
```

## Main methods

### setup_anndata

```python
Decipher.setup_anndata(adata: anndata.AnnData, layer: str | None = None, **kwargs) -> anndata.AnnData | None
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
Decipher.train(self, max_epochs: int | None = None, accelerator: str = 'auto', device: int | str = 'auto', train_size: float = 0.9, validation_size: float | None = None, shuffle_set_split: bool = True, batch_size: int = 128, early_stopping: bool = False, training_plan: scvi.external.decipher._trainingplan.DecipherTrainingPlan | None = None, datasplitter_kwargs: dict | None = None, plan_kwargs: dict | None = None, **trainer_kwargs)
```

```text
Train the model.

Wraps :meth:`~scvi.model.base.PyroSviTrainMixin.train` with Decipher-specific
defaults (``early_stopping_monitor="nll_validation"`` and ``drop_last=True``).

Parameters
----------
max_epochs
    Number of passes through the dataset.
accelerator
    Supports passing different accelerator types ``("cpu", "gpu", "tpu", "ipu",
    "hpu", "mps", "auto")`` as well as custom accelerator instances.
device
    The device to use. Can be set to a non-negative index (int or str) or ``"auto"``
    for automatic selection.
train_size
    Size of training set in the range ``[0.0, 1.0]``.
validation_size
    Size of the validation set. If ``None``, defaults to ``1 - train_size``.
shuffle_set_split
    Whether to shuffle indices before splitting.
batch_size
    Minibatch size to use during training.
early_stopping
    Perform early stopping. Additional arguments can be passed in ``**trainer_kwargs``.
training_plan
    Training plan instance. If ``None``,
    a default ``DecipherTrainingPlan`` is used.
datasplitter_kwargs
    Additional keyword arguments passed into :class:`~scvi.dataloaders.DataSplitter`.
plan_kwargs
    Keyword arguments for ``DecipherTrainingPlan``.
**trainer_kwargs
    Additional keyword arguments passed to :class:`~scvi.train.Trainer`.
```

### get_latent_representation

```python
Decipher.get_latent_representation(self, adata: anndata.AnnData | None = None, indices: collections.abc.Sequence[int] | None = None, batch_size: int | None = None, give_z: bool = False) -> numpy.ndarray
```

```text
Get the latent representation of the data.

Parameters
----------
adata
    AnnData object with the data to get the latent representation of.
indices
    Indices of the data to get the latent representation of.
batch_size
    Batch size to use for the data loader.
give_z
    Whether to return the intermediate latent space z or the top-level
    latent space v.
```

### get_normalized_expression

```python
Decipher.get_normalized_expression(self, *args, **kwargs)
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
Decipher.differential_abundance(self, *args, **kwargs)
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
Decipher.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
Decipher.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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

- `compute_decipher_time(adata: anndata.AnnData, cluster_obs_key: str, trajectory: scvi.external.decipher.utils._trajectory.Trajectory, n_neighbors: int = 10) -> numpy.ndarray`: Compute the decipher time for each cell, based on the inferred trajectories.
- `compute_gene_patterns(self, adata: anndata.AnnData, trajectory: scvi.external.decipher.utils._trajectory.Trajectory, l_scale: float = 10000, n_samples: int = 100) -> dict[str, numpy.ndarray]`: Compute the gene patterns for a trajectory.
- `compute_imputed_gene_expression(self, adata: anndata.AnnData | None = None, indices: collections.abc.Sequence[int] | None = None, batch_size: int | None = None, compute_covariances: bool = False, v_obsm_key: str | None = None, z_obsm_key: str | None = None) -> numpy.ndarray | tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]`: Impute gene expression from the decipher model.
- `convert_legacy_save(dir_path: 'str', output_dir_path: 'str', overwrite: 'bool' = False, prefix: 'str | None' = None, **save_kwargs) -> 'None'`: Converts a legacy saved model (<v0.15.0) to the updated save format.
- `data_registry(self, registry_key: 'str') -> 'np.ndarray | pd.DataFrame'`: Returns the object in AnnData associated with the key in the data registry.
- `deregister_manager(self, adata: 'AnnData | None' = None)`: Deregisters the :class:`~scvi.data.AnnDataManager` instance associated with `adata`.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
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
