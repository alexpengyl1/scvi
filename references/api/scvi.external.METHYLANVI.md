# scvi.external.METHYLANVI

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.METHYLANVI(mdata: 'MuData', n_hidden: 'int' = 128, n_latent: 'int' = 10, n_layers: 'int' = 1, dropout_rate: 'float' = 0.1, likelihood: "Literal['betabinomial', 'binomial']" = 'betabinomial', dispersion: "Literal['region', 'region-cell']" = 'region', linear_classifier: 'bool' = False, **model_kwargs)
```

```text
Methylation annotation using variational inference :cite:p:`Weinberger23`.

Inspired from M1 + M2 model, as described in (https://arxiv.org/pdf/1406.5298.pdf).

Parameters
----------
mdata
    MuData object registered via :meth:`~scvi.external.METHYLANVI.setup_mudata`.
n_hidden
    Number of nodes per hidden layer.
n_latent
    Dimensionality of the latent space.
n_layers
    Number of hidden layers used for encoder and decoder NNs.
dropout_rate
    Dropout rate for neural networks.
likelihood
    One of
    * ``'betabinomial'`` - BetaBinomial distribution
    * ``'binomial'`` - Binomial distribution
dispersion
    One of the following
    * ``'region'`` - dispersion parameter of BetaBinomial is constant per region across cells
    * ``'region-cell'`` - dispersion can differ for every region in every cell
linear_classifier
    If ``True``, uses a single linear layer for classification instead of a
    multi-layer perceptron.
**model_kwargs
    Keyword args for :class:`~scvi.external.methylvi.METHYLANVAE`

Examples
--------
>>> mdata = mudata.read_h5mu(path_to_mudata)
>>> scvi.external.methylvi.METHYLANVI.setup_mudata(
...     mdata, labels_key="labels", unlabeled_category="Unknown"
... )
>>> vae = scvi.external.methylvi.METHYLANVI(mdata)
>>> vae.train()
>>> mdata.obsm["X_scVI"] = vae.get_latent_representation()
>>> mdata.obs["pred_label"] = vae.predict()
```

## Main methods

### setup_anndata

```python
METHYLANVI.setup_anndata(adata: 'AnnData', **kwargs) -> 'AnnData | None'
```

```text
Sets up the :class:`~anndata.AnnData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
adata
    AnnData object. Rows represent cells, columns represent features.

Returns
-------
None. Adds the following fields:

.uns['_scvi']
    `scvi` setup dictionary
.obs['_scvi_labels']
    labels encoded as integers
.obs['_scvi_batch']
    batch encoded as integers
```

### setup_mudata

```python
METHYLANVI.setup_mudata(mdata: 'MuData', mc_layer: 'str', cov_layer: 'str', labels_key: 'str', unlabeled_category: 'str', methylation_contexts: 'Iterable[str]', batch_key: 'str | None' = None, categorical_covariate_keys: 'Iterable[str] | None' = None, modalities=None, **kwargs)
```

```text
Sets up the :class:`~mudata.MuData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
mdata
    MuData object. Rows represent cells, columns represent features.
mc_layer
    Layer containing methylated cytosine counts for each set of methylation features.
cov_layer
    Layer containing total coverage counts for each set of methylation features.
labels_key
    Obs field in `mdata` object containing cell type labels
unlabeled_category
    Value of `mdata.obs[labels_key]` representing an unknown cell type label
methylation_contexts
    List of modality fields in `mdata` object representing different methylation contexts.
    Each context must be equipped with a layer containing the number of methylated counts
    (specified by `mc_layer`) and total number of counts (specified by `cov_layer`) for
    each genomic region feature.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
categorical_covariate_keys
    keys in `adata.obs` that correspond to categorical data.
    These covariates can be added in addition to the batch covariate and are also treated as
    nuisance factors (i.e., the model tries to minimize their effects on the latent space). Thus,
    these should not be used for biologically-relevant factors that you do _not_ want to correct
    for.
modalities
    Dictionary mapping parameters to modalities.

Examples
--------
>>> METHYLANVI.setup_mudata(
...     mdata,
...     mc_layer="mc",
...     cov_layer="cov",
...     labels_key="CellType",
...     unlabeled_category="Unknown",
...     methylation_contexts=["mCG", "mCH"],
...     categorical_covariate_keys=["Platform"],
...     modalities={"categorical_covariate_keys": "mCG"},
... )
```

### train

```python
METHYLANVI.train(self, max_epochs: 'int | None' = None, n_samples_per_label: 'float | None' = None, check_val_every_n_epoch: 'int | None' = None, train_size: 'float' = 0.9, validation_size: 'float | None' = None, shuffle_set_split: 'bool' = True, batch_size: 'int' = 128, accelerator: 'str' = 'auto', devices: 'int | list[int] | str' = 'auto', adversarial_classifier: 'bool | None' = None, datasplitter_kwargs: 'dict | None' = None, plan_config: 'KwargsLike | None' = None, plan_kwargs: 'KwargsLike | None' = None, datamodule: 'LightningDataModule | None' = None, trainer_config: 'KwargsLike | None' = None, **trainer_kwargs)
```

```text
Train the model.

Parameters
----------
max_epochs
    Number of passes through the dataset for semisupervised training.
n_samples_per_label
    Number of subsamples for each label class to sample per epoch. By default, there
    is no label subsampling.
check_val_every_n_epoch
    Frequency with which metrics are computed on the data for the validation set for both
    the unsupervised and semisupervised trainers. If you'd like a different frequency for
    the semisupervised trainer, set check_val_every_n_epoch in semisupervised_train_kwargs.
train_size
    Size of the training set in the range [0.0, 1.0].
validation_size
    Size of the test set. If `None`, defaults to 1 - `train_size`. If
    `train_size + validation_size < 1`, the remaining cells belong to a test set.
shuffle_set_split
    Whether to shuffle indices before splitting. If `False`, the val, train,
    and test set are split in the sequential order of the data according to
    `validation_size` and `train_size` percentages.
batch_size
    Minibatch size to use during training.
accelerator
    Supports passing different accelerator types `("cpu", "gpu", "tpu", "ipu", "hpu",
    "mps, "auto")` as well as custom accelerator instances.
devices
    The devices to use. Can be set to a non-negative index (`int` or `str`), a sequence
    of device indices (`list` or comma-separated `str`), the value `-1` to indicate all
    available devices, or `"auto"` for automatic selection based on the chosen
    `accelerator`. If set to `"auto"` and `accelerator` is not determined to be `"cpu"`,
    then `devices` will be set to the first available device.
adversarial_classifier
    Whether to use adversarial classifier in the latent space. This helps mixing when
    there are missing proteins in any of the batches. Defaults to `True` is missing
    proteins are detected.
datasplitter_kwargs
    Additional keyword arguments passed into
    :class:`~scvi.dataloaders.SemiSupervisedDataSplitter`.
plan_kwargs
    Keyword args for :class:`~scvi.train.SemiSupervisedTrainingPlan`. Keyword
    arguments passed to `train()` will overwrite values present in `plan_kwargs`,
    when appropriate.
plan_config
    Configuration object or mapping used to build
    :class:`~scvi.train.SemiSupervisedTrainingPlan`. Values in ``plan_kwargs`` and
    explicit arguments take precedence.
datamodule
    ``EXPERIMENTAL`` A :class:`~lightning.pytorch.core.LightningDataModule` instance to use
    for training in place of the default :class:`~scvi.dataloaders.DataSplitter`. Can only
    be passed in if the model was not initialized with :class:`~anndata.AnnData`.
trainer_config
    Configuration object or mapping used to build :class:`~scvi.train.Trainer`. Values in
    ``trainer_kwargs`` and explicit arguments take precedence.
**trainer_kwargs
    Other keyword args for :class:`~scvi.train.Trainer`.
```

### prepare_query_anndata

```python
METHYLANVI.prepare_query_anndata(adata: 'AnnData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'AnnData | pd.Index | None'
```

```text
Prepare data for query integration.

This function will return a new AnnData object with padded zeros
for missing features, as well as correctly sorted features.

Parameters
----------
adata
    AnnData organized in the same way as data used to train model.
    It is not necessary to run setup_anndata,
    as AnnData is validated against the ``registry``.
reference_model
    Either an already instantiated model of the same class or a path to
    saved outputs for the reference model.
return_reference_var_names
    Only load and return reference var names if True.
inplace
    Whether to subset and rearrange query vars inplace or return new AnnData.

Returns
-------
Query adata ready to use in `load_query_data` unless `return_reference_var_names`
in which case a pd.Index of reference var names is returned.
```

### load_query_data

```python
METHYLANVI.load_query_data(adata: 'AnnOrMuData' = None, reference_model: 'str | BaseModelClass' = None, registry: 'dict' = None, inplace_subset_query_vars: 'bool' = False, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', unfrozen: 'bool' = False, freeze_dropout: 'bool' = False, freeze_expression: 'bool' = True, freeze_decoder_first_layer: 'bool' = True, freeze_batchnorm_encoder: 'bool' = True, freeze_batchnorm_decoder: 'bool' = False, freeze_classifier: 'bool' = True, transfer_batch: 'bool' = True, datamodule: 'LightningDataModule | None' = None)
```

```text
Online update of a reference model with scArches algorithm :cite:p:`Lotfollahi21`.

Parameters
----------
adata
    AnnData organized in the same way as data used to train model.
    It is not necessary to run setup_anndata,
    as AnnData is validated against the ``registry``.
reference_model
    Either an already instantiated model of the same class or a path to
    saved outputs for the reference model.
inplace_subset_query_vars
    Whether to subset and rearrange query vars inplace based on vars used to
    train the reference model.
accelerator
    Supports passing different accelerator types `("cpu", "gpu", "tpu", "ipu", "hpu",
    "mps, "auto")` as well as custom accelerator instances.
device
    The device to use. Can be set to a non-negative index (`int` or `str`) or `"auto"`
    for automatic selection based on the chosen accelerator. If set to `"auto"` and
    `accelerator` is not determined to be `"cpu"`, then `device` will be set to the
    first available device.
unfrozen
    Override all other freeze options for a fully unfrozen model
freeze_dropout
    Whether to freeze dropout during training
freeze_expression
    Freeze neurons corresponding to expression in first layer
freeze_decoder_first_layer
    Freeze neurons corresponding to first layer in decoder
freeze_batchnorm_encoder
    Whether to freeze batchnorm weight and bias during training for encoder
freeze_batchnorm_decoder
    Whether to freeze batchnorm weight and bias during training for decoder
freeze_classifier
    Whether to freeze classifier completely. Only applies to `SCANVI`.
transfer_batch
    Allow for surgery on the batch covariate. Only applies to `SYSVI`.
datamodule
    ``EXPERIMENTAL`` A :class:`~lightning.pytorch.core.LightningDataModule` instance to use
    for training in place of the default :class:`~scvi.dataloaders.DataSplitter`. Can only
    be passed in if the model was not initialized with :class:`~anndata.AnnData`.
```

### get_latent_representation

```python
METHYLANVI.get_latent_representation(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, give_mean: 'bool' = True, mc_samples: 'int' = 5000, batch_size: 'int | None' = None, return_dist: 'bool' = False, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, **data_loader_kwargs) -> 'npt.NDArray | tuple[npt.NDArray, npt.NDArray]'
```

```text
Compute the latent representation of the data.

This is typically denoted as :math:`z_n`.

Parameters
----------
adata
    :class:`~anndata.AnnData` object with :attr:`~anndata.AnnData.var_names` in the same
    order as the ones used to train the model. If ``None`` and ``dataloader`` is also
    ``None``, it defaults to the object used to initialize the model.
indices
    Indices of observations in ``adata`` to use. If ``None``, defaults to all observations.
    Ignored if ``dataloader`` is not ``None``
give_mean
    If ``True``, returns the mean of the latent distribution. If ``False``, returns an
    estimate of the mean using ``mc_samples`` Monte Carlo samples.
mc_samples
    Number of Monte Carlo samples to use for the estimator for distributions with no
    closed-form mean (e.g., the logistic normal distribution). Not used if ``give_mean`` is
    ``True`` or if ``return_dist`` is ``True``.
batch_size
    Minibatch size for the forward pass. If ``None``, defaults to
    ``scvi.settings.batch_size``. Ignored if ``dataloader`` is not ``None``
return_dist
    If ``True``, returns the mean and variance of the latent distribution. Otherwise,
    returns the mean of the latent distribution.
dataloader
    An iterator over minibatches of data on which to compute the metric. The minibatches
    should be formatted as a dictionary of :class:`~torch.Tensor` with keys as expected by
    the model. If ``None``, a dataloader is created from ``adata``.
**data_loader_kwargs
    Keyword args for data loader.

Returns
-------
An array of shape ``(n_obs, n_latent)`` if ``return_dist`` is ``False``. Otherwise, returns
a tuple of arrays ``(n_obs, n_latent)`` with the mean and variance of the latent
distribution.
```

### get_normalized_expression

```python
METHYLANVI.get_normalized_expression(self, *args, **kwargs)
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
METHYLANVI.differential_abundance(self, adata: 'AnnOrMuData | None' = None, adata_sub: 'AnnOrMuData | None' = None, sample_key: 'str | None' = None, batch_size: 'int' = 128, num_cells_posterior: 'int | None' = None, dof: 'float | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None)
```

```text
Compute the differential abundance between samples.

Computes the log probabilities of each sample conditioned on the estimated
aggregate posterior distribution of each cell.

Parameters
----------
adata
    The full data object used to compute each aggregated posterior.
    Defaults to the AnnData object used to initialize the model.
adata_sub
    The data object to compute the differential abundance for.
    For very large datasets, this should be used to pass in a subset of the full data
    object. The aggregated posteriors are still computed from the full data object.
    The resulting log_probs matrix is stored in adata_sub.obsm
sample_key
    Key for the sample covariate.
batch_size
    Minibatch size for computing the differential abundance.
num_cells_posterior
    Maximum number of cells used to compute aggregated posterior for each sample.
dof
    Degrees of freedom for the Student's t-distribution components for aggregated
    posterior. If ``None``, components are Normal.
dataloader
    Inference dataloader to materialize when the model was initialized without AnnData.
```

### predict

```python
METHYLANVI.predict(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, soft: 'bool' = False, batch_size: 'int | None' = None, use_posterior_mean: 'bool' = True, ig_interpretability: 'bool' = False, ig_args: 'dict | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None) -> '(np.ndarray | pd.DataFrame, None | np.ndarray)'
```

```text
Return cell label predictions.

Parameters
----------
adata
    AnnData or MuData object that has been registered via the corresponding setup
    method in the model class.
indices
    Return probabilities for each class label.
soft
    If True, returns per-class probabilities
batch_size
    Minibatch size for data loading into a model. Defaults to `scvi.settings.batch_size`.
use_posterior_mean
    If ``True``, uses the mean of the posterior distribution to predict celltype
    labels. Otherwise, uses a sample from the posterior distribution - this
    means that the predictions will be stochastic.
ig_interpretability
    If True, run the integrated circuits interpretability per sample and returns a score
    matrix, in which for each sample we score each gene for its contribution to the
    sample prediction
ig_args
    Keyword args for IntegratedGradients
dataloader
    An iterator over minibatches of data on which to compute the metric. The minibatches
    should be formatted as a dictionary of :class:`~torch.Tensor` with keys as expected by
    the model. If ``None``, a dataloader is created from ``adata``.
```

### save

```python
METHYLANVI.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
METHYLANVI.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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
- `differential_methylation(self, mdata: 'MuData | None' = None, groupby: 'str | None' = None, group1: 'Iterable[str] | None' = None, group2: 'str | None' = None, idx1: 'Sequence[int] | Sequence[bool] | str | None' = None, idx2: 'Sequence[int] | Sequence[bool] | str | None' = None, mode: "Literal['vanilla', 'change']" = 'vanilla', delta: 'float' = 0.05, batch_size: 'int | None' = None, all_stats: 'bool' = True, batch_correction: 'bool' = False, batchid1: 'Iterable[str] | None' = None, batchid2: 'Iterable[str] | None' = None, fdr_target: 'float' = 0.05, silent: 'bool' = False, two_sided: 'bool' = True, **kwargs) -> 'dict[str, pd.DataFrame] | pd.DataFrame'`: \.
- `get_aggregated_posterior(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dof: 'float | None' = 3.0) -> 'torch.distributions.Distribution'`: Compute the aggregated posterior over the ``u`` latent representations.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float'`: Compute the evidence lower bound (ELBO) on the data.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_marginal_ll(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_mc_samples: 'int' = 1000, batch_size: 'int | None' = None, return_mean: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float | Tensor'`: Compute the marginal log-likehood of the data.
- `get_normalized_methylation(self, mdata: 'MuData | None' = None, indices: 'Sequence[int] | None' = None, region_list: 'Sequence[str] | None' = None, n_samples: 'int' = 1, n_samples_overall: 'int' = None, batch_size: 'int | None' = None, return_mean: 'bool' = True, return_numpy: 'bool | None' = None, context: 'str | None' = None, transform_batch: 'Sequence[Number | str] | Number | str | None' = None, **importance_weighting_kwargs) -> 'np.ndarray | pd.DataFrame | dict[str, np.ndarray | pd.DataFrame]'`: Returns the normalized (decoded) methylation.
- `get_ranked_features(self, adata: 'AnnOrMuData | None' = None, attrs: 'np.ndarray | None' = None) -> 'pd.DataFrame'`: Get the ranked gene list based on highest attributions.
- `get_reconstruction_error(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'dict[str, float]'`: Compute the reconstruction error on the data.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_specific_normalized_methylation(self, mdata: 'MuData | None' = None, context: 'str' = None, indices: 'Sequence[int] | None' = None, transform_batch: 'Sequence[Number | str] | None' = None, region_list: 'Sequence[str] | None' = None, n_samples: 'int' = 1, n_samples_overall: 'int' = None, weights: "Literal['uniform', 'importance'] | None" = None, batch_size: 'int | None' = None, return_mean: 'bool' = True, return_numpy: 'bool | None' = None, **importance_weighting_kwargs) -> 'np.ndarray | pd.DataFrame | dict[str, np.ndarray | pd.DataFrame]'`: Convenience function to obtain normalized methylation values for a single context.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
- `get_var_names(self, legacy_mudata_format=False) -> 'dict'`: Variable names of input data.
- `load_registry(dir_path: 'str', prefix: 'str | None' = None) -> 'dict'`: Return the full registry saved with the model.
- `prepare_query_mudata(mdata: 'MuData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'MuData | dict[str, pd.Index] | None'`: Prepare multimodal dataset for query integration.
- `register_manager(adata_manager: 'AnnDataManager')`: Registers an :class:`~scvi.data.AnnDataManager` instance with this model class.
- `setup_annbatch(collection_path: 'str | None' = None, paths: 'list[str] | None' = None, batch_key: 'str | None' = None, labels_key: 'str | None' = None, sample_key: 'str | None' = None, unlabeled_category: 'str' = 'Unknown', layer: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, rebuild: 'bool' = True, batch_size: 'int' = 4096, chunk_size: 'int' = 256, preload_nchunks: 'int' = 32, preload_to_gpu: 'bool' = True, dataset_size: 'int | str' = '20GB', shuffle: 'bool' = False, var_subset: 'list[str] | None' = None, merge: "Literal['same', 'unique', 'first', 'only'] | None" = None, adatas: 'list[AnnData] | None' = None, use_class_sampler: 'bool' = False, class_sampler_key: 'str | None' = None, class_weights=None)`: Set up a model from on-disk AnnData files via the annbatch streaming loader.
- `shap_adata_predict(self, X) -> '(np.ndarray | pd.DataFrame, None | np.ndarray)'`: SHAP Operator (gives soft predictions gives data X)
- `shap_predict(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, shap_args: 'dict | None' = None) -> '(np.ndarray | pd.DataFrame, None | np.ndarray)'`: Run SHAP interpreter for a trained model and gives back shap values
- `to_device(self, device: 'str | int | torch.device')`: Move the model to the device.
- `transfer_fields(self, adata: 'AnnOrMuData', **kwargs) -> 'AnnData'`: Transfer fields from a model to an AnnData object.
- `update_setup_method_args(self, setup_method_args: 'dict')`: Update setup method args.
- `view_anndata_setup(self, adata: 'AnnOrMuData | None' = None, hide_state_registries: 'bool' = False) -> 'None'`: Print summary of the setup for the initial AnnData or a given AnnData object.
- `view_registry(self, hide_state_registries: 'bool' = False) -> 'None'`: Prints summary of the registry.
- `view_setup_args(dir_path: 'str', prefix: 'str | None' = None) -> 'None'`: Print args used to setup a saved model.
- `view_setup_method_args(self) -> 'None'`: Prints setup kwargs used to produce a given registry.
