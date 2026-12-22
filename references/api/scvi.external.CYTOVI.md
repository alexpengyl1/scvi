# scvi.external.CYTOVI

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.CYTOVI(adata: 'AnnData', n_hidden: 'int' = 128, n_latent: 'int | None' = None, n_layers: 'int' = 1, dropout_rate: 'float' = 0.1, protein_likelihood: "Literal['normal', 'beta']" = 'normal', latent_distribution: "Literal['normal', 'ln']" = 'normal', encode_backbone_only: 'bool | None' = None, encoder_marker_list: 'list | None' = None, prior_mixture: 'bool | None' = True, prior_mixture_k: 'int | None' = None, **model_kwargs)
```

```text
Variational inference for cytometry (CytoVI).

Parameters
----------
adata
    AnnData object that has been registered via :meth:`~scvi.external.CYTOVI.setup_anndata`.
n_hidden
    Number of nodes per hidden layer.
n_latent
    Dimensionality of the latent space. If None, will be set using a heuristic based on
    number of input features.
n_layers
    Number of hidden layers used for encoder and decoder NNs.
dropout_rate
    Dropout rate for neural networks.
protein_likelihood
    Likelihood function used for modeling protein expression. One of:

    * ``'normal'`` - Normal distribution
    * ``'beta'`` - Beta distribution (requires expression in (0, 1))

latent_distribution
    Distribution of the latent space. One of:

    * ``'normal'`` - Normal distribution
    * ``'ln'`` - Logistic normal distribution (Normal(0, I) transformed by softmax)

encode_backbone_only
    If True, only encode backbone markers (i.e., those present in all samples). This is
    required when analyzing overlapping panels with missing values.
encoder_marker_list
    Optional list of markers to use for encoding. Must be a subset of backbone markers
    if `encode_backbone_only` is True.
prior_mixture
    If True, uses a mixture of Gaussians as a prior in the latent space (MoG prior).
prior_mixture_k
    Number of mixture components in the MoG prior. Defaults to `n_latent` if None.
**model_kwargs
    Keyword arguments passed to :class:`~scvi.external.cytovi.CytoVAE`.

Examples
--------
>>> adata = anndata.read_h5ad(path_to_anndata)
>>> scvi.external.CYTOVI.setup_anndata(adata, batch_key="batch")
>>> model = scvi.external.CYTOVI(adata)
>>> model.train()
>>> adata.obsm["X_CytoVI"] = model.get_latent_representation()
>>> adata.layers["imputed"] = model.get_normalized_expression()

Notes
-----
When analyzing overlapping cytometry panels (i.e., samples with partially shared markers),
CytoVI uses the shared "backbone" markers for encoding and reconstructs the full set.
An adversarial classifier loss can be used to encourage batch-invariance in the latent space.
If the data includes missing values, ensure that `nan_layer` is correctly registered using
:meth:`~scvi.external.CYTOVI.setup_anndata`. This is handled automatically when using
scvi.external.cytovi.merge_batches().

See further usage examples in the following tutorials:

1. :doc:`/tutorials/notebooks/cytometry/CytoVI_batch_correction_tutorial`
2. :doc:`/tutorials/notebooks/cytometry/CytoVI_advanced_tutorial`
```

## Main methods

### setup_anndata

```python
CYTOVI.setup_anndata(adata: 'AnnData', layer: 'str | None' = None, batch_key: 'str | None' = None, labels_key: 'str | None' = None, sample_key: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, nan_layer: 'str | None' = None, **kwargs)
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
    if not `None`, uses this as the key in `adata.layers` for the transformed
    protein expression data.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
labels_key
    key in `adata.obs` for label information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_labels']`. If `None`, assigns the same label
    to all the data.
sample_key
    key in `adata.obs` for sample information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_sample']`. If `None`, assigns the same sample
    to all the data.
categorical_covariate_keys
    keys in `adata.obs` that correspond to categorical data.
    These covariates can be added in addition to the batch covariate and are also treated as
    nuisance factors (i.e., the model tries to minimize their effects on the latent space). Thus,
    these should not be used for biologically-relevant factors that you do _not_ want to correct
    for.
continuous_covariate_keys
    keys in `adata.obs` that correspond to continuous data.
    These covariates can be added in addition to the batch covariate and are also treated as
    nuisance factors (i.e., the model tries to minimize their effects on the latent space). Thus,
    these should not be used for biologically-relevant factors that you do _not_ want to correct
    for.
nan_layer
    Optional layer key containing binary NaN feature mask to handle overlapping
    antibody panels.
```

### train

```python
CYTOVI.train(self, max_epochs: 'int | None' = 1000, lr: 'float' = 0.001, accelerator: 'str' = 'auto', devices: 'int | list[int] | str' = 'auto', train_size: 'float' = 0.9, validation_size: 'float | None' = None, batch_size: 'int' = 128, early_stopping: 'bool' = True, check_val_every_n_epoch: 'int | None' = None, n_steps_kl_warmup: 'int | None' = None, n_epochs_kl_warmup: 'int | None' = 400, adversarial_classifier: 'bool | None' = None, plan_kwargs: 'dict | None' = None, early_stopping_patience: 'int | None' = 30, **kwargs)
```

```text
Trains the model using amortized variational inference.

Parameters
----------
max_epochs
    Number of passes through the dataset, by default 1000.
lr
    Learning rate for optimization, by default 1e-3.
accelerator
    Accelerator to use for training, by default "auto".
devices
    Devices to use for training, by default "auto".
train_size
    Size of the training set in the range [0.0, 1.0], by default 0.9.
validation_size
    Size of the test set. If `None`, defaults to 1 - `train_size`. If
    `train_size + validation_size < 1`, the remaining cells belong to a test set.
batch_size
    Minibatch size to use during training, by default 128.
early_stopping
    Whether to perform early stopping with respect to the validation set, by default True.
check_val_every_n_epoch
    Check validation set every n train epochs. By default, the validation set is not
    checked, unless `early_stopping` is `True` or `reduce_lr_on_plateau` is `True`.
    If either of the latter conditions are met, the validation set is checked
    every epoch.
n_steps_kl_warmup
    Number of training steps (minibatches) to scale weight on KL divergences from 0 to 1.
    Only activated when `n_epochs_kl_warmup` is set to None. If `None`, defaults
    to `floor(0.75 * adata.n_obs)`.
n_epochs_kl_warmup
    Number of epochs to scale weight on KL divergences from 0 to 1.
    Overrides `n_steps_kl_warmup` when both are not `None`, by default 400.
adversarial_classifier
    Whether to use an adversarial classifier in the latent space. This helps mixing when
    there are missing proteins in any of the batches. Defaults to `True` if missing
    proteins are detected.
plan_kwargs
    Keyword arguments for the `AdversarialTrainingPlan` class. Keyword arguments passed to
    `train()` will overwrite values present in `plan_kwargs`, when appropriate.
early_stopping_patience
    Number of epochs to wait before early stopping, by default 30.
**kwargs
    Other keyword arguments for the `Trainer` class.

Returns
-------
runner : object
    The runner object used for training.
```

### prepare_query_anndata

```python
CYTOVI.prepare_query_anndata(adata: 'AnnData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'AnnData | pd.Index | None'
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
CYTOVI.load_query_data(adata: 'AnnOrMuData' = None, reference_model: 'str | BaseModelClass' = None, registry: 'dict' = None, inplace_subset_query_vars: 'bool' = False, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', unfrozen: 'bool' = False, freeze_dropout: 'bool' = False, freeze_expression: 'bool' = True, freeze_decoder_first_layer: 'bool' = True, freeze_batchnorm_encoder: 'bool' = True, freeze_batchnorm_decoder: 'bool' = False, freeze_classifier: 'bool' = True, transfer_batch: 'bool' = True, datamodule: 'LightningDataModule | None' = None)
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
CYTOVI.get_latent_representation(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, give_mean: 'bool' = True, mc_samples: 'int' = 5000, batch_size: 'int | None' = None, return_dist: 'bool' = False, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, **data_loader_kwargs) -> 'npt.NDArray | tuple[npt.NDArray, npt.NDArray]'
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
CYTOVI.get_normalized_expression(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, transform_batch: 'Sequence[Number | str] | None' = 'all', protein_list: 'Sequence[str] | None' = None, n_samples: 'int' = 1, n_samples_overall: 'int' = None, weights: "Literal['uniform', 'importance'] | None" = None, batch_size: 'int | None' = None, return_mean: 'bool' = True, return_numpy: 'bool | None' = None, nan_warning: 'bool | None' = True, **importance_weighting_kwargs) -> 'np.ndarray | pd.DataFrame'
```

```text
Returns the normalized (decoded) protein expression.

The model's reconstructed (normalized) expression is written as
:math:\hat{x} = p(x \mid z).

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData. If `None`, defaults to the
    AnnData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
transform_batch
    Batch to condition on.
    If transform_batch is:
    - 'all', then the mean across batches is used
    - None, then real observed batch is used.
    - int, then batch transform_batch is used.
    This behaviour affects only proteins that are detected across multiple batches.
    Unobserved proteins are decoded in the batch(es), in which they were measured.
protein_list
    Return frequencies of expression for a subset of protein.
    This can save memory when working with large datasets and few proteins are
    of interest.
n_samples
    Number of posterior samples to use for estimation.
n_samples_overall
    Number of posterior samples to use for estimation. Overrides `n_samples`.
weights
    Weights to use for sampling. If `None`, defaults to `"uniform"`.
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
return_mean
    Whether to return the mean of the samples.
return_numpy
    Return a :class:`~numpy.ndarray` instead of a :class:`~pandas.DataFrame`. DataFrame
    includes gene names as columns. If either `n_samples=1` or `return_mean=True`,
    defaults to `False`. Otherwise, it defaults to `True`.
nan_warning
    Whether to show a warning if missing proteins are detected between batches.
**importance_weighting_kwargs
    Additional keyword arguments for importance weighting.

Returns
-------
If `n_samples` > 1 and `return_mean` is False, then the shape is
`(samples, cells, genes)`. Otherwise, shape is `(cells, genes)`. In this case,
return type is :class:`~pandas.DataFrame` unless `return_numpy` is True.
```

### differential_expression

```python
CYTOVI.differential_expression(self, adata: 'AnnData | None' = None, groupby: 'str | None' = None, group1: 'list[str] | None' = None, group2: 'list[str] | None' = None, idx1: 'list[int] | list[bool] | str | None' = None, idx2: 'list[int] | list[bool] | str | None' = None, mode: "Literal['vanilla', 'change']" = 'change', test_mode: "Literal['two', 'three']" = 'two', delta: 'float' = 0.25, batch_size: 'int | None' = None, all_stats: 'bool' = False, batch_correction: 'bool' = False, batchid1: 'list[str] | None' = None, batchid2: 'list[str] | None' = None, fdr_target: 'float' = 0.05, silent: 'bool' = False, weights: "Literal['uniform', 'importance'] | None" = 'uniform', filter_outlier_cells: 'bool' = False, lfc_clipping: 'bool' = True, clipping_range: 'tuple' = (0, 1), balance_samples: 'bool | None' = None, importance_weighting_kwargs: 'dict | None' = None, **kwargs) -> 'pd.DataFrame'
```

```text
A unified method for differential expression analysis.

Implements ``'vanilla'`` DE :cite:p:`Lopez18` and ``'change'`` mode DE :cite:p:`Boyeau19`.

Parameters
----------
adata
    Annotated data matrix, by default None
groupby
    Key in `adata.obs` containing the groups, by default None
group1
    List of group names for group 1, by default None
group2
    List of group names for group 2, by default None
idx1
    Indices or boolean mask for group 1, by default None
idx2
    Indices or boolean mask for group 2, by default None
mode
    Differential expression mode, by default "change"
test_mode
    Test mode for differential expression, by default "two"
delta
    Minimum fold change for differential expression, by default 0.25
batch_size
    Batch size for computation, by default None
all_stats
    Whether to compute all statistics, by default False
batch_correction
    Whether to perform batch correction, by default False
batchid1
    List of batch IDs for group 1, by default None
batchid2
    List of batch IDs for group 2, by default None
fdr_target
    Target false discovery rate, by default 0.05
silent
    Whether to suppress progress bar and messages, by default False
weights
    Weights to use for sampling, by default "uniform"
filter_outlier_cells
    Whether to filter outlier cells, by default False
lfc_clipping
    Whether to clip log fold change values, by default True
clipping_range
    Range for clipping log fold change values, by default (0, 1)
balance_samples
    Whether to subsample equal amount of cells per sample based on `sample_key`.
    If `None`, defaults to `True` if more than one sample is present in the data.
importance_weighting_kwargs
    Keyword arguments for importance weighting, by default None
**kwargs
    Additional keyword arguments for differential expression computation

Returns
-------
Differential expression DataFrame.
```

### differential_abundance

```python
CYTOVI.differential_abundance(self, adata: 'AnnData | None' = None, groupby: 'str | None' = None, batch_size: 'int' = 128, downsample_cells: 'int | None' = None, dof: 'float | None' = None, aggregation_fn: 'Callable[[np.ndarray], float]' = <function log_median at 0x17b71f920>, return_log_probs: 'bool' = False) -> 'pd.DataFrame'
```

```text
Compute differential abundance (DA) scores across experimental conditions.

This function estimates differential abundance by comparing aggregated
log-sample-probabilities between groups defined by `groupby`. The aggregation
is performed using the specified `aggregation_fn`, typically `log_median` or
`logsumexp`, across posterior sample log-probabilities.

Parameters
----------
adata
    AnnData object to use. If `None`, defaults to the model's internal AnnData.
groupby
    Key in `adata.obs` that contains condition or group labels. Each sample
    must have exactly one non-missing condition, and at least two conditions
    must be present.
    If not provided, returns log-probabilities per sample without aggregation.
batch_size
    Mini-batch size for computing log-probabilities. Default: 128.
downsample_cells
    If provided, randomly subsample this many cells before computing
    log-probabilities.
dof
    Degrees of freedom to use in the sampling distribution, if applicable.
aggregation_fn
    Function used to aggregate log-probabilities across samples.
    Common choices include `log_median` or `logsumexp`. Default: `log_median`.
return_log_probs
    If `True`, skip aggregation and return per-sample log-probabilities directly.
    Default: False.

Returns
-------
If `return_log_probs=True` or `groupby=None`, returns a DataFrame of
shape `(n_cells, n_samples)` containing log-sample-probabilities.

Otherwise, returns a DataFrame of shape `(n_cells, n_conditions)` where
each column corresponds to the differential abundance log-ratio for one
condition compared to all others.

Examples
--------
>>> da_scores = model.differential_abundance(adata, groupby="condition")
>>> da_scores.head()

>>> log_probs = model.differential_abundance(adata, return_log_probs=True)
```

### save

```python
CYTOVI.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
CYTOVI.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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

### posterior_predictive_sample

```python
CYTOVI.posterior_predictive_sample(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_samples: 'int' = 1, protein_list: 'Sequence[str] | None' = None, batch_size: 'int | None' = None)
```

```text
Generate observation samples from the posterior predictive distribution.

The posterior predictive distribution is written as :math:`p(\hat{x} \mid x)`.

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData. If `None`, defaults to the
    AnnData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
n_samples
    Number of samples for each cell.
protein_list
    Names of proteins of interest.
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.

Returns
-------
x_new : :py:class:`torch.Tensor`
    Tensor with shape (n_cells, n_proteins, n_samples)
```

### get_likelihood_parameters

```python
CYTOVI.get_likelihood_parameters(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, n_samples: 'int | None' = 1, give_mean: 'bool | None' = False, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, **data_loader_kwargs) -> 'dict[str, np.ndarray]'
```

```text
Estimates for the parameters of the likelihood :math:`p(x \mid z)`.

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData. If `None`, defaults to the
    AnnData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
n_samples
    Number of posterior samples to use for estimation.
give_mean
    Return expected value of parameters or a samples
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
dataloader
    An iterator over minibatches of data on which to compute the metric. The minibatches
    should be formatted as a dictionary of :class:`~torch.Tensor` with keys as expected by
    the model. If ``None``, a dataloader is created from ``adata``.
**data_loader_kwargs
    Keyword args for data loader.
```

## Other methods

- `convert_legacy_save(dir_path: 'str', output_dir_path: 'str', overwrite: 'bool' = False, prefix: 'str | None' = None, **save_kwargs) -> 'None'`: Converts a legacy saved model (<v0.15.0) to the updated save format.
- `data_registry(self, registry_key: 'str') -> 'np.ndarray | pd.DataFrame'`: Returns the object in AnnData associated with the key in the data registry.
- `deregister_manager(self, adata: 'AnnData | None' = None)`: Deregisters the :class:`~scvi.data.AnnDataManager` instance associated with `adata`.
- `get_aggregated_posterior(self, adata: 'AnnData' = None, sample: 'int | str' = None, indices: 'Sequence[int]' = None, batch_size: 'int' = None, dof: 'float | None' = 3.0) -> 'dist.Distribution'`: Compute the aggregated posterior over the ``z`` latent representations.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float'`: Compute the evidence lower bound (ELBO) on the data.
- `get_feature_correlation_matrix(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, n_samples: 'int' = 10, batch_size: 'int' = 64, rna_size_factor: 'int' = 1000, transform_batch: 'list[Number | str] | None' = None, correlation_type: "Literal['spearman', 'pearson']" = 'spearman', silent: 'bool' = True) -> 'pd.DataFrame'`: Generate gene-gene correlation matrix using scvi uncertainty and expression.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_importance_weights(self, adata: 'AnnData | None', indices: 'list[int] | None', qz: 'db.Distribution', px: 'db.Distribution', zs: 'torch.Tensor', max_cells: 'int' = 1024, truncation: 'bool' = False, n_mc_samples: 'int' = 500, n_mc_samples_per_pass: 'int' = 250, **data_loader_kwargs) -> 'np.ndarray'`: Computes importance weights for the given samples.
- `get_latent_library_size(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, give_mean: 'bool' = True, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, **data_loader_kwargs) -> 'np.ndarray'`: Returns the latent library size for each cell.
- `get_marginal_ll(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_mc_samples: 'int' = 1000, batch_size: 'int | None' = None, return_mean: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float | Tensor'`: Compute the marginal log-likehood of the data.
- `get_reconstruction_error(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'dict[str, float]'`: Compute the reconstruction error on the data.
- `get_sample_logprobs(self, adata: 'AnnData | None' = None, batch_size: 'int' = 128, downsample_cells: 'int | None' = None, dof: 'float | None' = None) -> 'pd.DataFrame'`: Compute the differential abundance log probabilities for each sample.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
- `get_var_names(self, legacy_mudata_format=False) -> 'dict'`: Variable names of input data.
- `impute_categories_from_reference(self, adata_reference: 'AnnData', cat_key: 'str', use_rep: 'str | None' = None, n_neighbors: 'int' = 20, return_uncertainty: 'bool' = False)`: Impute missing categories from a reference dataset using a shared representation.
- `impute_rna_from_reference(self: 'AnnData', reference_batch: 'str', adata_rna: 'AnnData', layer_key: 'str', use_rep: 'str | None' = None, n_neighbors: 'int' = 20, compute_uncertainty: 'bool' = False, return_query_only: 'bool' = False)`: Impute RNA expression in a query dataset using a reference and a shared representation.
- `load_registry(dir_path: 'str', prefix: 'str | None' = None) -> 'dict'`: Return the full registry saved with the model.
- `prepare_query_mudata(mdata: 'MuData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'MuData | dict[str, pd.Index] | None'`: Prepare multimodal dataset for query integration.
- `register_manager(adata_manager: 'AnnDataManager')`: Registers an :class:`~scvi.data.AnnDataManager` instance with this model class.
- `setup_annbatch(collection_path: 'str | None' = None, paths: 'list[str] | None' = None, batch_key: 'str | None' = None, labels_key: 'str | None' = None, sample_key: 'str | None' = None, unlabeled_category: 'str' = 'Unknown', layer: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, rebuild: 'bool' = True, batch_size: 'int' = 4096, chunk_size: 'int' = 256, preload_nchunks: 'int' = 32, preload_to_gpu: 'bool' = True, dataset_size: 'int | str' = '20GB', shuffle: 'bool' = False, var_subset: 'list[str] | None' = None, merge: "Literal['same', 'unique', 'first', 'only'] | None" = None, adatas: 'list[AnnData] | None' = None, use_class_sampler: 'bool' = False, class_sampler_key: 'str | None' = None, class_weights=None)`: Set up a model from on-disk AnnData files via the annbatch streaming loader.
- `to_device(self, device: 'str | int | torch.device')`: Move the model to the device.
- `transfer_fields(self, adata: 'AnnOrMuData', **kwargs) -> 'AnnData'`: Transfer fields from a model to an AnnData object.
- `update_setup_method_args(self, setup_method_args: 'dict')`: Update setup method args.
- `view_anndata_setup(self, adata: 'AnnOrMuData | None' = None, hide_state_registries: 'bool' = False) -> 'None'`: Print summary of the setup for the initial AnnData or a given AnnData object.
- `view_registry(self, hide_state_registries: 'bool' = False) -> 'None'`: Prints summary of the registry.
- `view_setup_args(dir_path: 'str', prefix: 'str | None' = None) -> 'None'`: Print args used to setup a saved model.
- `view_setup_method_args(self) -> 'None'`: Prints setup kwargs used to produce a given registry.
