# scvi.external.MRVI

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.MRVI(adata: 'AnnData | None' = None, registry: 'dict | None' = None, **model_kwargs)
```

```text
Multi-resolution Variational Inference (MrVI) :cite:p:`Boyeau24`.

Parameters
----------
adata
    AnnData object that has been registered via :meth:`~scvi.external.MRVI.setup_anndata`.
n_latent
    Dimensionality of the latent space for ``z``.
n_latent_u
    Dimensionality of the latent space for ``u``.
encoder_n_hidden
    Number of nodes per hidden layer in the encoder.
encoder_n_layers
    Number of hidden layers in the encoder.
z_u_prior
    Whether to use a prior for ``z_u``.
z_u_prior_scale
    Scale of the prior for the difference between ``z`` and ``u``.
u_prior_scale
    Scale of the prior for ``u``.
u_prior_mixture
    Whether to use a mixture model for the ``u`` prior.
u_prior_mixture_k
    Number of components in the mixture model for the ``u`` prior.
learn_z_u_prior_scale
    Whether to learn the scale of the ``z`` and ``u`` difference prior during training.
laplace_scale
    Scale parameter for the Laplace distribution in the decoder.
scale_observations
    Whether to scale loss by the number of observations per sample.
px_kwargs
    Keyword args for ``DecoderZXAttention``.
qz_kwargs
    Keyword args for ``EncoderUZ``.
qu_kwargs
    Keyword args for ``EncoderXU``.

Notes
-----
This implementation of MRVI is in PyTorch.
This will become the default version in v1.4.3 for MRVI.
The JAX version is deprecated starting v1.5.

See further usage examples in the following tutorial:

1. :doc:`/tutorials/notebooks/scrna/MrVI_tutorial`

See the user guide for this model:

1. :doc:`/user_guide/models/mrvi`

See Also
--------
:class:`~scvi.external.mrvi.MRVAE`
```

## Main methods

### setup_anndata

```python
MRVI.setup_anndata(adata: 'AnnData', layer: 'str | None' = None, sample_key: 'str | None' = None, batch_key: 'str | None' = None, labels_key: 'str | None' = None, **kwargs)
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
sample_key
    key in `adata.obs` for sample information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_sample']`. If `None`, assigns the same sample
    to all the data.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
labels_key
    key in `adata.obs` for label information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_labels']`. If `None`, assigns the same label
    to all the data.
**kwargs
    Additional keyword arguments passed into
    :meth:`~scvi.data.AnnDataManager.register_fields`.
```

### train

```python
MRVI.train(self, max_epochs: 'int | None' = None, accelerator: 'str | None' = 'auto', devices: 'int | list[int] | str' = 'auto', train_size: 'float | None' = None, validation_size: 'float | None' = None, batch_size: 'int' = 128, early_stopping: 'bool' = False, plan_kwargs: 'dict | None' = None, datamodule=None, **trainer_kwargs)
```

```text
Train the model.

Parameters
----------
max_epochs
    Maximum number of epochs to train the model. The actual number of epochs may be less if
    early stopping is enabled. If ``None``, defaults to a heuristic based on
    :func:`~scvi.model.get_max_epochs_heuristic`.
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
    Size of the training set in the range ``[0.0, 1.0]``.
validation_size
    Size of the validation set. If ``None``, defaults to ``1 - train_size``. If
    ``train_size + validation_size < 1``, the remaining cells belong to a test set.
batch_size
    Minibatch size to use during training.
early_stopping
    Perform early stopping. Additional arguments can be passed in through ``**kwargs``.
    See :class:`~scvi.train.Trainer` for further options.
plan_kwargs
    Additional keyword arguments passed into :class:`~scvi.train.TrainingPlan`.
datamodule
    ``EXPERIMENTAL`` A :class:`~lightning.pytorch.core.LightningDataModule` instance to use
    for training in place of the default :class:`~scvi.dataloaders.DataSplitter`.
**trainer_kwargs
    Additional keyword arguments passed into :class:`~scvi.train.Trainer`.
```

### prepare_query_anndata

```python
MRVI.prepare_query_anndata(adata: 'AnnData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'AnnData | pd.Index | None'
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
MRVI.load_query_data(adata: 'AnnOrMuData' = None, reference_model: 'str | BaseModelClass' = None, registry: 'dict' = None, inplace_subset_query_vars: 'bool' = False, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', unfrozen: 'bool' = False, freeze_dropout: 'bool' = False, freeze_expression: 'bool' = True, freeze_decoder_first_layer: 'bool' = True, freeze_batchnorm_encoder: 'bool' = True, freeze_batchnorm_decoder: 'bool' = False, freeze_classifier: 'bool' = True, transfer_batch: 'bool' = True, datamodule: 'LightningDataModule | None' = None)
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
MRVI.get_latent_representation(self, adata: 'AnnData | None' = None, indices: 'npt.ArrayLike | None' = None, batch_size: 'int | None' = None, use_mean: 'bool' = True, give_z: 'bool' = False, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None) -> 'npt.NDArray'
```

```text
Compute the latent representation of the data.

Parameters
----------
adata
    AnnData object to use. Defaults to the AnnData object used to initialize the model.
indices
    Indices of cells to use.
batch_size
    Batch size to use for computing the latent representation.
use_mean
    Whether to use the mean of the distribution as the latent representation.
give_z
    Whether to return the z latent representation or the u latent representation.
dataloader
    An iterator over minibatches of data on which to compute the metric. The minibatches
    should be formatted as a dictionary of :class:`~torch.Tensor` with keys as expected by
    the model. If ``None``, a dataloader is created from ``adata``.

Returns
-------
The latent representation of the data.
```

### get_normalized_expression

```python
MRVI.get_normalized_expression(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, transform_batch: 'list[Number | str] | None' = None, gene_list: 'list[str] | None' = None, library_size: "float | Literal['latent']" = 'latent', n_samples: 'int' = 1, n_samples_overall: 'int' = None, weights: "Literal['uniform', 'importance'] | None" = None, batch_size: 'int | None' = None, return_mean: 'bool' = False, return_numpy: 'bool | None' = None, silent: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, data_loader_kwargs: 'dict | None' = None, **importance_weighting_kwargs) -> 'np.ndarray | pd.DataFrame'
```

```text
Returns the normalized (decoded) gene expression.

This is denoted as :math:`\rho_n` in the scVI paper.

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
    - None, then the real observed batch is used.
    - int, then batch transform_batch is used.
    - Otherwise based on string
gene_list
    Return frequencies of expression for a subset of genes.
    This can save memory when working with large datasets, and few genes are
    of interest.
library_size
    Scale the expression frequencies to a common library size.
    This allows gene expression levels to be interpreted on a common scale of relevant
    magnitude. If set to `"latent"`, use the latent library size.
n_samples
    Number of posterior samples to use for estimation.
n_samples_overall
    Number of posterior samples to use for estimation. Overrides `n_samples`.
weights
    Weights to use for sampling. If `None`, defaults to `"uniform"`.
batch_size
    Minibatch size for data loading into the model. Defaults to `scvi.settings.batch_size`.
return_mean
    Whether to return the mean of the samples.
return_numpy
    Return a :class:`~numpy.ndarray` instead of a :class:`~pandas.DataFrame`. DataFrame
    includes gene names as columns. If either `n_samples=1` or `return_mean=True`, defaults
    to `False`. Otherwise, it defaults to `True`.
silent
    If True, disables the progress bar. Default: False.
dataloader
    An iterator over minibatches of data on which to compute the metric. The minibatches
    should be formatted as a dictionary of :class:`~torch.Tensor` with keys as expected by
    the model. If ``None``, a dataloader is created from ``adata``.
data_loader_kwargs
    Keyword args for data loader, in dict form.
importance_weighting_kwargs
    Keyword arguments passed into
    :meth:`~scvi.model.base.RNASeqMixin.get_importance_weights`.

Returns
-------
If `n_samples` is provided and `return_mean` is False,
this method returns a 3d tensor of shape (n_samples, n_cells, n_genes).
If `n_samples` is provided and `return_mean` is True, it returns a 2d tensor
of shape (n_cells, n_genes).
In this case, the return type is :class:`~pandas.DataFrame` unless `return_numpy` is True.
Otherwise, the method expects `n_samples_overall` to be provided and returns a 2d tensor
of shape (n_samples_overall, n_genes).
```

### differential_expression

```python
MRVI.differential_expression(self, adata: 'AnnData | None' = None, sample_cov_keys: 'list[str] | None' = None, sample_subset: 'list[str] | None' = None, batch_size: 'int' = 128, use_vmap: "Literal['auto', True, False]" = 'auto', normalize_design_matrix: 'bool' = True, add_batch_specific_offsets: 'bool' = False, mc_samples: 'int' = 50, store_lfc: 'bool' = False, store_lfc_metadata_subset: 'list[str] | None' = None, store_baseline: 'bool' = False, eps_lfc: 'float' = 0.0001, filter_inadmissible_samples: 'bool' = False, lambd: 'float' = 0.0, delta: 'float | None' = 0.3, **filter_samples_kwargs) -> 'xr.Dataset'
```

```text
Compute cell-specific multivariate differential expression.

For every cell, we first compute all counterfactual cell-state shifts, defined as
``e_d = z_d - u``, where ``z_d`` is the latent representation of the cell for sample ``d``
and ``u`` is the sample-unaware latent representation. Then, we fit a linear model in each
cell of the form: ``e_d = X_d * beta_d + iid gaussian noise``.

Parameters
----------
sample_cov_keys
    List of sample covariates to consider for the multivariate analysis.
    These keys should be present in ``adata.obs``.
adata
    AnnData object to use for computing the local sample representation.
    If ``None``, the analysis is performed on all cells in the dataset.
sample_subset
    Optional list of samples to consider for the multivariate analysis.
    If ``None``, all samples are considered.
batch_size
    Batch size to use for computing the local sample representation.
use_vmap
    Whether to use vmap for computing the local sample representation.
normalize_design_matrix
    Whether to normalize the design matrix.
add_batch_specific_offsets
    Whether to offset the design matrix by adding batch-specific offsets to the design
    matrix. Setting this option to True is recommended when considering multi-site
    datasets.
mc_samples
    How many MC samples should be taken for computing betas.
store_lfc
    Whether to store the log-fold changes in the module.
    Storing log-fold changes is memory-intensive and may require specifying
    a smaller set of cells to analyze, e.g., by specifying ``adata``.
store_lfc_metadata_subset
    Specifies a subset of metadata for which log-fold changes are computed.
    These keys must be a subset of ``sample_cov_keys``.
    Only applies when ``store_lfc=True``.
store_baseline
    Whether to store the expression in the module if logfoldchanges are computed.
eps_lfc
    Epsilon to add to the log-fold changes to avoid detecting genes with low expression.
filter_inadmissible_samples
    Whether to filter out-of-distribution samples prior to performing the analysis.
lambd
    Regularization parameter for the linear model.
delta
    LFC threshold used to compute posterior DE probabilities.
    If None does not compute them to save memory consumption.
filter_samples_kwargs
    Keyword arguments to pass to :meth:`~scvi.external.MRVI.get_outlier_cell_sample_pairs`.

Returns
-------
A dataset containing the results of the differential expression analysis:

* ``"beta"``: Coefficients for each covariate across cells and latent dimensions.
* ``"effect_size"``: Effect sizes for each covariate across cells.
* ``"pvalue"``: P-values for each covariate across cells.
* ``"padj"``: Adjusted P-values for each covariate across cells using the
    Benjamini-Hochberg procedure.
* ``"lfc"``: Log fold changes for each covariate across cells and genes, if ``store_lfc``
    is ``True``.
* ``"lfc_std"``: Standard deviation of log fold changes, if ``store_lfc`` is ``True`` and
    ``delta`` is not ``None``.
* ``"pde"``: Posterior DE probabilities, if ``store_lfc`` is ``True`` and ``delta`` is not
    ``None``.
* ``"baseline_expression"``: Baseline expression levels for each covariate across cells and
    genes, if ``store_baseline`` is ``True``.
* ``"n_samples"``: Number of admissible samples for each cell, if
    ``filter_inadmissible_samples`` is ``True``.
```

### differential_abundance

```python
MRVI.differential_abundance(self, adata: 'AnnData | None' = None, sample_cov_keys: 'list[str] | None' = None, sample_subset: 'list[str] | None' = None, compute_log_enrichment: 'bool' = False, omit_original_sample: 'bool' = True, batch_size: 'int' = 128) -> 'xr.Dataset'
```

```text
Compute the differential abundance between samples.

Computes the logarithm of the ratio of the probabilities of each sample conditioned on the
estimated aggregate posterior distribution of each cell.

Parameters
----------
adata
    The data object to compute the differential abundance for.
    If not given, the data object stored in the model is used.
sample_cov_keys
    Keys for covariates (batch, etc.) that should also be taken into account
    when computing the differential abundance. At the moment, only discrete covariates are
    supported.
sample_subset
    Only computes differential abundance for these sample labels.
compute_log_enrichment
    Whether to compute the log enrichment scores for each covariate value.
omit_original_sample
    If true, each cell's sample-of-origin is discarded to compute aggregate posteriors.
    Only relevant if sample_cov_keys is not None.
batch_size
    Minibatch size for computing the differential abundance.

Returns
-------
A dataset with data variables:

* ``"log_probs"``: Array of shape ``(n_cells, n_samples)`` containing the log probabilities
    for each cell across samples.
* ``"{cov_key}_log_probs"``: For each key in ``sample_cov_keys``, an array of shape
    ``(n_cells, _cov_values)`` containing the log probabilities for each cell across
    covariate values.
```

### save

```python
MRVI.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
MRVI.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None)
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

Returns
-------
Model with loaded state dictionaries.

Examples
--------
>>> model = ModelClass.load(save_path, adata)
>>> model.get_....
```

### minify_adata

```python
MRVI.minify_adata(self, minified_data_type: 'MinifiedDataType' = 'latent_posterior_parameters', use_latent_qzm_key: 'str' = 'X_latent_qzm', use_latent_qzv_key: 'str' = 'X_latent_qzv') -> 'None'
```

```text
Minify the model's :attr:`~scvi.model.base.BaseModelClass.adata`.

Minifies the :class:`~anndata.AnnData` object associated with the model according to the
method specified by ``minified_data_type`` and registers the new fields with the model's
:class:`~scvi.data.AnnDataManager`. This also sets the ``minified_data_type`` attribute
of the underlying :class:`~scvi.module.base.BaseModuleClass` instance.

Parameters
----------
minified_data_type
    Method for minifying the data. One of the following:

    - ``"latent_posterior_parameters"``: Store the latent posterior mean and variance in
        :attr:`~anndata.AnnData.obsm` using the keys ``use_latent_qzm_key`` and
        ``use_latent_qzv_key``.
    - ``"latent_posterior_parameters_with_counts"``: Store the latent posterior mean and
        variance in :attr:`~anndata.AnnData.obsm` using the keys ``use_latent_qzm_key`` and
        ``use_latent_qzv_key``, and the raw count data in :attr:`~anndata.AnnData.X`.
use_latent_qzm_key
    Key to use for storing the latent posterior mean in :attr:`~anndata.AnnData.obsm` when
    ``minified_data_type`` is ``"latent_posterior"``.
use_latent_qzv_key
    Key to use for storing the latent posterior variance in :attr:`~anndata.AnnData.obsm`
    when ``minified_data_type`` is ``"latent_posterior"``.

Notes
-----
The modification is not done inplace -- instead the model is assigned a new (minified)
version of the :class:`~anndata.AnnData`.
```

### get_local_sample_distances

```python
MRVI.get_local_sample_distances(self, adata: 'AnnData | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, batch_size: 'int' = 256, use_mean: 'bool' = True, normalize_distances: 'bool' = False, use_vmap: "Literal['auto', True, False]" = 'auto', groupby: 'list[str] | str | None' = None, keep_cell: 'bool' = True, norm: 'str' = 'l2', mc_samples: 'int' = 10) -> 'xr.Dataset'
```

```text
Compute local sample distances.

Computes cell-specific distances between samples, of size ``(n_sample, n_sample)``,
stored as a Dataset, with variable name ``"cell"``, of size
``(n_cell, n_sample, n_sample)``. If in addition, ``groupby`` is provided, distances are
also aggregated by group. In this case, the group-specific distances
via the group name key.

Parameters
----------
adata
    AnnData object to use for computing the local sample representation.
dataloader
    Inference dataloader to materialize when the model was initialized without AnnData.
batch_size
    Batch size to use for computing the local sample representation.
use_mean
    Whether to use the mean of the latent representation as the local sample
    representation.
normalize_distances
    Whether to normalize the local sample distances. Normalizes by the standard deviation
    of the original intra-sample distances. Only works with ``use_mean=False``.
use_vmap
    Whether to use vmap for computing the local sample representation. Disabling vmap can
    be useful if running out of memory on a GPU.
groupby
    List of categorical keys or single key of the anndata that is used to group the cells.
keep_cell
    Whether to keep the original cell sample-sample distance matrices.
norm
    Norm to use for computing the local sample distances.
mc_samples
    Number of Monte Carlo samples to use for computing the local sample distances. Only
    relevant if ``use_mean=False``.
```

### posterior_predictive_sample

```python
MRVI.posterior_predictive_sample(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, transform_batch: 'list[Number | str] | None' = None, n_samples: 'int' = 1, gene_list: 'list[str] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, silent: 'bool' = True, **data_loader_kwargs) -> 'GCXS'
```

```text
Generate predictive samples from the posterior predictive distribution.

The posterior predictive distribution is denoted as :math:`p(\hat{x} \mid x)`, where
:math:`x` is the input data and :math:`\hat{x}` is the sampled data.

We sample from this distribution by first sampling ``n_samples`` times from the posterior
distribution :math:`q(z \mid x)` for a given observation, and then sampling from the
likelihood :math:`p(\hat{x} \mid z)` for each of these.

Parameters
----------
adata
    :class:`~anndata.AnnData` object with an equivalent structure to the model's dataset.
    If ``None``, defaults to the :class:`~anndata.AnnData` object used to initialize the
    model.
indices
    Indices of the observations in ``adata`` to use. If ``None``, defaults to all the
    observations.
transform_batch
    Batch to condition on.
    If transform_batch is:
    - None, then real observed batch is used.
    - int, then batch transform_batch is used.
    - Otherwise based on string
n_samples
    Number of Monte Carlo samples to draw from the posterior predictive distribution for
    each observation.
gene_list
    Names of the genes to which to subset. If ``None``, defaults to all genes.
batch_size
    Minibatch size to use for data loading and model inference. Defaults to
    ``scvi.settings.batch_size``. Passed into ``BaseModelClass._make_data_loader``.
dataloader
    An iterator over minibatches of data on which to compute the metric. The minibatches
    should be formatted as a dictionary of :class:`~torch.Tensor` with keys as expected by
    the model. If ``None``, a dataloader is created from ``adata``.
**data_loader_kwargs
    Keyword args for data loader.

Returns
-------
Sparse multidimensional array of shape ``(n_obs, n_vars)`` if ``n_samples == 1``, else
``(n_obs, n_vars, n_samples)``.
```

### get_likelihood_parameters

```python
MRVI.get_likelihood_parameters(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, n_samples: 'int | None' = 1, give_mean: 'bool | None' = False, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, **data_loader_kwargs) -> 'dict[str, np.ndarray]'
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

- `compute_local_statistics(self, reductions: 'list[MRVIReduction]', adata: 'AnnData | None' = None, indices: 'npt.ArrayLike | None' = None, batch_size: 'int | None' = None, use_vmap: "Literal['auto', True, False]" = 'auto', norm: 'str' = 'l2', mc_samples: 'int' = 10, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None) -> 'xr.Dataset'`: Compute local statistics from counterfactual sample representations.
- `convert_legacy_save(dir_path: 'str', output_dir_path: 'str', overwrite: 'bool' = False, prefix: 'str | None' = None, **save_kwargs) -> 'None'`: Converts a legacy saved model (<v0.15.0) to the updated save format.
- `data_registry(self, registry_key: 'str') -> 'np.ndarray | pd.DataFrame'`: Returns the object in AnnData associated with the key in the data registry.
- `deregister_manager(self, adata: 'AnnData | None' = None)`: Deregisters the :class:`~scvi.data.AnnDataManager` instance associated with `adata`.
- `get_aggregated_posterior(self, adata: 'AnnData | None' = None, sample: 'str | int | None' = None, indices: 'npt.ArrayLike | None' = None, batch_size: 'int' = 256) -> 'Distribution'`: Computes the aggregated posterior over the ``u`` latent representations.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_batch_representation(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, batch_size: 'int | None' = None) -> 'np.ndarray'`: Get the batch representation for a given set of indices.
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float'`: Compute the evidence lower bound (ELBO) on the data.
- `get_feature_correlation_matrix(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, n_samples: 'int' = 10, batch_size: 'int' = 64, rna_size_factor: 'int' = 1000, transform_batch: 'list[Number | str] | None' = None, correlation_type: "Literal['spearman', 'pearson']" = 'spearman', silent: 'bool' = True) -> 'pd.DataFrame'`: Generate gene-gene correlation matrix using scvi uncertainty and expression.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_importance_weights(self, adata: 'AnnData | None', indices: 'list[int] | None', qz: 'db.Distribution', px: 'db.Distribution', zs: 'torch.Tensor', max_cells: 'int' = 1024, truncation: 'bool' = False, n_mc_samples: 'int' = 500, n_mc_samples_per_pass: 'int' = 250, **data_loader_kwargs) -> 'np.ndarray'`: Computes importance weights for the given samples.
- `get_latent_library_size(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, give_mean: 'bool' = True, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, **data_loader_kwargs) -> 'np.ndarray'`: Returns the latent library size for each cell.
- `get_local_sample_representation(self, adata: 'AnnData | None' = None, indices: 'npt.ArrayLike | None' = None, batch_size: 'int' = 256, use_mean: 'bool' = True, use_vmap: "Literal['auto', True, False]" = 'auto') -> 'xr.DataArray'`: Compute the local sample representation of the cells in the ``adata`` object.
- `get_marginal_ll(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_mc_samples: 'int' = 1000, batch_size: 'int | None' = None, return_mean: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float | Tensor'`: Compute the marginal log-likehood of the data.
- `get_outlier_cell_sample_pairs(self, adata: 'AnnData | None' = None, subsample_size: 'int' = 5000, quantile_threshold: 'float' = 0.05, admissibility_threshold: 'float' = 0.0, batch_size: 'int' = 256) -> 'xr.Dataset'`: Compute admissibility scores for cell-sample pairs.
- `get_reconstruction_error(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'dict[str, float]'`: Compute the reconstruction error on the data.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
- `get_var_names(self, legacy_mudata_format=False) -> 'dict'`: Variable names of input data.
- `load_registry(dir_path: 'str', prefix: 'str | None' = None) -> 'dict'`: Return the full registry saved with the model.
- `prepare_query_mudata(mdata: 'MuData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'MuData | dict[str, pd.Index] | None'`: Prepare multimodal dataset for query integration.
- `register_manager(adata_manager: 'AnnDataManager')`: Registers an :class:`~scvi.data.AnnDataManager` instance with this model class.
- `setup_annbatch(collection_path: 'str | None' = None, paths: 'list[str] | None' = None, batch_key: 'str | None' = None, labels_key: 'str | None' = None, sample_key: 'str | None' = None, unlabeled_category: 'str' = 'Unknown', layer: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, rebuild: 'bool' = True, batch_size: 'int' = 4096, chunk_size: 'int' = 256, preload_nchunks: 'int' = 32, preload_to_gpu: 'bool' = True, dataset_size: 'int | str' = '20GB', shuffle: 'bool' = False, var_subset: 'list[str] | None' = None, merge: "Literal['same', 'unique', 'first', 'only'] | None" = None, adatas: 'list[AnnData] | None' = None, use_class_sampler: 'bool' = False, class_sampler_key: 'str | None' = None, class_weights=None)`: Set up a model from on-disk AnnData files via the annbatch streaming loader.
- `to_device(self, device: 'str | int | torch.device')`: Move the model to the device.
- `transfer_fields(self, adata: 'AnnOrMuData', **kwargs) -> 'AnnData'`: Transfer fields from a model to an AnnData object.
- `update_sample_info(self, adata: 'AnnData | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None)`: Initialize/update metadata in the case where additional covariates are added.
- `update_setup_method_args(self, setup_method_args: 'dict')`: Update setup method args.
- `view_anndata_setup(self, adata: 'AnnOrMuData | None' = None, hide_state_registries: 'bool' = False) -> 'None'`: Print summary of the setup for the initial AnnData or a given AnnData object.
- `view_registry(self, hide_state_registries: 'bool' = False) -> 'None'`: Prints summary of the registry.
- `view_setup_args(dir_path: 'str', prefix: 'str | None' = None) -> 'None'`: Print args used to setup a saved model.
- `view_setup_method_args(self) -> 'None'`: Prints setup kwargs used to produce a given registry.
