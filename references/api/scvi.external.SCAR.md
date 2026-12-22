# scvi.external.SCAR

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.SCAR(adata: 'AnnData | None' = None, registry: 'dict | None' = None, ambient_profile: 'str | np.ndarray | pd.DataFrame | torch.Tensor | None' = None, n_hidden: 'int' = 150, n_latent: 'int' = 15, n_layers: 'int' = 2, dropout_rate: 'float' = 0.0, gene_likelihood: "Literal['zinb', 'nb', 'b', 'poisson']" = 'b', latent_distribution: "Literal['normal', 'ln']" = 'normal', scale_activation: "Literal['softmax', 'softplus', 'softplus_sp']" = 'softplus_sp', sparsity: 'float' = 0.9, **model_kwargs)
```

```text
Ambient RNA removal in scRNA-seq data :cite:p:`Sheng22`.

Original implementation: https://github.com/Novartis/scar.
The models are parameter matched in architecture, activations, dropout, sparsity, and batch
normalization.

Parameters
----------
adata
    AnnData object that has been registered via :meth:`~scvi.external.SCAR.setup_anndata`.
ambient_profile
    The probability of occurrence of each ambient transcript.            If None, averaging cells to estimate the ambient profile, by default None.
n_hidden
    Number of nodes per hidden layer.
n_latent
    Dimensionality of the latent space.
n_layers
    Number of hidden layers used for encoder and decoder NNs.
dropout_rate
    Dropout rate for neural networks.
gene_likelihood
    One of:
    * ``'b'`` - Binomial distribution
    * ``'nb'`` - Negative binomial distribution
    * ``'zinb'`` - Zero-inflated negative binomial distribution
    * ``'poisson'`` - Poisson distribution
latent_distribution
    One of:
    * ``'normal'`` - Normal distribution
    * ``'ln'`` - Logistic normal distribution (Normal(0, I) transformed by softmax)
scale_activation
    Activation layer to use for px_scale_decoder
sparsity
    The sparsity of expected native signals. It varies between datasets,
    e.g., if one prefilters genes -- using only highly variable genes --
    the sparsity should be low; on the other hand, it should be set high
    in the case of unflitered genes.
**model_kwargs
    Keyword args for :class:`~scvi.external.SCAR`

Examples
--------
>>> adata = anndata.read_h5ad(path_to_anndata)
>>> raw_adata = anndata.read_h5ad(path_to_raw_anndata)
>>> scvi.external.SCAR.setup_anndata(adata, batch_key="batch")
>>> scvi.external.SCAR.get_ambient_profile(adata=adata, raw_adata=raw_adata, prob=0.995)
>>> vae = scvi.external.SCAR(adata)
>>> vae.train()
>>> adata.obsm["X_scAR"] = vae.get_latent_representation()
>>> adata.layers['denoised'] = vae.get_denoised_counts()
```

## Main methods

### setup_anndata

```python
SCAR.setup_anndata(adata: 'AnnData', batch_key: 'str | None' = None, labels_key: 'str | None' = None, layer: 'str | None' = None, size_factor_key: 'str | None' = None, **kwargs)
```

```text
Sets up the :class:`~anndata.AnnData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
adata
    AnnData object. Rows represent cells, columns represent features.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
labels_key
    key in `adata.obs` for label information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_labels']`. If `None`, assigns the same label
    to all the data.
layer
    if not `None`, uses this as the key in `adata.layers` for raw count data.
size_factor_key
    key in `adata.obs` for size factor information. Instead of using library size as a size factor,
    the provided size factor column will be used as offset in the mean of the likelihood. Assumed
    to be on linear scale.
```

### train

```python
SCAR.train(self, max_epochs: 'int | None' = None, accelerator: 'str' = 'auto', devices: 'int | list[int] | str' = 'auto', train_size: 'float | None' = None, validation_size: 'float | None' = None, shuffle_set_split: 'bool' = True, load_sparse_tensor: 'bool' = False, batch_size: 'int' = 128, early_stopping: 'bool' = False, datasplitter_kwargs: 'dict | None' = None, plan_config: 'KwargsLike | None' = None, plan_kwargs: 'KwargsLike | None' = None, datamodule: 'LightningDataModule | None' = None, trainer_config: 'KwargsLike | None' = None, **trainer_kwargs)
```

```text
Train the model.

Parameters
----------
max_epochs
    The maximum number of epochs to train the model. The actual number of epochs may be
    less if early stopping is enabled. If ``None``, defaults to a heuristic based on
    :func:`~scvi.model.get_max_epochs_heuristic`. Must be passed in if ``datamodule`` is
    passed in, and it does not have an ``n_obs`` attribute.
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
    Float, or None. Size of training set in the range ``[0.0, 1.0]``. The default is None,
    which is practically 0.9 and potentially adding a small last batch to validation cells.
    Passed into :class:`~scvi.dataloaders.DataSplitter`.
    Not used if ``datamodule`` is passed in.
validation_size
    Size of the test set. If ``None``, defaults to ``1 - train_size``. If
    ``train_size + validation_size < 1``, the remaining cells belong to a test set. Passed
    into :class:`~scvi.dataloaders.DataSplitter`. Not used if ``datamodule`` is passed in.
shuffle_set_split
    Whether to shuffle indices before splitting. If ``False``, the val, train, and test set
    are split in the sequential order of the data according to ``validation_size`` and
    ``train_size`` percentages. Passed into :class:`~scvi.dataloaders.DataSplitter`. Not
    used if ``datamodule`` is passed in.
load_sparse_tensor
    ``EXPERIMENTAL`` If ``True``, loads data with sparse CSR or CSC layout as a
    :class:`~torch.Tensor` with the same layout. Can lead to speedups in data transfers to
    GPUs, depending on the sparsity of the data. Passed into
    :class:`~scvi.dataloaders.DataSplitter`. Not used if ``datamodule`` is passed in.
batch_size
    Minibatch size to use during training. Passed into
    :class:`~scvi.dataloaders.DataSplitter`. Not used if ``datamodule`` is passed in.
early_stopping
    Perform early stopping. Additional arguments can be passed in through ``**kwargs``.
    See :class:`~scvi.train.Trainer` for further options.
datasplitter_kwargs
    Additional keyword arguments passed into :class:`~scvi.dataloaders.DataSplitter`.
    Values in this argument can be overwritten by arguments directly passed into this
    method, when appropriate. Not used if ``datamodule`` is passed in.
plan_config
    Configuration object or mapping used to build :class:`~scvi.train.TrainingPlan`.
    Values in ``plan_kwargs`` and explicit arguments take precedence.
plan_kwargs
    Additional keyword arguments passed into :class:`~scvi.train.TrainingPlan`. Values in
    this argument can be overwritten by arguments directly passed into this method, when
    appropriate.
datamodule
    ``EXPERIMENTAL`` A :class:`~lightning.pytorch.core.LightningDataModule` instance to use
    for training in place of the default :class:`~scvi.dataloaders.DataSplitter`. Can only
    be passed in if the model was not initialized with :class:`~anndata.AnnData`.
trainer_config
    Configuration object or mapping used to build :class:`~scvi.train.Trainer`. Values in
    ``trainer_kwargs`` and explicit arguments take precedence.
**kwargs
   Additional keyword arguments passed into :class:`~scvi.train.Trainer`.
```

### get_latent_representation

```python
SCAR.get_latent_representation(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, give_mean: 'bool' = True, mc_samples: 'int' = 5000, batch_size: 'int | None' = None, return_dist: 'bool' = False, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, **data_loader_kwargs) -> 'npt.NDArray | tuple[npt.NDArray, npt.NDArray]'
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
SCAR.get_normalized_expression(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, transform_batch: 'list[Number | str] | None' = None, gene_list: 'list[str] | None' = None, library_size: "float | Literal['latent']" = 1, n_samples: 'int' = 1, n_samples_overall: 'int' = None, weights: "Literal['uniform', 'importance'] | None" = None, batch_size: 'int | None' = None, return_mean: 'bool' = True, return_numpy: 'bool | None' = None, silent: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, data_loader_kwargs: 'dict | None' = None, **importance_weighting_kwargs) -> 'np.ndarray | pd.DataFrame'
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
    - None, then real observed batch is used.
    - int, then batch transform_batch is used.
    - Otherwise based on string
gene_list
    Return frequencies of expression for a subset of genes.
    This can save memory when working with large datasets and few genes are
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
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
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
In this case, return type is :class:`~pandas.DataFrame` unless `return_numpy` is True.
Otherwise, the method expects `n_samples_overall` to be provided and returns a 2d tensor
of shape (n_samples_overall, n_genes).
```

### differential_expression

```python
SCAR.differential_expression(self, adata: 'AnnData | None' = None, groupby: 'str | None' = None, group1: 'list[str] | None' = None, group2: 'str | None' = None, idx1: 'list[int] | list[bool] | str | None' = None, idx2: 'list[int] | list[bool] | str | None' = None, mode: "Literal['vanilla', 'change']" = 'vanilla', delta: 'float' = 0.25, batch_size: 'int | None' = None, all_stats: 'bool' = True, batch_correction: 'bool' = False, batchid1: 'list[str] | None' = None, batchid2: 'list[str] | None' = None, fdr_target: 'float' = 0.05, silent: 'bool' = False, weights: "Literal['uniform', 'importance'] | None" = 'uniform', filter_outlier_cells: 'bool' = False, importance_weighting_kwargs: 'dict | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, **kwargs) -> 'pd.DataFrame'
```

```text
A unified method for differential expression analysis.

Implements ``'vanilla'`` DE :cite:p:`Lopez18` and ``'change'`` mode DE :cite:p:`Boyeau19`.

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData.
    If None, defaults to the AnnData object used to initialize the model.
groupby
    The key of the observations grouping to consider.
group1
    Subset of groups, e.g. [`'g1'`, `'g2'`, `'g3'`], to which comparison
    shall be restricted, or all groups in `groupby` (default).
group2
    If `None`, compare each group in `group1` to the union of the rest of the groups
    in `groupby`. If a group identifier, compare with respect to this group.
idx1
    `idx1` and `idx2` can be used as an alternative to the AnnData keys.
    Custom identifier for `group1` that can be of three sorts: (1) a boolean mask,
    (2) indices, or (3) a string. If it is a string, then it will query indices that
    verifies conditions on `adata.obs`, as described in :meth:`pandas.DataFrame.query`
    If `idx1` is not `None`, this option overrides `group1`
    and `group2`.
idx2
    Custom identifier for `group2` that has the same
    properties as `idx1`.
    By default, includes all cells not specified in
    `idx1`.
mode
    Method for differential expression. See user guide for full explanation.
delta
    specific case of region inducing differential expression.
    In this case, we suppose that :math:`R \setminus [-\delta, \delta]` does not induce
    differential expression (change model default case).
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
all_stats
    Concatenate count statistics (e.g., mean expression group 1) to DE results.
batch_correction
    Whether to correct for batch effects in DE inference.
batchid1
    Subset of categories from `batch_key` registered in ``setup_anndata``,
    e.g. [`'batch1'`, `'batch2'`, `'batch3'`], for `group1`. Only used if `batch_correction` is
    `True`, and by default all categories are used.
batchid2
    Same as `batchid1` for group2. `batchid2` must either have null intersection with `batchid1`,
    or be exactly equal to `batchid1`. When the two sets are exactly equal, cells are compared by
    decoding on the same batch. When sets have null intersection, cells from `group1` and `group2`
    are decoded on each group in `group1` and `group2`, respectively.
fdr_target
    Tag features as DE based on posterior expected false discovery rate.
silent
    If True, disables the progress bar. Default: False.
weights
    Weights to use for sampling. If `None`, defaults to `"uniform"`.
filter_outlier_cells
    Whether to filter outlier cells with
    :meth:`~scvi.model.base.DifferentialComputation.filter_outlier_cells`.
importance_weighting_kwargs
    Keyword arguments passed into
    :meth:`~scvi.model.base.RNASeqMixin.get_importance_weights`.
dataloader
    Inference dataloader to materialize when the model was initialized without AnnData.
**kwargs
    Keyword args for :meth:`scvi.model.base.DifferentialComputation.get_bayes_factors`

Returns
-------
Differential expression DataFrame.
```

### differential_abundance

```python
SCAR.differential_abundance(self, adata: 'AnnOrMuData | None' = None, adata_sub: 'AnnOrMuData | None' = None, sample_key: 'str | None' = None, batch_size: 'int' = 128, num_cells_posterior: 'int | None' = None, dof: 'float | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None)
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

### save

```python
SCAR.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
SCAR.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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

### get_ambient_profile

```python
SCAR.get_ambient_profile(self_or_adata, raw_adata: 'AnnData | None' = None, dataloader=None, prob: 'float' = 0.995, min_raw_counts: 'int' = 2, iterations: 'int' = 3, n_batch: 'int' = 1, sample: 'int' = 50000)
```

```text
Calculate ambient profile for relevant features.

Identify the cell-free droplets through a multinomial distribution. See EmptyDrops
:cite:p:`Lun2019` for details.

Parameters
----------
adata
    A filtered adata object, loaded from filtered_feature_bc_matrix using `scanpy.read`,
    gene filtering is recommended to save memory.
raw_adata
    A raw adata object, loaded from raw_feature_bc_matrix using `scanpy.read`.
prob
    The probability of each gene, considered as containing ambient RNA if greater than prob
    (joint prob equals to the product of all genes for a droplet), by default 0.995.
min_raw_counts
    Total counts filter for raw_adata, filtering out low counts to save memory, by default
    2.
iterations
    Total iterations, by default 3.
n_batch
    Total number of batches, set it to a bigger number when the out-of-memory issue occurs,
    by default 1.
sample
    Randomly sample droplets to test, if greater than total droplets, use all droplets, by
    default 50000.

Returns
-------
The relevant ambient profile is added in `adata.varm`
```

### get_denoised_counts

```python
SCAR.get_denoised_counts(self, adata: 'AnnData | None' = None, n_samples: 'int' = 1, batch_size: 'int | None' = None) -> 'np.ndarray'
```

```text
Generate observation samples from the posterior predictive distribution.

The posterior predictive distribution is written as :math:`p(\hat{x} \mid x)`.

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData. If `None`, defaults to the
    AnnData object used to initialize the model.
n_samples
    Number of samples for each cell.
batch_size
    Minibatch size for data loading into the model. Defaults to `scvi.settings.batch_size`.

Returns
-------
tensor with shape (n_cells, n_genes)
```

### posterior_predictive_sample

```python
SCAR.posterior_predictive_sample(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, transform_batch: 'list[Number | str] | None' = None, n_samples: 'int' = 1, gene_list: 'list[str] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, silent: 'bool' = True, **data_loader_kwargs) -> 'GCXS'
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
SCAR.get_likelihood_parameters(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, n_samples: 'int | None' = 1, give_mean: 'bool | None' = False, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, **data_loader_kwargs) -> 'dict[str, np.ndarray]'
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
- `get_aggregated_posterior(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dof: 'float | None' = 3.0) -> 'torch.distributions.Distribution'`: Compute the aggregated posterior over the ``u`` latent representations.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float'`: Compute the evidence lower bound (ELBO) on the data.
- `get_feature_correlation_matrix(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, n_samples: 'int' = 10, batch_size: 'int' = 64, rna_size_factor: 'int' = 1000, transform_batch: 'list[Number | str] | None' = None, correlation_type: "Literal['spearman', 'pearson']" = 'spearman', silent: 'bool' = True) -> 'pd.DataFrame'`: Generate gene-gene correlation matrix using scvi uncertainty and expression.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_importance_weights(self, adata: 'AnnData | None', indices: 'list[int] | None', qz: 'db.Distribution', px: 'db.Distribution', zs: 'torch.Tensor', max_cells: 'int' = 1024, truncation: 'bool' = False, n_mc_samples: 'int' = 500, n_mc_samples_per_pass: 'int' = 250, **data_loader_kwargs) -> 'np.ndarray'`: Computes importance weights for the given samples.
- `get_latent_library_size(self, adata: 'AnnData | None' = None, indices: 'list[int] | None' = None, give_mean: 'bool' = True, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, **data_loader_kwargs) -> 'np.ndarray'`: Returns the latent library size for each cell.
- `get_marginal_ll(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_mc_samples: 'int' = 1000, batch_size: 'int | None' = None, return_mean: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float | Tensor'`: Compute the marginal log-likehood of the data.
- `get_reconstruction_error(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'dict[str, float]'`: Compute the reconstruction error on the data.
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
