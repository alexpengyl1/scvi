# scvi.external.TOTALANVI

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.TOTALANVI(adata: 'AnnOrMuData', n_latent: 'int' = 20, gene_dispersion: "Literal['gene', 'gene-batch', 'gene-label', 'gene-cell']" = 'gene', protein_dispersion: "Literal['protein', 'protein-batch', 'protein-label']" = 'protein', gene_likelihood: "Literal['zinb', 'nb']" = 'nb', latent_distribution: "Literal['normal', 'ln']" = 'normal', empirical_protein_background_prior: 'bool | None' = None, override_missing_proteins: 'bool' = False, linear_classifier: 'bool' = False, **model_kwargs)
```

```text
total Variational Inference :cite:p:`GayosoSteier21`.

Parameters
----------
adata
    AnnData object that has been registered via
    :meth:`~scvi.external.TOTALANVI.setup_anndata`.
n_latent
    Dimensionality of the latent space.
gene_dispersion
    One of the following:

    * ``'gene'`` - genes_dispersion parameter of NB is constant per gene across cells
    * ``'gene-batch'`` - genes_dispersion can differ between different batches
    * ``'gene-label'`` - genes_dispersion can differ between different labels
protein_dispersion
    One of the following:

    * ``'protein'`` - protein_dispersion parameter is constant per protein across cells
    * ``'protein-batch'`` - protein_dispersion can differ between different batches NOT TESTED
    * ``'protein-label'`` - protein_dispersion can differ between different labels NOT TESTED
gene_likelihood
    One of:

    * ``'nb'`` - Negative binomial distribution
    * ``'zinb'`` - Zero-inflated negative binomial distribution
latent_distribution
    One of:

    * ``'normal'`` - Normal distribution
    * ``'ln'`` - Logistic normal distribution (Normal(0, I) transformed by softmax)
empirical_protein_background_prior
    Set the initialization of protein background prior empirically. This option fits a GMM for
    each of 100 cells per batch and averages the distributions. Note that even with this option
    set to `True`, this only initializes a parameter that is learned during inference. If
    `False`, randomly initializes. The default (`None`), sets this to `True` if greater than 10
    proteins are used.
override_missing_proteins
    If `True`, will not treat proteins with all 0 expression in a particular batch as missing.
linear_classifier
    If ``True``, uses a single linear layer for classification instead of a
    multi-layer perceptron.
**model_kwargs
    Keyword args for :class:`~scvi.module.TOTALVAE`

Examples
--------
>>> adata = anndata.read_h5ad(path_to_anndata)
>>> scvi.model.TOTALANVI.setup_anndata(
        adata, batch_key="batch", protein_expression_obsm_key="protein_expression"
    )
>>> vae = scvi.model.TOTALANVI(adata)
>>> vae.train()
>>> adata.obsm["X_totalANVI"] = vae.get_latent_representation()
>>> adata.obs["pred_label"] = vae.predict()

Notes
-----
Further usage examples in tutorials is TBD
```

## Main methods

### setup_anndata

```python
TOTALANVI.setup_anndata(adata: 'AnnData', protein_expression_obsm_key: 'str', protein_names_uns_key: 'str | None' = None, batch_key: 'str | None' = None, panel_key: 'str | None' = None, layer: 'str | None' = None, size_factor_key: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, labels_key: 'str | None' = None, unlabeled_category: 'str | None' = None, **kwargs)
```

```text
Sets up the :class:`~anndata.AnnData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
adata
    AnnData object. Rows represent cells, columns represent features.
protein_expression_obsm_key
    key in `adata.obsm` for protein expression data.
protein_names_uns_key
    key in `adata.uns` for protein names. If None, will use the column names of
    `adata.obsm[protein_expression_obsm_key]` if it is a DataFrame, else will assign
    sequential names to proteins.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
panel_key
    key in 'adata.obs' for the various panels used to measure proteins.
layer
    if not `None`, uses this as the key in `adata.layers` for raw count data.
size_factor_key
    key in `adata.obs` for size factor information. Instead of using library size as a size factor,
    the provided size factor column will be used as offset in the mean of the likelihood. Assumed
    to be on linear scale.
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
labels_key
    key in `adata.obs` for label information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_labels']`. If `None`, assigns the same label
    to all the data.
unlabeled_category
    value in `adata.obs[labels_key]` that indicates unlabeled observations.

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
TOTALANVI.setup_mudata(mdata: 'MuData', rna_layer: 'str | None' = None, protein_layer: 'str | None' = None, batch_key: 'str | None' = None, panel_key: 'str | None' = None, size_factor_key: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, labels_key: 'str | None' = None, unlabeled_category: 'str | None' = None, modalities: 'dict[str, str] | None' = None, **kwargs)
```

```text
Sets up the :class:`~mudata.MuData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
mdata
    MuData object. Rows represent cells, columns represent features.
rna_layer
    RNA layer key. If `None`, will use `.X` of specified modality key.
protein_layer
    Protein layer key. If `None`, will use `.X` of specified modality key.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
panel_key
    key in 'adata.obs' for the various panels used to measure proteins.
size_factor_key
    key in `adata.obs` for size factor information. Instead of using library size as a size factor,
    the provided size factor column will be used as offset in the mean of the likelihood. Assumed
    to be on linear scale.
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
labels_key
    key in `adata.obs` for label information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_labels']`. If `None`, assigns the same label
    to all the data.
unlabeled_category
    value in `adata.obs[labels_key]` that indicates unlabeled observations.
modalities
    Dictionary mapping parameters to modalities.

Examples
--------
>>> mdata = muon.read_10x_h5("pbmc_10k_protein_v3_filtered_feature_bc_matrix.h5")
>>> scvi.external.TOTALANVI.setup_mudata(
...     mdata,
...     labels_key="labels",
...     unlabeled_category="Unknown",
...     modalities={"rna_layer": "rna", "protein_layer": "prot"},
... )
>>> vae = scvi.external.TOTALANVI(mdata)
```

### from_totalvi_model

```python
TOTALANVI.from_totalvi_model(totalvi_model: 'TOTALVI', unlabeled_category: 'str', labels_key: 'str | None' = None, adata: 'AnnOrMuData | None' = None, **totalanvi_kwargs)
```

```text
Initialize totalVI model with weights from pretrained :class:`~scvi.model.TOTALVI` model

Parameters
----------
totalvi_model
    Pretrained totalvi model
labels_key
    key in `adata.obs` or a MuData modality's `.obs` for label information. Label
    categories can not be different if labels_key was used to setup the TOTALVI model.
    If None, uses the `labels_key` used to setup the TOTALVI model. If that was None,
    and error is raised.
unlabeled_category
    Value used for unlabeled cells in `labels_key` used to setup AnnData with scvi.
adata
    AnnData or MuData object that has been registered via
    :meth:`~scvi.external.TOTALANVI.setup_anndata` or
    :meth:`~scvi.external.TOTALANVI.setup_mudata`.
totalanvi_kwargs
    kwargs for totalANVI model
```

### train

```python
TOTALANVI.train(self, max_epochs: 'int | None' = None, n_samples_per_label: 'float | None' = None, check_val_every_n_epoch: 'int | None' = None, train_size: 'float' = 0.9, validation_size: 'float | None' = None, shuffle_set_split: 'bool' = True, batch_size: 'int' = 128, accelerator: 'str' = 'auto', devices: 'int | list[int] | str' = 'auto', adversarial_classifier: 'bool | None' = None, datasplitter_kwargs: 'dict | None' = None, plan_config: 'KwargsLike | None' = None, plan_kwargs: 'KwargsLike | None' = None, datamodule: 'LightningDataModule | None' = None, trainer_config: 'KwargsLike | None' = None, **trainer_kwargs)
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
TOTALANVI.prepare_query_anndata(adata: 'AnnData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'AnnData | pd.Index | None'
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
TOTALANVI.load_query_data(adata: 'AnnOrMuData' = None, reference_model: 'str | BaseModelClass' = None, registry: 'dict' = None, inplace_subset_query_vars: 'bool' = False, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', unfrozen: 'bool' = False, freeze_dropout: 'bool' = False, freeze_expression: 'bool' = True, freeze_decoder_first_layer: 'bool' = True, freeze_batchnorm_encoder: 'bool' = True, freeze_batchnorm_decoder: 'bool' = False, freeze_classifier: 'bool' = True, transfer_batch: 'bool' = True, datamodule: 'LightningDataModule | None' = None)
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
TOTALANVI.get_latent_representation(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, give_mean: 'bool' = True, mc_samples: 'int' = 5000, batch_size: 'int | None' = None, return_dist: 'bool' = False, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, **data_loader_kwargs) -> 'npt.NDArray | tuple[npt.NDArray, npt.NDArray]'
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
TOTALANVI.get_normalized_expression(self, adata=None, indices=None, n_samples_overall: 'int | None' = None, transform_batch: 'Sequence[Number | str] | None' = None, gene_list: 'Sequence[str] | None' = None, protein_list: 'Sequence[str] | None' = None, library_size: "float | Literal['latent'] | None" = 1, n_samples: 'int' = 1, sample_protein_mixing: 'bool' = False, scale_protein: 'bool' = False, include_protein_background: 'bool' = False, batch_size: 'int | None' = None, return_mean: 'bool' = True, return_numpy: 'bool | None' = None, silent: 'bool' = True, include_protein_efficiency: 'bool' = False) -> 'tuple[np.ndarray | pd.DataFrame, np.ndarray | pd.DataFrame]'
```

```text
Returns the normalized gene expression and protein expression.

This is denoted as :math:`\rho_n` in the totalVI paper for genes, and TODO
for proteins, :math:`(1-\pi_{nt})\alpha_{nt}\beta_{nt}`.

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData. If `None`, defaults to the
    AnnData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
n_samples_overall
    Number of samples to use in total
transform_batch
    Batch to condition on.
    If transform_batch is:

    - None, then real observed batch is used
    - int, then batch transform_batch is used
    - List[int], then average over batches in list
gene_list
    Return frequencies of expression for a subset of genes.
    This can save memory when working with large datasets and few genes are
    of interest.
protein_list
    Return protein expression for a subset of genes.
    This can save memory when working with large datasets and few genes are
    of interest.
library_size
    Scale the expression frequencies to a common library size.
    This allows gene expression levels to be interpreted on a common scale of relevant
    magnitude.
n_samples
    Get sample scale from multiple samples.
sample_protein_mixing
    Sample mixing bernoulli, setting background to zero
scale_protein
    Make protein expression sum to 1
include_protein_background
    Include background component for protein expression
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
return_mean
    Whether to return the mean of the samples.
return_numpy
    Return a `np.ndarray` instead of a `pd.DataFrame`. Includes gene
    names as columns. If either n_samples=1 or return_mean=True, defaults to False.
    Otherwise, it defaults to True.
silent
    If True, disables the progress bar. Default: False.
include_protein_efficiency
    Multiply protein expression by the learned per-protein, per-batch capture efficiency,
    putting it on the same scale as the protein likelihood. By default the efficiency is
    treated as a technical factor (analogous to library size for genes) and left out.
    If `transform_batch` is given, the efficiency of that batch is used.

Returns
-------
- **gene_normalized_expression** - normalized expression for RNA
- **protein_normalized_expression** - normalized expression for proteins

If ``n_samples`` > 1 and ``return_mean`` is False, then the shape is
``(samples, cells, genes)``. Otherwise, shape is ``(cells, genes)``. Return type is
``pd.DataFrame`` unless ``return_numpy`` is True.
```

### differential_expression

```python
TOTALANVI.differential_expression(self, adata: 'AnnData | None' = None, groupby: 'str | None' = None, group1: 'Iterable[str] | None' = None, group2: 'str | None' = None, idx1: 'Sequence[int] | Sequence[bool] | str | None' = None, idx2: 'Sequence[int] | Sequence[bool] | str | None' = None, mode: "Literal['vanilla', 'change']" = 'change', delta: 'float' = 0.25, batch_size: 'int | None' = None, all_stats: 'bool' = True, batch_correction: 'bool' = False, batchid1: 'Iterable[str] | None' = None, batchid2: 'Iterable[str] | None' = None, fdr_target: 'float' = 0.05, silent: 'bool' = False, protein_prior_count: 'float' = 0.1, scale_protein: 'bool' = False, sample_protein_mixing: 'bool' = False, include_protein_background: 'bool' = False, use_field: 'list' = None, pseudocounts: 'float | None' = 1e-05, **kwargs) -> 'pd.DataFrame'
```

```text
A unified method for differential expression analysis.

Implements `"vanilla"` DE :cite:p:`Lopez18`. and `"change"` mode DE :cite:p:`Boyeau19`.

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
protein_prior_count
    Prior count added to protein expression before LFC computation
scale_protein
    Force protein values to sum to one in every single cell (post-hoc normalization)
sample_protein_mixing
    Sample the protein mixture component, i.e., use the parameter to sample a Bernoulli
    that determines if expression is from foreground/background.
include_protein_background
    Include the protein background component as part of the protein expression
use_field
    By default, uses protein and RNA field disable here to perform only RNA or protein DE.
pseudocounts
    pseudocount offset used for the mode `change`.
    When None, observations from non-expressed genes are used to estimate its value.
**kwargs
    Keyword args for :meth:`scvi.model.base.DifferentialComputation.get_bayes_factors`

Returns
-------
Differential expression DataFrame.
```

### differential_abundance

```python
TOTALANVI.differential_abundance(self, adata: 'AnnOrMuData | None' = None, adata_sub: 'AnnOrMuData | None' = None, sample_key: 'str | None' = None, batch_size: 'int' = 128, num_cells_posterior: 'int | None' = None, dof: 'float | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None)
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
TOTALANVI.predict(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, soft: 'bool' = False, batch_size: 'int | None' = None, use_posterior_mean: 'bool' = True, ig_interpretability: 'bool' = False, ig_args: 'dict | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None) -> '(np.ndarray | pd.DataFrame, None | np.ndarray)'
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
TOTALANVI.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
TOTALANVI.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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

### minify_adata

```python
TOTALANVI.minify_adata(self, minified_data_type: 'MinifiedDataType' = 'latent_posterior_parameters', use_latent_qzm_key: 'str' = 'X_latent_qzm', use_latent_qzv_key: 'str' = 'X_latent_qzv') -> 'None'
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

### get_protein_foreground_probability

```python
TOTALANVI.get_protein_foreground_probability(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, transform_batch: 'Sequence[Number | str] | None' = None, protein_list: 'Sequence[str] | None' = None, n_samples: 'int' = 1, batch_size: 'int | None' = None, return_mean: 'bool' = True, return_numpy: 'bool | None' = None, silent: 'bool' = True)
```

```text
Returns the foreground probability for proteins.

This is denoted as :math:`(1 - \pi_{nt})` in the totalVI paper.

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

    - None, then a real observed batch is used
    - int, then batch transform_batch is used
    - List[int], then average over batches in list
protein_list
    Return protein expression for a subset of genes.
    This can save memory when working with large datasets, and few genes are
    of interest.
n_samples
    Number of posterior samples to use for estimation.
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

Returns
-------
- **foreground_probability** - probability foreground for each protein

If `n_samples` > 1 and `return_mean` is False, then the shape is `(samples, cells, genes)`.
Otherwise, the shape is `(cells, genes)`. In this case, the return type is
:class:`~pandas.DataFrame` unless `return_numpy` is True.
```

### posterior_predictive_sample

```python
TOTALANVI.posterior_predictive_sample(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, n_samples: 'int' = 1, batch_size: 'int | None' = None, gene_list: 'Sequence[str] | None' = None, protein_list: 'Sequence[str] | None' = None) -> 'np.ndarray'
```

```text
Generate observation samples from the posterior predictive distribution.

The posterior predictive distribution is written as :math:`p(\hat{x}, \hat{y} \mid x, y)`.

Parameters
----------
adata
    AnnData object with equivalent structure to initial AnnData. If `None`, defaults to the
    AnnData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
n_samples
    Number of required samples for each cell
batch_size
    Minibatch size for data loading into the model. Defaults to `scvi.settings.batch_size`.
gene_list
    Names of genes of interest
protein_list
    Names of proteins of interest

Returns
-------
x_new : :class:`~numpy.ndarray`
    tensor with shape (n_cells, n_genes, n_samples)
```

### get_likelihood_parameters

```python
TOTALANVI.get_likelihood_parameters(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_samples: 'int | None' = 1, give_mean: 'bool | None' = False, batch_size: 'int | None' = None) -> 'dict[str, np.ndarray]'
```

```text
Estimates for the parameters of the likelihood :math:`p(x, y \mid z)`.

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
    Return expected value of parameters or samples
batch_size
    Minibatch size for data loading into the model. Defaults to `scvi.settings.batch_size`.
```

## Other methods

- `convert_legacy_save(dir_path: 'str', output_dir_path: 'str', overwrite: 'bool' = False, prefix: 'str | None' = None, **save_kwargs) -> 'None'`: Converts a legacy saved model (<v0.15.0) to the updated save format.
- `data_registry(self, registry_key: 'str') -> 'np.ndarray | pd.DataFrame'`: Returns the object in AnnData associated with the key in the data registry.
- `deregister_manager(self, adata: 'AnnData | None' = None)`: Deregisters the :class:`~scvi.data.AnnDataManager` instance associated with `adata`.
- `get_aggregated_posterior(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dof: 'float | None' = 3.0) -> 'torch.distributions.Distribution'`: Compute the aggregated posterior over the ``u`` latent representations.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float'`: Compute the evidence lower bound (ELBO) on the data.
- `get_feature_correlation_matrix(self, adata=None, indices=None, n_samples: 'int' = 10, batch_size: 'int' = 64, rna_size_factor: 'int' = 1000, transform_batch: 'Sequence[Number | str] | None' = None, correlation_type: "Literal['spearman', 'pearson']" = 'spearman', log_transform: 'bool' = False, silent: 'bool' = True) -> 'pd.DataFrame'`: Generate gene-gene correlation matrix using scvi uncertainty and expression.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_importance_weights(self, adata: 'AnnData | None', indices: 'list[int] | None', qz: 'db.Distribution', px: 'db.Distribution', zs: 'torch.Tensor', max_cells: 'int' = 1024, truncation: 'bool' = False, n_mc_samples: 'int' = 500, n_mc_samples_per_pass: 'int' = 250, **data_loader_kwargs) -> 'np.ndarray'`: Computes importance weights for the given samples.
- `get_latent_library_size(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, give_mean: 'bool' = True, batch_size: 'int | None' = None) -> 'np.ndarray'`: Returns the latent library size for each cell.
- `get_marginal_ll(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_mc_samples: 'int' = 1000, batch_size: 'int | None' = None, return_mean: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float | Tensor'`: Compute the marginal log-likehood of the data.
- `get_protein_background_mean(self, adata, indices, batch_size)`: Get protein background mean.
- `get_ranked_features(self, adata: 'AnnOrMuData | None' = None, attrs: 'np.ndarray | None' = None) -> 'pd.DataFrame'`: Get the ranked gene list based on highest attributions.
- `get_reconstruction_error(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'dict[str, float]'`: Compute the reconstruction error on the data.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
- `get_var_names(self, legacy_mudata_format=False) -> 'dict'`: Variable names of input data.
- `load_registry(dir_path: 'str', prefix: 'str | None' = None) -> 'dict'`: Return the full registry saved with the model.
- `minify_mudata(self, minified_data_type: 'MinifiedDataType' = 'latent_posterior_parameters', use_latent_qzm_key: 'str' = 'X_latent_qzm', use_latent_qzv_key: 'str' = 'X_latent_qzv') -> 'None'`: Minify the model's :attr:`~scvi.model.base.BaseModelClass.adata`.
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
