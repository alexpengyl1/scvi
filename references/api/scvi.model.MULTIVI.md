# scvi.model.MULTIVI

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.model.MULTIVI(adata: 'AnnOrMuData', n_genes: 'int | None' = None, n_regions: 'int | None' = None, modality_weights: "Literal['equal', 'cell', 'universal']" = 'equal', modality_penalty: "Literal['Jeffreys', 'MMD', 'None']" = 'Jeffreys', n_hidden: 'int | None' = None, n_latent: 'int | None' = None, n_layers_encoder: 'int' = 2, n_layers_decoder: 'int' = 2, dropout_rate: 'float' = 0.1, region_factors: 'bool' = True, gene_likelihood: "Literal['zinb', 'nb', 'poisson']" = 'zinb', dispersion: "Literal['gene', 'gene-batch', 'gene-label', 'gene-cell']" = 'gene', use_batch_norm: "Literal['encoder', 'decoder', 'none', 'both']" = 'none', use_layer_norm: "Literal['encoder', 'decoder', 'none', 'both']" = 'both', latent_distribution: "Literal['normal', 'ln']" = 'normal', deeply_inject_covariates: 'bool' = False, encode_covariates: 'bool' = False, fully_paired: 'bool' = False, protein_dispersion: "Literal['protein', 'protein-batch', 'protein-label']" = 'protein', **model_kwargs)
```

```text
Integration of multi-modal and single-modality data :cite:p:`AshuachGabitto21`.

MultiVI is used to integrate multiomic datasets with single-modality (expression
or accessibility) datasets.

Parameters
----------
adata
    MuData object that has been registered via :meth:`~scvi.model.MULTIVI.setup_mudata`.
n_genes
    The number of gene expression features (genes).
n_regions
    The number of accessibility features (genomic regions).
modality_weights
    Weighting scheme across modalities. One of the following:
    * ``"equal"``: Equal weight in each modality
    * ``"universal"``: Learn weights across modalities w_m.
    * ``"cell"``: Learn weights across modalities and cells. w_{m,c}
modality_penalty
    Training Penalty across modalities. One of the following:
    * ``"Jeffreys"``: Jeffreys penalty to align modalities
    * ``"MMD"``: MMD penalty to align modalities
    * ``"None"``: No penalty
n_hidden
    Number of nodes per hidden layer. If `None`, defaults to square root
    of number of regions.
n_latent
    Dimensionality of the latent space. If `None`, defaults to square root
    of `n_hidden`.
n_layers_encoder
    Number of hidden layers used for encoder NNs.
n_layers_decoder
    Number of hidden layers used for decoder NNs.
dropout_rate
    Dropout rate for neural networks.
model_depth
    Model sequencing depth / library size.
region_factors
    Include region-specific factors in the model.
gene_dispersion
    One of the following
    * ``'gene'`` - genes_dispersion parameter of NB is constant per gene across cells
    * ``'gene-batch'`` - genes_dispersion can differ between different batches
    * ``'gene-label'`` - genes_dispersion can differ between different labels
protein_dispersion
    One of the following
    * ``'protein'`` - protein_dispersion parameter is constant per protein across cells
    * ``'protein-batch'`` - protein_dispersion can differ between different batches NOT TESTED
    * ``'protein-label'`` - protein_dispersion can differ between different labels NOT TESTED
latent_distribution
    One of
    * ``'normal'`` - Normal distribution
    * ``'ln'`` - Logistic normal distribution (Normal(0, I) transformed by softmax)
deeply_inject_covariates
    Whether to deeply inject covariates into all layers of the decoder. If False,
    covariates will only be included in the input layer.
fully_paired
    allows the simplification of the model if the data is fully paired. Currently ignored.
**model_kwargs
    Keyword args for :class:`~scvi.module.MULTIVAE`

Examples
--------
>>> adata_rna = anndata.read_h5ad(path_to_rna_anndata)
>>> adata_atac = scvi.data.read_10x_atac(path_to_atac_anndata)
>>> adata_protein = anndata.read_h5ad(path_to_protein_anndata)
>>> mdata = MuData({"rna": adata_rna, "protein": adata_protein, "atac": adata_atac})
>>> scvi.model.MULTIVI.setup_mudata(mdata, batch_key="batch",
>>> modalities={"rna_layer": "rna", "protein_layer": "protein", "batch_key": "rna",
>>>             "atac_layer": "atac"})
>>> vae = scvi.model.MULTIVI(mdata)
>>> vae.train()

Notes (for using setup_anndata)
---------------------------------
As of SCVI-Tools v1.4 there is no longer support for setup_anndata for multivi.
Please use setup_mudata instead.
```

## Main methods

### setup_anndata

```python
MULTIVI.setup_anndata(adata: 'AnnData', layer: 'str | None' = None, batch_key: 'str | None' = None, size_factor_key: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, protein_expression_obsm_key: 'str | None' = None, protein_names_uns_key: 'str | None' = None, **kwargs)
```

```text
Not supported: MULTIVI requires MuData, use :meth:`~scvi.model.MULTIVI.setup_mudata`.

AnnData input was deprecated in scvi-tools 1.4. This method used to warn and do nothing;
it now raises.

Parameters
----------
adata
    AnnData object. Rows represent cells, columns represent features.
layer
    if not `None`, uses this as the key in `adata.layers` for raw count data.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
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
protein_expression_obsm_key
    key in `adata.obsm` for protein expression data.
protein_names_uns_key
    key in `adata.uns` for protein names. If None, will use the column names of
    `adata.obsm[protein_expression_obsm_key]` if it is a DataFrame, else will assign
    sequential names to proteins.

Raises
------
NotImplementedError
    Always.
```

### setup_mudata

```python
MULTIVI.setup_mudata(mdata: 'MuData', rna_layer: 'str | None' = None, atac_layer: 'str | None' = None, protein_layer: 'str | None' = None, batch_key: 'str | None' = None, size_factor_key: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, idx_layer: 'str | None' = None, modalities: 'dict[str, str] | None' = None, **kwargs)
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
atac_layer
    ATAC layer key. If `None`, will use `.X` of specified modality key.
protein_layer
    Protein layer key. If `None`, will use `.X` of specified modality key.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
size_factor_key
    Key in `mdata.obsm` for size factors. The first column corresponds to RNA size factors,
    the second to ATAC size factors.
    The second column need to be normalized and between 0 and 1.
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
idx_layer
    if not `None`, A vector string represents the different modalities 
modalities
    Dictionary mapping parameters to modalities.

Examples
--------
>>> mdata = muon.read_10x_h5("filtered_feature_bc_matrix.h5")
>>> scvi.model.MULTIVI.setup_mudata(
        mdata, modalities={"rna_layer": "rna", "protein_layer": "atac"}
    )
>>> vae = scvi.model.MULTIVI(mdata)
```

### train

```python
MULTIVI.train(self, max_epochs: 'int' = 500, lr: 'float' = 0.0001, accelerator: 'str' = 'auto', devices: 'int | list[int] | str' = 'auto', train_size: 'float | None' = None, validation_size: 'float | None' = None, shuffle_set_split: 'bool' = True, batch_size: 'int' = 128, weight_decay: 'float' = 0.001, eps: 'float' = 1e-08, early_stopping: 'bool' = True, check_val_every_n_epoch: 'int | None' = None, n_steps_kl_warmup: 'int | None' = None, n_epochs_kl_warmup: 'int | None' = 50, adversarial_mixing: 'bool' = True, datasplitter_kwargs: 'dict | None' = None, plan_kwargs: 'dict | None' = None, **kwargs)
```

```text
Trains the model using amortized variational inference.

Parameters
----------
max_epochs
    Number of passes through the dataset.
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
    Size of training set in the range [0.0, 1.0].
validation_size
    Size of the test set. If `None`, defaults to 1 - `train_size`. If
    `train_size + validation_size < 1`, the remaining cells belong to a test set.
shuffle_set_split
    Whether to shuffle indices before splitting. If `False`, the val, train, and test set
    are split in the sequential order of the data according to `validation_size` and
    `train_size` percentages.
batch_size
    Minibatch size to use during training.
weight_decay
    weight decay regularization term for optimization
eps
    Optimizer eps
early_stopping
    Whether to perform early stopping with respect to the validation set.
check_val_every_n_epoch
    Check val every n train epochs. By default, val is not checked, unless `early_stopping`
    is `True`. If so, val is checked every epoch.
n_steps_kl_warmup
    Number of training steps (minibatches) to scale weight on KL divergences from 0 to 1.
    Only activated when `n_epochs_kl_warmup` is set to None. If `None`, defaults
    to `floor(0.75 * adata.n_obs)`.
n_epochs_kl_warmup
    Number of epochs to scale weight on KL divergences from 0 to 1.
    Overrides `n_steps_kl_warmup` when both are not `None`.
adversarial_mixing
    Whether to use adversarial training to penalize the model for umbalanced mixing of
    modalities.
datasplitter_kwargs
    Additional keyword arguments passed into :class:`~scvi.dataloaders.DataSplitter`.
plan_kwargs
    Keyword args for :class:`~scvi.train.TrainingPlan`. Keyword arguments passed to
    `train()` will overwrite values present in `plan_kwargs`, when appropriate.
**kwargs
    Other keyword args for :class:`~scvi.train.Trainer`.
```

### prepare_query_anndata

```python
MULTIVI.prepare_query_anndata(adata: 'AnnData', reference_model: 'str | BaseModelClass', return_reference_var_names: 'bool' = False, inplace: 'bool' = True) -> 'AnnData | pd.Index | None'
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
MULTIVI.load_query_data(adata: 'AnnOrMuData' = None, reference_model: 'str | BaseModelClass' = None, registry: 'dict' = None, inplace_subset_query_vars: 'bool' = False, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', unfrozen: 'bool' = False, freeze_dropout: 'bool' = False, freeze_expression: 'bool' = True, freeze_decoder_first_layer: 'bool' = True, freeze_batchnorm_encoder: 'bool' = True, freeze_batchnorm_decoder: 'bool' = False, freeze_classifier: 'bool' = True, transfer_batch: 'bool' = True, datamodule: 'LightningDataModule | None' = None)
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
MULTIVI.get_latent_representation(self, adata: 'AnnOrMuData | None' = None, modality: "Literal['joint', 'expression', 'accessibility']" = 'joint', indices: 'Sequence[int] | None' = None, give_mean: 'bool' = True, batch_size: 'int | None' = None, return_dist: 'bool' = False, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None) -> 'np.ndarray'
```

```text
Return the latent representation for each cell.

Parameters
----------
adata
    AnnOrMuData object with equivalent structure to initial AnnData. If `None`, defaults
    to the AnnOrMuData object used to initialize the model.
modality
    Return modality specific or joint latent representation.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
give_mean
    Give mean of distribution or sample from it.
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
return_dist
    If ``True``, returns the mean and variance of the latent distribution. Otherwise,
    returns the mean of the latent distribution.
dataloader
    An iterator over minibatches of data on which to compute the representation. If
    ``None``, a dataloader is created from ``adata``.

Returns
-------
latent_representation : numpy.ndarray
    Low-dimensional representation for each cell
```

### get_normalized_expression

```python
MULTIVI.get_normalized_expression(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, n_samples_overall: 'int | None' = None, transform_batch: 'Sequence[Number | str] | None' = None, gene_list: 'Sequence[str] | None' = None, use_z_mean: 'bool' = True, n_samples: 'int' = 1, batch_size: 'int | None' = None, return_mean: 'bool' = False, return_numpy: 'bool' = False, silent: 'bool' = True) -> 'np.ndarray | pd.DataFrame'
```

```text
Returns the normalized (decoded) gene expression.

This is denoted as :math:`\rho_n` in the scVI paper.

Parameters
----------
adata
    AnnOrMuData object with equivalent structure to initial AnnData. If `None`, defaults
    to the AnnOrMuData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
n_samples_overall
    Number of observations to sample from ``indices`` if ``indices`` is provided.
transform_batch
    Batch to condition on.
    If transform_batch is:

    - None, then real observed batch is used.
    - int, then batch transform_batch is used.
gene_list
    Return frequencies of expression for a subset of genes.
    This can save memory when working with large datasets and few genes are
    of interest.
use_z_mean
    If True, use the mean of the latent distribution, otherwise sample from it
n_samples
    Number of posterior samples to use for estimation.
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
return_mean
    Whether to return the mean of the samples.
return_numpy
    Return a numpy array instead of a pandas DataFrame.
silent
    If True, disables the progress bar. Default: False.

Returns
-------
If `n_samples` > 1 and `return_mean` is False, then the shape is `(samples, cells, genes)`.
Otherwise, shape is `(cells, genes)`. In this case, return type is
:class:`~pandas.DataFrame` unless `return_numpy` is True.
```

### differential_expression

```python
MULTIVI.differential_expression(self, adata: 'AnnData | None' = None, groupby: 'str | None' = None, group1: 'Iterable[str] | None' = None, group2: 'str | None' = None, idx1: 'Sequence[int] | Sequence[bool] | None' = None, idx2: 'Sequence[int] | Sequence[bool] | None' = None, mode: "Literal['vanilla', 'change']" = 'change', delta: 'float' = 0.25, batch_size: 'int | None' = None, all_stats: 'bool' = True, batch_correction: 'bool' = False, batchid1: 'Iterable[str] | None' = None, batchid2: 'Iterable[str] | None' = None, fdr_target: 'float' = 0.05, silent: 'bool' = False, pseudocounts: 'float | None' = 1e-06, **kwargs) -> 'pd.DataFrame'
```

```text
A unified method for differential expression analysis.

Implements `"vanilla"` DE :cite:p:`Lopez18` and `"change"` mode DE :cite:p:`Boyeau19`.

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
MULTIVI.differential_abundance(self, adata: 'AnnOrMuData | None' = None, adata_sub: 'AnnOrMuData | None' = None, sample_key: 'str | None' = None, batch_size: 'int' = 128, num_cells_posterior: 'int | None' = None, dof: 'float | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None)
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
MULTIVI.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
MULTIVI.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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
MULTIVI.minify_adata(self, minified_data_type: 'MinifiedDataType' = 'latent_posterior_parameters', use_latent_qzm_key: 'str' = 'X_latent_qzm', use_latent_qzv_key: 'str' = 'X_latent_qzv') -> 'None'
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

### differential_accessibility

```python
MULTIVI.differential_accessibility(self, adata: 'AnnData | None' = None, groupby: 'str | None' = None, group1: 'Iterable[str] | None' = None, group2: 'str | None' = None, idx1: 'Sequence[int] | Sequence[bool] | None' = None, idx2: 'Sequence[int] | Sequence[bool] | None' = None, mode: "Literal['vanilla', 'change']" = 'change', delta: 'float' = 0.05, batch_size: 'int | None' = None, all_stats: 'bool' = True, batch_correction: 'bool' = False, batchid1: 'Iterable[str] | None' = None, batchid2: 'Iterable[str] | None' = None, fdr_target: 'float' = 0.05, silent: 'bool' = False, pseudocounts: 'float | None' = 1e-06, **kwargs) -> 'pd.DataFrame'
```

```text
A unified method for differential accessibility analysis.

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
pseudocounts
    pseudocount offset used for the mode `change`.
    When None, observations from non-expressed genes are used to estimate its value.
**kwargs
    Keyword args for :meth:`scvi.model.base.DifferentialComputation.get_bayes_factors`

Returns
-------
Differential accessibility DataFrame with the following columns:

prob_da
    the probability of the region being differentially accessible
is_da_fdr
    whether the region passes a multiple hypothesis correction procedure with the
    target_fdr threshold
bayes_factor
    Bayes Factor indicating the level of significance of the analysis
effect_size
    the effect size, computed as (accessibility in population 2) - (accessibility in
    population 1)
emp_effect
    the empirical effect, based on observed detection rates instead of the estimated
    accessibility scores from the PeakVI model
est_prob1
    the estimated probability of accessibility in population 1
est_prob2
    the estimated probability of accessibility in population 2
emp_prob1
    the empirical (observed) probability of accessibility in population 1
emp_prob2
    the empirical (observed) probability of accessibility in population 2
```

### get_normalized_accessibility

```python
MULTIVI.get_normalized_accessibility(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int]' = None, n_samples_overall: 'int | None' = None, region_list: 'Sequence[str] | None' = None, transform_batch: 'str | int | None' = None, use_z_mean: 'bool' = True, threshold: 'float | None' = None, normalize_cells: 'bool' = False, normalize_regions: 'bool' = False, batch_size: 'int' = 128, return_numpy: 'bool' = False) -> 'np.ndarray | csr_matrix | pd.DataFrame'
```

```text
Impute the full accessibility matrix.

Returns a matrix of accessibility probabilities for each cell and genomic region in the
input (for return matrix A, A[i,j] is the probability that region j is accessible in cell
i).

Parameters
----------
adata
    AnnOrMuData object that has been registered with scvi. If `None`, defaults to the
    AnnOrMuData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
n_samples_overall
    Number of samples to return in total
region_list
    Regions to use. if `None`, all regions are used.
transform_batch
    Batch to condition on.
    If transform_batch is:

    - None, then real observed batch is used
    - int, then batch transform_batch is used
use_z_mean
    If True (default), use the distribution mean. Otherwise, sample from the distribution.
threshold
    If provided, values below the threshold are replaced with 0 and a sparse matrix
    is returned instead. This is recommended for very large matrices. Must be between 0 and
    1.
normalize_cells
    Whether to reintroduce library size factors to scale the normalized probabilities.
    This makes the estimates closer to the input, but removes the library size correction.
    False by default.
normalize_regions
    Whether to reintroduce region factors to scale the normalized probabilities. This makes
    the estimates closer to the input, but removes the region-level bias correction. False
    by default.
batch_size
    Minibatch size for data loading into model
```

### get_protein_foreground_probability

```python
MULTIVI.get_protein_foreground_probability(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, transform_batch: 'Sequence[Number | str] | None' = None, protein_list: 'Sequence[str] | None' = None, n_samples: 'int' = 1, batch_size: 'int | None' = None, use_z_mean: 'bool' = True, return_mean: 'bool' = True, return_numpy: 'bool | None' = None, silent: 'bool' = True)
```

```text
Returns the foreground probability for proteins.

This is denoted as :math:`(1 - \pi_{nt})` in the totalVI paper.

Parameters
----------
adata
    AnnOrMuData object with equivalent structure to initial AnnData. If ``None``, defaults
    to the AnnOrMuData object used to initialize the model.
indices
    Indices of cells in adata to use. If `None`, all cells are used.
transform_batch
    Batch to condition on.
    If transform_batch is:

    * ``None`` - real observed batch is used
    * ``int`` - batch transform_batch is used
    * ``List[int]`` - average over batches in list
protein_list
    Return protein expression for a subset of genes.
    This can save memory when working with large datasets and few genes are
    of interest.
n_samples
    Number of posterior samples to use for estimation.
batch_size
    Minibatch size for data loading into model. Defaults to `scvi.settings.batch_size`.
return_mean
    Whether to return the mean of the samples.
return_numpy
    Return a :class:`~numpy.ndarray` instead of a :class:`~pandas.DataFrame`. DataFrame
    includes gene names as columns. If either ``n_samples=1`` or ``return_mean=True``,
    defaults to ``False``. Otherwise, it defaults to `True`.
silent
    If True, disables the progress bar. Default: False.

Returns
-------
- **foreground_probability** - probability foreground for each protein

If `n_samples` > 1 and `return_mean` is False, then the shape is `(samples, cells, genes)`.
Otherwise, shape is `(cells, genes)`. In this case, return type is
:class:`~pandas.DataFrame` unless `return_numpy` is True.
```

## Other methods

- `convert_legacy_save(dir_path: 'str', output_dir_path: 'str', overwrite: 'bool' = False, prefix: 'str | None' = None, **save_kwargs) -> 'None'`: Converts a legacy saved model (<v0.15.0) to the updated save format.
- `data_registry(self, registry_key: 'str') -> 'np.ndarray | pd.DataFrame'`: Returns the object in AnnData associated with the key in the data registry.
- `deregister_manager(self, adata: 'AnnData | None' = None)`: Deregisters the :class:`~scvi.data.AnnDataManager` instance associated with `adata`.
- `get_aggregated_posterior(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dof: 'float | None' = 3.0) -> 'torch.distributions.Distribution'`: Compute the aggregated posterior over the ``u`` latent representations.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float'`: Compute the evidence lower bound (ELBO) on the data.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_library_size_factors(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int]' = None, batch_size: 'int' = 128) -> 'dict[str, np.ndarray]'`: Return library size factors.
- `get_marginal_ll(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_mc_samples: 'int' = 1000, batch_size: 'int | None' = None, return_mean: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float | Tensor'`: Compute the marginal log-likehood of the data.
- `get_reconstruction_error(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'dict[str, float]'`: Compute the reconstruction error on the data.
- `get_region_factors(self) -> 'np.ndarray'`: Return region-specific factors.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
- `get_var_names(self, legacy_mudata_format=False) -> 'dict'`: Variable names of input data.
- `load_registry(dir_path: 'str', prefix: 'str | None' = None) -> 'dict'`: Return the full registry saved with the model.
- `minify_mudata(self, minified_data_type: 'MinifiedDataType' = 'latent_posterior_parameters', use_latent_qzm_key: 'str' = 'X_latent_qzm', use_latent_qzv_key: 'str' = 'X_latent_qzv') -> 'None'`: Minify the model's :attr:`~scvi.model.base.BaseModelClass.adata`.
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
