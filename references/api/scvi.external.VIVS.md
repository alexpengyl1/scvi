# scvi.external.VIVS

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.external.VIVS(adata: 'AnnData', n_hidden: 'int' = 128, n_latent: 'int' = 10, x_likelihood: "Literal['nb', 'zinb', 'poisson']" = 'nb', xy_linear: 'bool' = False, xy_include_batch_in_input: 'bool' = False, x_model: 'BaseModelClass | None' = None, **module_kwargs)
```

```text
VIVS: calibrated identification of feature dependencies in multiomics :cite:p:`BoyeauVIVS24`.

Identifies which genes in ``X`` are conditionally dependent on an external response
``Y`` (e.g. protein expression, niche composition) using a conditional randomization
test (CRT), with a deep generative model of ``X`` as the knockoff sampler.

Parameters
----------
adata
    AnnData object registered via :meth:`~scvi.external.VIVS.setup_anndata`.
n_hidden
    Number of hidden units in the generative VAE (ignored if ``x_model`` is given).
n_latent
    Latent dimensionality of the generative VAE (ignored if ``x_model`` is given).
x_likelihood
    Gene-expression likelihood for the generative VAE: ``"nb"``, ``"zinb"``, or ``"poisson"``
    (ignored if ``x_model`` is given).
xy_linear
    If ``True``, the importance-score net is a linear model instead of an MLP.
xy_include_batch_in_input
    Whether to concatenate one-hot batch to the importance-score net's input.
x_model
    An already-trained :class:`~scvi.model.SCVI` or :class:`~scvi.external.SCVIVA`
    instance (or any model whose ``.module`` is a :class:`~scvi.module.VAE` or
    subclass), registered on data compatible with ``adata``. When given, its trained
    module is reused (frozen) as the knockoff sampler, and VIVS's own generative
    training phase is skipped entirely. Models with a fundamentally different module
    API (e.g. :class:`~scvi.model.DestVI`, :class:`~scvi.external.RESOLVI`,
    :class:`~scvi.external.GIMVI`) are not supported here.
**module_kwargs
    Additional keyword arguments passed to ``VIVSModule``.
```

## Main methods

### setup_anndata

```python
VIVS.setup_anndata(adata: 'AnnData', y_obsm_key: 'str', layer: 'str | None' = None, batch_key: 'str | None' = None, **kwargs)
```

```text
Sets up the :class:`~anndata.AnnData` object for this model.

A mapping will be created between data fields used by this model to their respective locations in
adata. None of the data in adata are modified. Only adds fields to adata.

Parameters
----------
adata
    AnnData object. Rows represent cells, columns represent features.
y_obsm_key
    Key in ``adata.obsm`` for the response(s) ``Y`` whose conditional dependence on
    gene expression ``X`` is being tested (e.g. protein expression, niche composition).
layer
    if not `None`, uses this as the key in `adata.layers` for raw count data.
batch_key
    key in `adata.obs` for batch information. Categories will automatically be converted into
    integer categories and saved to `adata.obs['_scvi_batch']`. If `None`, assigns the same batch
    to all the data.
```

### train

```python
VIVS.train(self, max_epochs: 'int | None' = None, x_max_epochs: 'int | None' = None, xy_max_epochs: 'int | None' = None, train_size: 'float' = 0.9, validation_size: 'float | None' = None, batch_size: 'int' = 128, early_stopping: 'bool' = False, **kwargs)
```

```text
Train VIVS in two sequential phases.

Phase 1 fits the generative VAE over ``X`` (skipped entirely if a pretrained
``x_model`` was supplied at construction). Phase 2 freezes it and fits the
importance-score net for ``Y|X``. This order is required for CRT validity: the
knockoff sampler must not be contaminated by information about ``Y``.
```

### get_latent_representation

```python
VIVS.get_latent_representation(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, give_mean: 'bool' = True, mc_samples: 'int' = 5000, batch_size: 'int | None' = None, return_dist: 'bool' = False, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, **data_loader_kwargs) -> 'npt.NDArray | tuple[npt.NDArray, npt.NDArray]'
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
VIVS.get_normalized_expression(self, *args, **kwargs)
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
VIVS.differential_abundance(self, adata: 'AnnOrMuData | None' = None, adata_sub: 'AnnOrMuData | None' = None, sample_key: 'str | None' = None, batch_size: 'int' = 128, num_cells_posterior: 'int | None' = None, dof: 'float | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None)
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
VIVS.save(self, dir_path: 'str', prefix: 'str | None' = None, overwrite: 'bool' = False, save_anndata: 'bool' = False, save_kwargs: 'dict | None' = None, legacy_mudata_format: 'bool' = False, datamodule: 'LightningDataModule | None' = None, **anndata_write_kwargs)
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
VIVS.load(dir_path: 'str', adata: 'AnnOrMuData | None' = None, accelerator: 'str' = 'auto', device: 'int | str' = 'auto', prefix: 'str | None' = None, backup_url: 'str | None' = None, datamodule: 'LightningDataModule | None' = None, allowed_classes_names_list: 'list[str] | None' = None)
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
- `get_aggregated_posterior(self, adata: 'AnnOrMuData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dof: 'float | None' = 3.0) -> 'torch.distributions.Distribution'`: Compute the aggregated posterior over the ``u`` latent representations.
- `get_anndata_manager(self, adata: 'AnnOrMuData', required: 'bool' = False) -> 'AnnDataManager | None'`: Retrieves the :class:`~scvi.data.AnnDataManager` for a given AnnData object.
- `get_cell_scores(self, gene_ids: 'list[int]', response_ids: 'list[int] | None' = None, adata: 'AnnData | None' = None, indices=None, batch_size: 'int | None' = None, n_mc_samples: 'int | None' = None) -> 'dict'`: Per-cell (unsummed) importance scores for a specific set of genes.
- `get_elbo(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float'`: Compute the evidence lower bound (ELBO) on the data.
- `get_from_registry(self, adata: 'AnnOrMuData', registry_key: 'str') -> 'np.ndarray'`: Returns the object in AnnData associated with the key in the data registry.
- `get_gene_correlations(self, adata: 'AnnData | None' = None, indices=None, batch_size: 'int' = 128) -> 'np.ndarray'`: Gene-by-gene correlation matrix of the decoder's normalized expression scale.
- `get_gene_groupings(self, adata: 'AnnData | None' = None, method: 'str' = 'complete', return_z=False, n_clusters_list: 'list[int] | None' = None)`: Hierarchically cluster genes by their decoder-scale correlation.
- `get_hier_importance(self, n_clusters_list: 'list[int]', adata: 'AnnData | None' = None, indices=None, batch_size: 'int' = 128, gene_groupings: 'list[np.ndarray] | None' = None, gene_order=None, clustering_method: 'str' = 'complete', use_vmap: "Literal['auto', True, False]" = 'auto', n_mc_samples: 'int' = 500, silent: 'bool' = False) -> 'xr.Dataset'`: Hierarchical CRT: gene importance at multiple gene-group resolutions.
- `get_importance(self, adata: 'AnnData | None' = None, indices=None, batch_size: 'int' = 128, n_mc_samples: 'int' = 500, use_vmap: "Literal['auto', True, False]" = 'auto') -> 'dict'`: Conditional-randomization-test importance of each gene for each response.
- `get_marginal_ll(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, n_mc_samples: 'int' = 1000, batch_size: 'int | None' = None, return_mean: 'bool' = True, dataloader: 'Iterator[dict[str, Tensor | None]]' = None, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'float | Tensor'`: Compute the marginal log-likehood of the data.
- `get_reconstruction_error(self, adata: 'AnnData | None' = None, indices: 'Sequence[int] | None' = None, batch_size: 'int | None' = None, dataloader: 'Iterator[dict[str, Tensor | None]] | None' = None, return_mean: 'bool' = True, data_loader_kwargs: 'dict | None' = None, **kwargs) -> 'dict[str, float]'`: Compute the reconstruction error on the data.
- `get_setup_arg(self, setup_arg: 'str') -> 'attrdict'`: Returns the string provided to setup of a specific setup_arg.
- `get_state_registry(self, registry_key: 'str') -> 'attrdict'`: Returns the state registry for the AnnDataField registered with this instance.
- `get_var_names(self, legacy_mudata_format=False) -> 'dict'`: Variable names of input data.
- `load_registry(dir_path: 'str', prefix: 'str | None' = None) -> 'dict'`: Return the full registry saved with the model.
- `predict_t(self, adata: 'AnnData | None' = None, indices=None, batch_size: 'int' = 128) -> 'np.ndarray'`: Raw per-cell importance-score-net predictions (no CRT knockoff perturbation).
- `register_manager(adata_manager: 'AnnDataManager')`: Registers an :class:`~scvi.data.AnnDataManager` instance with this model class.
- `setup_annbatch(collection_path: 'str | None' = None, paths: 'list[str] | None' = None, batch_key: 'str | None' = None, labels_key: 'str | None' = None, sample_key: 'str | None' = None, unlabeled_category: 'str' = 'Unknown', layer: 'str | None' = None, categorical_covariate_keys: 'list[str] | None' = None, continuous_covariate_keys: 'list[str] | None' = None, rebuild: 'bool' = True, batch_size: 'int' = 4096, chunk_size: 'int' = 256, preload_nchunks: 'int' = 32, preload_to_gpu: 'bool' = True, dataset_size: 'int | str' = '20GB', shuffle: 'bool' = False, var_subset: 'list[str] | None' = None, merge: "Literal['same', 'unique', 'first', 'only'] | None" = None, adatas: 'list[AnnData] | None' = None, use_class_sampler: 'bool' = False, class_sampler_key: 'str | None' = None, class_weights=None)`: Set up a model from on-disk AnnData files via the annbatch streaming loader.
- `to_device(self, device: 'str | int | torch.device')`: Move the model to the device.
- `transfer_fields(self, adata: 'AnnOrMuData', **kwargs) -> 'AnnData'`: Transfer fields from a model to an AnnData object.
- `update_setup_method_args(self, setup_method_args: 'dict')`: Update setup method args.
- `view_anndata_setup(self, adata: 'AnnOrMuData | None' = None, hide_state_registries: 'bool' = False) -> 'None'`: Print summary of the setup for the initial AnnData or a given AnnData object.
- `view_registry(self, hide_state_registries: 'bool' = False) -> 'None'`: Prints summary of the registry.
- `view_setup_args(dir_path: 'str', prefix: 'str | None' = None) -> 'None'`: Print args used to setup a saved model.
- `view_setup_method_args(self) -> 'None'`: Prints setup kwargs used to produce a given registry.
