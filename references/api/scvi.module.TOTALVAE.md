# scvi.module.TOTALVAE

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.module.TOTALVAE(n_input_genes: int, n_input_proteins: int, n_batch: int = 0, n_labels: int = 0, n_hidden: int = 256, n_latent: int = 20, n_layers_encoder: int = 2, n_layers_decoder: int = 1, n_continuous_cov: int = 0, n_cats_per_cov: collections.abc.Iterable[int] | None = None, dropout_rate_decoder: float = 0.2, dropout_rate_encoder: float = 0.2, gene_dispersion: Literal['gene', 'gene-batch', 'gene-label'] = 'gene', protein_dispersion: Literal['protein', 'protein-batch', 'protein-label'] = 'protein', log_variational: bool = True, gene_likelihood: Literal['zinb', 'nb'] = 'nb', latent_distribution: Literal['normal', 'ln'] = 'normal', protein_batch_mask: dict[str | int, numpy.ndarray] = None, encode_covariates: bool = True, protein_background_prior_mean: numpy.ndarray | None = None, protein_background_prior_scale: numpy.ndarray | None = None, use_size_factor_key: bool = False, use_observed_lib_size: bool = True, extra_payload_autotune: bool = False, library_log_means: numpy.ndarray | None = None, library_log_vars: numpy.ndarray | None = None, n_panel: int | None = None, panel_key: str = 'batch', use_batch_norm: Literal['encoder', 'decoder', 'none', 'both'] = 'both', use_layer_norm: Literal['encoder', 'decoder', 'none', 'both'] = 'none', extra_encoder_kwargs: dict | None = None, extra_decoder_kwargs: dict | None = None)
```

```text
Total variational inference for CITE-seq data.

Implements the totalVI model of :cite:p:`GayosoSteier21`.

Parameters
----------
n_input_genes
    Number of input genes
n_input_proteins
    Number of input proteins
n_batch
    Number of batches
n_labels
    Number of labels
n_hidden
    Number of nodes per hidden layer for encoder and decoder
n_latent
    Dimensionality of the latent space
n_layers
    Number of hidden layers used for encoder and decoder NNs
n_continuous_cov
    Number of continuous covariates
n_cats_per_cov
    Number of categories for each extra categorical covariate
dropout_rate
    Dropout rate for neural networks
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
log_variational
    Log(data+1) prior to encoding for numerical stability. Not normalization.
gene_likelihood
    One of

    * ``'nb'`` - Negative binomial distribution
    * ``'zinb'`` - Zero-inflated negative binomial distribution
latent_distribution
    One of

    * ``'normal'`` - Isotropic normal
    * ``'ln'`` - Logistic normal with normal params N(0, 1)
protein_batch_mask
    Dictionary where each key is a batch code, and value is for each protein, whether it was
    observed or not.
encode_covariates
    Whether to concatenate covariates to expression in encoder
protein_background_prior_mean
    Array of proteins by batches, the prior initialization for the protein background mean
    (log scale)
protein_background_prior_scale
    Array of proteins by batches, the prior initialization for the protein background scale
    (log scale)
use_size_factor_key
    Use size_factor AnnDataField defined by the user as a scaling factor in mean of conditional
    distribution. Takes priority over `use_observed_lib_size`.
use_observed_lib_size
    Use observed library size for RNA as a scaling factor in mean of conditional distribution
extra_payload_autotune
    If ``True``, returns extra matrices in the loss output to be used during autotune
library_log_means
    1 x n_batch array of means of the log library sizes. Parameterizes prior on library size if
    not using observed library size.
library_log_vars
    1 x n_batch array of variances of the log library sizes. Parameterizes prior on library
    size if not using observed library size.
use_batch_norm
    Whether to use batch norm in layers.
use_layer_norm
    Whether to use layer norm in layers.
extra_encoder_kwargs
    Extra keyword arguments passed into :class:`~scvi.nn.EncoderTOTALVI`.
extra_decoder_kwargs
    Extra keyword arguments passed into :class:`~scvi.nn.DecoderTOTALVI`.
```

## Main methods

### train

```python
TOTALVAE.train(self, mode: bool = True) -> Self
```

```text
Set the module in training mode.

This has an effect only on certain modules. See the documentation of
particular modules for details of their behaviors in training/evaluation
mode, i.e., whether they are affected, e.g. :class:`Dropout`, :class:`BatchNorm`,
etc.

Args:
    mode (bool): whether to set training mode (``True``) or evaluation
                 mode (``False``). Default: ``True``.

Returns:
    Module: self
```

## Other methods

- `add_module(self, name: str, module: Optional[ForwardRef('Module')]) -> None`: Add a child module to the current module.
- `apply(self, fn: collections.abc.Callable[['Module'], None]) -> Self`: Apply ``fn`` recursively to every submodule (as returned by ``.children()``) as well as self.
- `bfloat16(self) -> Self`: Casts all floating point parameters and buffers to ``bfloat16`` datatype.
- `buffers(self, recurse: bool = True) -> collections.abc.Iterator[torch.Tensor]`: Return an iterator over module buffers.
- `children(self) -> collections.abc.Iterator['Module']`: Return an iterator over immediate children modules.
- `compile(self, *args, **kwargs) -> None`: Compile this Module's forward using :func:`torch.compile`.
- `cpu(self) -> Self`: Move all model parameters and buffers to the CPU.
- `cuda(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the GPU.
- `double(self) -> Self`: Casts all floating point parameters and buffers to ``double`` datatype.
- `eval(self) -> Self`: Set the module in evaluation mode.
- `extra_repr(self) -> str`: Return the extra representation of the module.
- `float(self) -> Self`: Casts all floating point parameters and buffers to ``float`` datatype.
- `forward(self, tensors, get_inference_input_kwargs: 'dict | None' = None, get_generative_input_kwargs: 'dict | None' = None, inference_kwargs: 'dict | None' = None, generative_kwargs: 'dict | None' = None, loss_kwargs: 'dict | None' = None, compute_loss=True) -> 'tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, LossOutput]'`: Forward pass through the network.
- `generative(self, z: torch.Tensor, library_gene: torch.Tensor, batch_index: torch.Tensor, label: torch.Tensor, cont_covs=None, cat_covs=None, size_factor=None, transform_batch: int | None = None) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]`: Run the generative step.
- `get_buffer(self, target: str) -> torch.Tensor`: Return the buffer given by ``target`` if it exists, otherwise throw an error.
- `get_extra_state(self) -> Any`: Return any extra state to include in the module's state_dict.
- `get_parameter(self, target: str) -> torch.nn.parameter.Parameter`: Return the parameter given by ``target`` if it exists, otherwise throw an error.
- `get_reconstruction_loss(self, x: torch.Tensor, y: torch.Tensor, px_dict: dict[str, torch.Tensor], py_dict: dict[str, torch.Tensor], pro_batch_mask_minibatch: torch.Tensor | None = None, per_batch_efficiency: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]`: Compute reconstruction loss.
- `get_submodule(self, target: str) -> 'Module'`: Return the submodule given by ``target`` if it exists, otherwise throw an error.
- `half(self) -> Self`: Casts all floating point parameters and buffers to ``half`` datatype.
- `inference(self, *args, **kwargs)`: Main inference call site.
- `ipu(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the IPU.
- `load_state_dict(self, state_dict: collections.abc.Mapping[str, typing.Any], strict: bool = True, assign: bool = False)`: Copy parameters and buffers from :attr:`state_dict` into this module and its descendants.
- `loss(self, tensors, inference_outputs, generative_outputs, pro_recons_weight=1.0, kl_weight=1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]`: Returns the reconstruction loss and the Kullback divergences
- `marginal_ll(self, tensors, n_mc_samples, return_mean: bool = True)`: Computes the marginal log likelihood of the data under the model.
- `modules(self, remove_duplicate: bool = True) -> collections.abc.Iterator['Module']`: Return an iterator over all modules in the network.
- `mtia(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the MTIA.
- `named_buffers(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.Tensor]]`: Return an iterator over module buffers, yielding both the name of the buffer as well as the buffer itself.
- `named_children(self) -> collections.abc.Iterator[tuple[str, 'Module']]`: Return an iterator over immediate children modules, yielding both the name of the module as well as the module itself.
- `named_modules(self, memo: set['Module'] | None = None, prefix: str = '', remove_duplicate: bool = True)`: Return an iterator over all modules in the network, yielding both the name of the module as well as the module itself.
- `named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.nn.parameter.Parameter]]`: Return an iterator over module parameters, yielding both the name of the parameter as well as the parameter itself.
- `on_load(self, model: scvi.model.base._base_model.BaseModelClass, **kwargs)`: 
- `parameters(self, recurse: bool = True) -> collections.abc.Iterator[torch.nn.parameter.Parameter]`: Return an iterator over module parameters.
- `register_backward_hook(self, hook: collections.abc.Callable[['Module', tuple[torch.Tensor, ...] | torch.Tensor, tuple[torch.Tensor, ...] | torch.Tensor], tuple[torch.Tensor, ...] | torch.Tensor | None]) -> torch.utils.hooks.RemovableHandle`: Register a backward hook on the module.
- `register_buffer(self, name: str, tensor: torch.Tensor | None, persistent: bool = True) -> None`: Add a buffer to the module.
- `register_forward_hook(self, hook: collections.abc.Callable[[~T, tuple[typing.Any, ...], typing.Any], typing.Any | None] | collections.abc.Callable[[~T, tuple[typing.Any, ...], dict[str, typing.Any], typing.Any], typing.Any | None], *, prepend: bool = False, with_kwargs: bool = False, always_call: bool = False) -> torch.utils.hooks.RemovableHandle`: Register a forward hook on the module.
- `register_forward_pre_hook(self, hook: collections.abc.Callable[[~T, tuple[typing.Any, ...]], typing.Any | None] | collections.abc.Callable[[~T, tuple[typing.Any, ...], dict[str, typing.Any]], tuple[typing.Any, dict[str, typing.Any]] | None], *, prepend: bool = False, with_kwargs: bool = False) -> torch.utils.hooks.RemovableHandle`: Register a forward pre-hook on the module.
- `register_full_backward_hook(self, hook: collections.abc.Callable[['Module', tuple[torch.Tensor, ...] | torch.Tensor, tuple[torch.Tensor, ...] | torch.Tensor], tuple[torch.Tensor, ...] | torch.Tensor | None], prepend: bool = False) -> torch.utils.hooks.RemovableHandle`: Register a backward hook on the module.
- `register_full_backward_pre_hook(self, hook: collections.abc.Callable[['Module', tuple[torch.Tensor, ...] | torch.Tensor], tuple[torch.Tensor, ...] | torch.Tensor | None], prepend: bool = False) -> torch.utils.hooks.RemovableHandle`: Register a backward pre-hook on the module.
- `register_load_state_dict_post_hook(self, hook)`: Register a post-hook to be run after module's :meth:`~nn.Module.load_state_dict` is called.
- `register_load_state_dict_pre_hook(self, hook)`: Register a pre-hook to be run before module's :meth:`~nn.Module.load_state_dict` is called.
- `register_module(self, name: str, module: Optional[ForwardRef('Module')]) -> None`: Alias for :func:`add_module`.
- `register_parameter(self, name: str, param: torch.nn.parameter.Parameter | None) -> None`: Add a parameter to the module.
- `register_state_dict_post_hook(self, hook)`: Register a post-hook for the :meth:`~torch.nn.Module.state_dict` method.
- `register_state_dict_pre_hook(self, hook)`: Register a pre-hook for the :meth:`~torch.nn.Module.state_dict` method.
- `requires_grad_(self, requires_grad: bool = True) -> Self`: Change if autograd should record operations on parameters in this module.
- `sample(self, tensors, n_samples=1)`: Sample from the generative model.
- `set_extra_state(self, state: Any) -> None`: Set extra state contained in the loaded `state_dict`.
- `set_submodule(self, target: str, module: 'Module', strict: bool = False) -> None`: Set the submodule given by ``target`` if it exists, otherwise throw an error.
- `share_memory(self) -> Self`: See :meth:`torch.Tensor.share_memory_`.
- `state_dict(self, *args, destination=None, prefix='', keep_vars=False)`: Return a dictionary containing references to the whole state of the module.
- `to(self, *args, **kwargs)`: Move and/or cast the parameters and buffers.
- `to_empty(self, *, device: str | torch.device | int | None, recurse: bool = True) -> Self`: Move the parameters and buffers to the specified device without copying storage.
- `type(self, dst_type: torch.dtype | str) -> Self`: Casts all parameters and buffers to :attr:`dst_type`.
- `xpu(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the XPU.
- `zero_grad(self, set_to_none: bool = True) -> None`: Reset gradients of all model parameters.
