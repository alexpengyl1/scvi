# scvi.module.VAE

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.module.VAE(n_input: 'int', n_batch: 'int' = 0, n_labels: 'int' = 0, n_hidden: 'int' = 128, n_latent: 'int' = 10, n_layers: 'int' = 1, n_continuous_cov: 'int' = 0, n_cats_per_cov: 'list[int] | None' = None, dropout_rate: 'float' = 0.1, dispersion: "Literal['gene', 'gene-batch', 'gene-label', 'gene-cell']" = 'gene', log_variational: 'bool' = True, gene_likelihood: "Literal['zinb', 'nb', 'poisson', 'normal']" = 'zinb', latent_distribution: "Literal['normal', 'ln']" = 'normal', encode_covariates: 'bool' = False, deeply_inject_covariates: 'bool' = True, batch_representation: "Literal['one-hot', 'embedding']" = 'one-hot', use_batch_norm: "Literal['encoder', 'decoder', 'none', 'both']" = 'both', use_layer_norm: "Literal['encoder', 'decoder', 'none', 'both']" = 'none', use_size_factor_key: 'bool' = False, use_observed_lib_size: 'bool' = True, extra_payload_autotune: 'bool' = False, library_log_means: 'np.ndarray | None' = None, library_log_vars: 'np.ndarray | None' = None, var_activation: 'Callable[[torch.Tensor], torch.Tensor]' = None, extra_encoder_kwargs: 'dict | None' = None, extra_decoder_kwargs: 'dict | None' = None, batch_embedding_kwargs: 'dict | None' = None)
```

```text
Variational auto-encoder :cite:p:`Lopez18`.

Parameters
----------
n_input
    Number of input features.
n_batch
    Number of batches. If ``0``, no batch correction is performed.
n_labels
    Number of labels.
n_hidden
    Number of nodes per hidden layer. Passed into :class:`~scvi.nn.Encoder` and
    :class:`~scvi.nn.DecoderSCVI`.
n_latent
    Dimensionality of the latent space.
n_layers
    Number of hidden layers. Passed into :class:`~scvi.nn.Encoder` and
    :class:`~scvi.nn.DecoderSCVI`.
n_continuous_cov
    Number of continuous covariates.
n_cats_per_cov
    A list of integers containing the number of categories for each categorical covariate.
dropout_rate
    Dropout rate. Passed into :class:`~scvi.nn.Encoder` but not :class:`~scvi.nn.DecoderSCVI`.
dispersion
    Flexibility of the dispersion parameter when ``gene_likelihood`` is either ``"nb"`` or
    ``"zinb"``. One of the following:

    * ``"gene"``: parameter is constant per gene across cells.
    * ``"gene-batch"``: parameter is constant per gene per batch.
    * ``"gene-label"``: parameter is constant per gene per label.
    * ``"gene-cell"``: parameter is constant per gene per cell.
log_variational
    If ``True``, use :func:`~torch.log1p` on input data before encoding for numerical stability
    (not normalization).
gene_likelihood
    Distribution to use for reconstruction in the generative process. One of the following:

    * ``"nb"``: :class:`~scvi.distributions.NegativeBinomial`.
    * ``"zinb"``: :class:`~scvi.distributions.ZeroInflatedNegativeBinomial`.
    * ``"poisson"``: :class:`~scvi.distributions.Poisson`.
    * ``"normal"``: :class:`~torch.distributions.normal.Normal`.
latent_distribution
    Distribution to use for the latent space. One of the following:

    * ``"normal"``: isotropic normal.
    * ``"ln"``: logistic normal with normal params N(0, 1).
encode_covariates
    If ``True``, covariates are concatenated to gene expression prior to passing through
    the encoder(s). Else, only the gene expression is used.
deeply_inject_covariates
    If ``True`` and ``n_layers > 1``, covariates are concatenated to the outputs of hidden
    layers in the encoder(s) (if ``encoder_covariates`` is ``True``) and the decoder prior to
    passing through the next layer.
batch_representation
    Method for encoding batch information. One of the following:

    * ``"one-hot"``: represent batches with one-hot encodings.
    * ``"embedding"``: represent batches with continuously-valued embeddings using
      :class:`~scvi.nn.Embedding`.

    Note that batch representations are only passed into the encoder(s) if
    ``encode_covariates`` is ``True``.
use_batch_norm
    Specifies where to use :class:`~torch.nn.BatchNorm1d` in the model. One of the following:

    * ``"none"``: don't use batch norm in either encoder(s) or decoder.
    * ``"encoder"``: use batch norm only in the encoder(s).
    * ``"decoder"``: use batch norm only in the decoder.
    * ``"both"``: use batch norm in both encoder(s) and decoder.

    Note: if ``use_layer_norm`` is also specified, both will be applied (first
    :class:`~torch.nn.BatchNorm1d`, then :class:`~torch.nn.LayerNorm`).
use_layer_norm
    Specifies where to use :class:`~torch.nn.LayerNorm` in the model. One of the following:

    * ``"none"``: don't use layer norm in either encoder(s) or decoder.
    * ``"encoder"``: use layer norm only in the encoder(s).
    * ``"decoder"``: use layer norm only in the decoder.
    * ``"both"``: use layer norm in both encoder(s) and decoder.

    Note: if ``use_batch_norm`` is also specified, both will be applied (first
    :class:`~torch.nn.BatchNorm1d`, then :class:`~torch.nn.LayerNorm`).
use_size_factor_key
    If ``True``, use the :attr:`~anndata.AnnData.obs` column as defined by the
    ``size_factor_key`` parameter in the model's ``setup_anndata`` method as the scaling
    factor in the mean of the conditional distribution. Takes priority over
    ``use_observed_lib_size``.
use_observed_lib_size
    If ``True``, use the observed library size for RNA as the scaling factor in the mean of the
    conditional distribution.
extra_payload_autotune
    If ``True``, will return extra matrices in the loss output to be used during autotune
library_log_means
    :class:`~numpy.ndarray` of shape ``(1, n_batch)`` of means of the log library sizes that
    parameterize the prior on library size if ``use_size_factor_key`` is ``False`` and
    ``use_observed_lib_size`` is ``False``.
library_log_vars
    :class:`~numpy.ndarray` of shape ``(1, n_batch)`` of variances of the log library sizes
    that parameterize the prior on library size if ``use_size_factor_key`` is ``False`` and
    ``use_observed_lib_size`` is ``False``.
var_activation
    Callable used to ensure positivity of the variance of the variational distribution. Passed
    into :class:`~scvi.nn.Encoder`. Defaults to :func:`~torch.exp`.
extra_encoder_kwargs
    Additional keyword arguments passed into :class:`~scvi.nn.Encoder`.
extra_decoder_kwargs
    Additional keyword arguments passed into :class:`~scvi.nn.DecoderSCVI`.
batch_embedding_kwargs
    Keyword arguments passed into :class:`~scvi.nn.Embedding` if ``batch_representation`` is
    set to ``"embedding"``.
```

## Main methods

### train

```python
VAE.train(self, mode: bool = True) -> Self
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

- `add_embedding(self, key: str, embedding: scvi.nn._embedding.Embedding, overwrite: bool = False) -> None`: Add an embedding to the module.
- `add_module(self, name: str, module: Optional[ForwardRef('Module')]) -> None`: Add a child module to the current module.
- `apply(self, fn: collections.abc.Callable[['Module'], None]) -> Self`: Apply ``fn`` recursively to every submodule (as returned by ``.children()``) as well as self.
- `bfloat16(self) -> Self`: Casts all floating point parameters and buffers to ``bfloat16`` datatype.
- `buffers(self, recurse: bool = True) -> collections.abc.Iterator[torch.Tensor]`: Return an iterator over module buffers.
- `children(self) -> collections.abc.Iterator['Module']`: Return an iterator over immediate children modules.
- `compile(self, *args, **kwargs) -> None`: Compile this Module's forward using :func:`torch.compile`.
- `compute_embedding(self, key: str, indices: torch.Tensor) -> torch.Tensor`: Forward pass for an embedding.
- `cpu(self) -> Self`: Move all model parameters and buffers to the CPU.
- `cuda(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the GPU.
- `double(self) -> Self`: Casts all floating point parameters and buffers to ``double`` datatype.
- `eval(self) -> Self`: Set the module in evaluation mode.
- `extra_repr(self) -> str`: Return the extra representation of the module.
- `float(self) -> Self`: Casts all floating point parameters and buffers to ``float`` datatype.
- `forward(self, tensors, get_inference_input_kwargs: 'dict | None' = None, get_generative_input_kwargs: 'dict | None' = None, inference_kwargs: 'dict | None' = None, generative_kwargs: 'dict | None' = None, loss_kwargs: 'dict | None' = None, compute_loss=True) -> 'tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, LossOutput]'`: Forward pass through the network.
- `generative(self, z: 'torch.Tensor', library: 'torch.Tensor', batch_index: 'torch.Tensor', cont_covs: 'torch.Tensor | None' = None, cat_covs: 'torch.Tensor | None' = None, size_factor: 'torch.Tensor | None' = None, y: 'torch.Tensor | None' = None, transform_batch: 'torch.Tensor | None' = None) -> 'dict[str, Distribution | None]'`: Run the generative process.
- `get_buffer(self, target: str) -> torch.Tensor`: Return the buffer given by ``target`` if it exists, otherwise throw an error.
- `get_embedding(self, key: str) -> scvi.nn._embedding.Embedding`: Get an embedding from the module.
- `get_extra_state(self) -> Any`: Return any extra state to include in the module's state_dict.
- `get_parameter(self, target: str) -> torch.nn.parameter.Parameter`: Return the parameter given by ``target`` if it exists, otherwise throw an error.
- `get_submodule(self, target: str) -> 'Module'`: Return the submodule given by ``target`` if it exists, otherwise throw an error.
- `half(self) -> Self`: Casts all floating point parameters and buffers to ``half`` datatype.
- `inference(self, *args, **kwargs)`: Main inference call site.
- `init_embedding(self, key: str, num_embeddings: int, embedding_dim: int = 5, **kwargs) -> None`: Initialize an embedding in the module.
- `ipu(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the IPU.
- `load_state_dict(self, state_dict: collections.abc.Mapping[str, typing.Any], strict: bool = True, assign: bool = False)`: Copy parameters and buffers from :attr:`state_dict` into this module and its descendants.
- `loss(self, tensors: 'dict[str, torch.Tensor]', inference_outputs: 'dict[str, torch.Tensor | Distribution | None]', generative_outputs: 'dict[str, Distribution | None]', kl_weight: 'torch.Tensor | float' = 1.0) -> 'LossOutput'`: Compute the loss.
- `marginal_ll(self, tensors: 'dict[str, torch.Tensor]', n_mc_samples: 'int', return_mean: 'bool' = False, n_mc_samples_per_pass: 'int' = 1)`: Compute the marginal log-likelihood of the data under the model.
- `modules(self, remove_duplicate: bool = True) -> collections.abc.Iterator['Module']`: Return an iterator over all modules in the network.
- `mtia(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the MTIA.
- `named_buffers(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.Tensor]]`: Return an iterator over module buffers, yielding both the name of the buffer as well as the buffer itself.
- `named_children(self) -> collections.abc.Iterator[tuple[str, 'Module']]`: Return an iterator over immediate children modules, yielding both the name of the module as well as the module itself.
- `named_modules(self, memo: set['Module'] | None = None, prefix: str = '', remove_duplicate: bool = True)`: Return an iterator over all modules in the network, yielding both the name of the module as well as the module itself.
- `named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.nn.parameter.Parameter]]`: Return an iterator over module parameters, yielding both the name of the parameter as well as the parameter itself.
- `on_load(self, model, **kwargs)`: Callback function run in :meth:`~scvi.model.base.BaseModelClass.load`.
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
- `remove_embedding(self, key: str) -> None`: Remove an embedding from the module.
- `requires_grad_(self, requires_grad: bool = True) -> Self`: Change if autograd should record operations on parameters in this module.
- `sample(self, tensors: 'dict[str, torch.Tensor]', n_samples: 'int' = 1, max_poisson_rate: 'float' = 100000000.0, generative_kwargs: 'dict | None' = None) -> 'torch.Tensor'`: Generate predictive samples from the posterior predictive distribution.
- `set_extra_state(self, state: Any) -> None`: Set extra state contained in the loaded `state_dict`.
- `set_submodule(self, target: str, module: 'Module', strict: bool = False) -> None`: Set the submodule given by ``target`` if it exists, otherwise throw an error.
- `share_memory(self) -> Self`: See :meth:`torch.Tensor.share_memory_`.
- `state_dict(self, *args, destination=None, prefix='', keep_vars=False)`: Return a dictionary containing references to the whole state of the module.
- `to(self, *args, **kwargs)`: Move and/or cast the parameters and buffers.
- `to_empty(self, *, device: str | torch.device | int | None, recurse: bool = True) -> Self`: Move the parameters and buffers to the specified device without copying storage.
- `type(self, dst_type: torch.dtype | str) -> Self`: Casts all parameters and buffers to :attr:`dst_type`.
- `xpu(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the XPU.
- `zero_grad(self, set_to_none: bool = True) -> None`: Reset gradients of all model parameters.
