# scvi.module.SCANVAE

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.module.SCANVAE(n_input: 'int', n_batch: 'int' = 0, n_labels: 'int' = 0, n_hidden: 'int' = 128, n_latent: 'int' = 10, n_layers: 'int' = 1, n_continuous_cov: 'int' = 0, n_cats_per_cov: 'Iterable[int] | None' = None, dropout_rate: 'float' = 0.1, dispersion: "Literal['gene', 'gene-batch', 'gene-label', 'gene-cell']" = 'gene', log_variational: 'bool' = True, gene_likelihood: "Literal['zinb', 'nb']" = 'zinb', use_observed_lib_size: 'bool' = True, y_prior: 'torch.Tensor | None' = None, labels_groups: 'Sequence[int]' = None, linear_classifier: 'bool' = False, classifier_parameters: 'dict | None' = None, use_batch_norm: "Literal['encoder', 'decoder', 'none', 'both']" = 'both', use_layer_norm: "Literal['encoder', 'decoder', 'none', 'both']" = 'none', **vae_kwargs)
```

```text
Single-cell annotation using variational inference.

This is an implementation of the scANVI model described in :cite:p:`Xu21`,
inspired from M1 + M2 model, as described in (https://arxiv.org/pdf/1406.5298.pdf).

Parameters
----------
n_input
    Number of input genes
n_batch
    Number of batches
n_labels
    Number of labels
n_hidden
    Number of nodes per hidden layer
n_latent
    Dimensionality of the latent space
n_layers
    Number of hidden layers used for encoder and decoder NNs
n_continuous_cov
    Number of continuous covarites
n_cats_per_cov
    Number of categories for each extra categorical covariate
dropout_rate
    Dropout rate for neural networks
dispersion
    One of the following

    * ``'gene'`` - dispersion parameter of NB is constant per gene across cells
    * ``'gene-batch'`` - dispersion can differ between different batches
    * ``'gene-label'`` - dispersion can differ between different labels
    * ``'gene-cell'`` - dispersion can differ for every gene in every cell
log_variational
    Log(data+1) prior to encoding for numerical stability. Not normalization.
gene_likelihood
    One of:

    * ``'nb'`` - Negative binomial distribution
    * ``'zinb'`` - Zero-inflated negative binomial distribution
use_observed_lib_size
    If ``True``, use the observed library size for RNA as the scaling factor in the mean of the
    conditional distribution.
y_prior
    If None, initialized to uniform probability over cell types
labels_groups
    Label group designations
linear_classifier
    If `True`, uses a single linear layer for classification instead of a
    multi-layer perceptron.
classifier_parameters
    Keyword arguments passed into :class:`~scvi.module.Classifier`.
use_batch_norm
    Whether to use batch norm in layers
use_layer_norm
    Whether to use layer norm in layers
**vae_kwargs
    Keyword args for :class:`~scvi.module.VAE`
```

## Main methods

### train

```python
SCANVAE.train(self, mode: bool = True) -> Self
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
- `classification_loss(self, labelled_dataset: 'dict[str, torch.Tensor]') -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor]'`: 
- `classify(self, x: 'torch.Tensor', batch_index: 'torch.Tensor | None' = None, cont_covs: 'torch.Tensor | None' = None, cat_covs: 'torch.Tensor | None' = None, use_posterior_mean: 'bool' = True) -> 'torch.Tensor'`: Forward pass through the encoder and classifier.
- `classify_helper(self, z)`: 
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
- `loss(self, tensors: 'dict[str, torch.Tensor]', inference_outputs: 'dict[str, torch.Tensor | Distribution | None]', generative_ouputs: 'dict[str, Distribution | None]', kl_weight: 'float' = 1.0, labelled_tensors: 'dict[str, torch.Tensor] | None' = None, classification_ratio: 'float | None' = None)`: Compute the loss.
- `marginal_ll(self, tensors: 'dict[str, torch.Tensor]', n_mc_samples: 'int', return_mean: 'bool' = False, n_mc_samples_per_pass: 'int' = 1)`: Compute the marginal log-likelihood of the data under the model.
- `modules(self, remove_duplicate: bool = True) -> collections.abc.Iterator['Module']`: Return an iterator over all modules in the network.
- `mtia(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the MTIA.
- `named_buffers(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.Tensor]]`: Return an iterator over module buffers, yielding both the name of the buffer as well as the buffer itself.
- `named_children(self) -> collections.abc.Iterator[tuple[str, 'Module']]`: Return an iterator over immediate children modules, yielding both the name of the module as well as the module itself.
- `named_modules(self, memo: set['Module'] | None = None, prefix: str = '', remove_duplicate: bool = True)`: Return an iterator over all modules in the network, yielding both the name of the module as well as the module itself.
- `named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.nn.parameter.Parameter]]`: Return an iterator over module parameters, yielding both the name of the parameter as well as the parameter itself.
- `on_load(self, model: 'BaseModelClass', **kwargs)`: 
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
