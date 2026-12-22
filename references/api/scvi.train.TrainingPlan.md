# scvi.train.TrainingPlan

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.train.TrainingPlan(module: scvi.module.base._base_module.BaseModuleClass, *, optimizer: Literal['Adam', 'AdamW', 'Custom'] = 'Adam', optimizer_creator: collections.abc.Callable[[collections.abc.Iterable[torch.Tensor]], torch.optim.optimizer.Optimizer] | None = None, fused_optimizer: bool = False, lr: float = 0.001, update_only_decoder: bool = False, weight_decay: float = 1e-06, eps: float = 0.01, n_steps_kl_warmup: int = None, n_epochs_kl_warmup: int = 400, reduce_lr_on_plateau: bool = False, lr_factor: float = 0.6, lr_patience: int = 30, lr_threshold: float = 0.0, lr_scheduler_metric: Literal['elbo_validation', 'reconstruction_loss_validation', 'kl_local_validation'] = 'elbo_validation', lr_min: float = 0, max_kl_weight: float = 1.0, min_kl_weight: float = 0.0, compile: bool = False, compile_kwargs: dict | None = None, on_step: bool | None = False, on_epoch: bool | None = True, **loss_kwargs)
```

```text
Lightning module task to train scvi-tools modules.

The training plan is a PyTorch Lightning Module that is initialized
with a scvi-tools module object. It configures the optimizers, defines
the training step and validation step, and computes metrics to be recorded
during training. The training step and validation step are functions that
take data, run it through the model, and return the loss, which will then
be used to optimize the model parameters in the Trainer. Overall, custom
training plans can be used to develop complex inference schemes on top of
modules.

The following developer tutorial will familiarize you more with training plans
and how to use them: :doc:`/tutorials/notebooks/dev/model_user_guide`.

Parameters
----------
module
    A module instance from class ``BaseModuleClass``.
optimizer
    One of "Adam" (:class:`~torch.optim.Adam`), "AdamW" (:class:`~torch.optim.AdamW`),
    or "Custom", which requires a custom optimizer creator callable to be passed via
    `optimizer_creator`.
optimizer_creator
    A callable taking in parameters and returning a :class:`~torch.optim.Optimizer`.
    This allows using any PyTorch optimizer with custom hyperparameters.
fused_optimizer
    Whether to use the fused implementation of the optimizer when the backend
    supports it, falling back to the standard one when it does not. The fused path
    issues far fewer kernels per step, which matters most on `mps`.
lr
    Learning rate used for optimization when `optimizer_creator` is None.
weight_decay
    Weight decay used in optimization, when `optimizer_creator` is None.
eps
    eps used for optimization, when `optimizer_creator` is None.
n_steps_kl_warmup
    Number of training steps (minibatches) to scale weight on KL divergences from
    `min_kl_weight` to `max_kl_weight`. Only activated when `n_epochs_kl_warmup` is
    set to None.
n_epochs_kl_warmup
    Number of epochs to scale weight on KL divergences from `min_kl_weight` to
    `max_kl_weight`. Overrides `n_steps_kl_warmup` when both are not `None`.
reduce_lr_on_plateau
    Whether to monitor validation loss and reduce learning rate when validation set
    `lr_scheduler_metric` plateaus.
lr_factor
    Factor to reduce the learning rate.
lr_patience
    Number of epochs with no improvement after which the learning rate will be reduced.
lr_threshold
    Threshold for measuring the new optimum.
lr_scheduler_metric
    Which metric to track for learning rate reduction.
lr_min
    Minimum learning rate allowed.
max_kl_weight
    Maximum scaling factor on KL divergence during training.
min_kl_weight
    Minimum scaling factor on KL divergence during training.
compile
    Whether to compile the model using torch.compile.
on_step: if ``True`` logs at this step.
    ``None`` auto-logs for training_step but not validation/test_step.
    The default value is determined by the hook.
on_epoch: if ``True`` logs epoch accumulated metrics.
    ``None`` auto-logs for val/test step but not ``training_step``.
    The default value is determined by the hook.
**loss_kwargs
    Keyword args to pass to the loss method of the `module`.
    `kl_weight` should not be passed here and is handled automatically.
```

## Main methods

### train

```python
TrainingPlan.train(self, mode: bool = True) -> Self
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
- `all_gather(self, data: Union[torch.Tensor, dict, list, tuple], group: Optional[Any] = None, sync_grads: bool = False) -> Union[torch.Tensor, dict, list, tuple]`: Gather tensors or collections of tensors from multiple processes.
- `apply(self, fn: collections.abc.Callable[['Module'], None]) -> Self`: Apply ``fn`` recursively to every submodule (as returned by ``.children()``) as well as self.
- `backward(self, loss: torch.Tensor, *args: Any, **kwargs: Any) -> None`: Called to perform backward on the loss returned in :meth:`training_step`. Override this hook with your own implementation if you need to.
- `bfloat16(self) -> Self`: Casts all floating point parameters and buffers to ``bfloat16`` datatype.
- `buffers(self, recurse: bool = True) -> collections.abc.Iterator[torch.Tensor]`: Return an iterator over module buffers.
- `children(self) -> collections.abc.Iterator['Module']`: Return an iterator over immediate children modules.
- `clip_gradients(self, optimizer: torch.optim.optimizer.Optimizer, gradient_clip_val: Union[int, float, NoneType] = None, gradient_clip_algorithm: Optional[str] = None) -> None`: Handles gradient clipping internally.
- `compile(self, *args, **kwargs) -> None`: Compile this Module's forward using :func:`torch.compile`.
- `compute_and_log_metrics(self, loss_output: scvi.module.base._base_module.LossOutput, metrics: dict[str, scvi.train._metrics.ElboMetric], mode: str)`: Computes and logs metrics.
- `configure_callbacks(self) -> Union[collections.abc.Sequence[lightning.pytorch.callbacks.callback.Callback], lightning.pytorch.callbacks.callback.Callback]`: Configure model-specific callbacks. When the model gets attached, e.g., when ``.fit()`` or ``.test()`` gets called, the list or a callback returned here will be merged with the list of callbacks passed to the Trainer's ``callbacks`` argument. If a callback returned here has the same type as one or several callbacks already present in the Trainer's callbacks list, it will take priority and replace them. In addition, Lightning will make sure :class:`~lightning.pytorch.callbacks.model_checkpoint.ModelCheckpoint` callbacks run last.
- `configure_gradient_clipping(self, optimizer: torch.optim.optimizer.Optimizer, gradient_clip_val: Union[int, float, NoneType] = None, gradient_clip_algorithm: Optional[str] = None) -> None`: Perform gradient clipping for the optimizer parameters. Called before :meth:`optimizer_step`.
- `configure_model(self) -> None`: Hook to create modules in a strategy and precision aware context.
- `configure_optimizers(self)`: Configure optimizers for the model.
- `configure_sharded_model(self) -> None`: Deprecated.
- `cpu(self) -> Self`: See :meth:`torch.nn.Module.cpu`.
- `cuda(self, device: Union[torch.device, int, NoneType] = None) -> Self`: Moves all model parameters and buffers to the GPU. This also makes associated parameters and buffers different objects. So it should be called before constructing optimizer if the module will live on GPU while being optimized.
- `double(self) -> Self`: See :meth:`torch.nn.Module.double`.
- `eval(self) -> Self`: Set the module in evaluation mode.
- `extra_repr(self) -> str`: Return the extra representation of the module.
- `float(self) -> Self`: See :meth:`torch.nn.Module.float`.
- `forward(self, *args, **kwargs)`: Passthrough to the module's forward method.
- `freeze(self) -> Self`: Freeze all params for inference.
- `get_buffer(self, target: str) -> torch.Tensor`: Return the buffer given by ``target`` if it exists, otherwise throw an error.
- `get_extra_state(self) -> Any`: Return any extra state to include in the module's state_dict.
- `get_optimizer_creator(self)`: Get the optimizer creator for the model.
- `get_parameter(self, target: str) -> torch.nn.parameter.Parameter`: Return the parameter given by ``target`` if it exists, otherwise throw an error.
- `get_submodule(self, target: str) -> 'Module'`: Return the submodule given by ``target`` if it exists, otherwise throw an error.
- `half(self) -> Self`: See :meth:`torch.nn.Module.half`.
- `initialize_train_metrics(self)`: Initialize the train-related metrics.
- `initialize_val_metrics(self)`: Initialize val-related metrics.
- `ipu(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the IPU.
- `load_from_checkpoint(cls, checkpoint_path: Union[str, pathlib._local.Path, IO], map_location: Union[torch.device, str, int, Callable[[torch.storage.UntypedStorage, str], Optional[torch.storage.UntypedStorage]], dict[Union[torch.device, str, int], Union[torch.device, str, int]], NoneType] = None, hparams_file: Union[str, pathlib._local.Path, NoneType] = None, strict: Optional[bool] = None, weights_only: Optional[bool] = None, **kwargs: Any) -> Self`: Primary way of loading a model from a checkpoint. When Lightning saves a checkpoint it stores the arguments passed to ``__init__``  in the checkpoint under ``"hyper_parameters"``.
- `load_state_dict(self, state_dict: collections.abc.Mapping[str, typing.Any], strict: bool = True, assign: bool = False)`: Copy parameters and buffers from :attr:`state_dict` into this module and its descendants.
- `log(self, name: str, value: Union[torchmetrics.metric.Metric, torch.Tensor, int, float], prog_bar: bool = False, logger: Optional[bool] = None, on_step: Optional[bool] = None, on_epoch: Optional[bool] = None, reduce_fx: Union[str, Callable[[Any], Any]] = 'mean', enable_graph: bool = False, sync_dist: bool = False, sync_dist_group: Optional[Any] = None, add_dataloader_idx: bool = True, batch_size: Optional[int] = None, metric_attribute: Optional[str] = None, rank_zero_only: bool = False) -> None`: Log a key, value pair.
- `log_dict(self, dictionary: Union[collections.abc.Mapping[str, Union[torchmetrics.metric.Metric, torch.Tensor, int, float]], torchmetrics.collections.MetricCollection], prog_bar: bool = False, logger: Optional[bool] = None, on_step: Optional[bool] = None, on_epoch: Optional[bool] = None, reduce_fx: Union[str, Callable[[Any], Any]] = 'mean', enable_graph: bool = False, sync_dist: bool = False, sync_dist_group: Optional[Any] = None, add_dataloader_idx: bool = True, batch_size: Optional[int] = None, rank_zero_only: bool = False) -> None`: Log a dictionary of values at once.
- `lr_scheduler_step(self, scheduler: Union[torch.optim.lr_scheduler.LRScheduler, torch.optim.lr_scheduler.ReduceLROnPlateau], metric: Optional[Any]) -> None`: Override this method to adjust the default way the :class:`~lightning.pytorch.trainer.trainer.Trainer` calls each scheduler. By default, Lightning calls ``step()`` and as shown in the example for each scheduler based on its ``interval``.
- `lr_schedulers(self) -> Union[NoneType, list[Union[torch.optim.lr_scheduler.LRScheduler, torch.optim.lr_scheduler.ReduceLROnPlateau]], torch.optim.lr_scheduler.LRScheduler, torch.optim.lr_scheduler.ReduceLROnPlateau]`: Returns the learning rate scheduler(s) that are being used during training. Useful for manual optimization.
- `manual_backward(self, loss: torch.Tensor, *args: Any, **kwargs: Any) -> None`: Call this directly from your :meth:`training_step` when doing optimizations manually. By using this, Lightning can ensure that all the proper scaling gets applied when using mixed precision.
- `modules(self, remove_duplicate: bool = True) -> collections.abc.Iterator['Module']`: Return an iterator over all modules in the network.
- `mtia(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the MTIA.
- `named_buffers(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.Tensor]]`: Return an iterator over module buffers, yielding both the name of the buffer as well as the buffer itself.
- `named_children(self) -> collections.abc.Iterator[tuple[str, 'Module']]`: Return an iterator over immediate children modules, yielding both the name of the module as well as the module itself.
- `named_modules(self, memo: set['Module'] | None = None, prefix: str = '', remove_duplicate: bool = True)`: Return an iterator over all modules in the network, yielding both the name of the module as well as the module itself.
- `named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True) -> collections.abc.Iterator[tuple[str, torch.nn.parameter.Parameter]]`: Return an iterator over module parameters, yielding both the name of the parameter as well as the parameter itself.
- `on_after_backward(self) -> None`: Called after ``loss.backward()`` and before optimizers are stepped.
- `on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any`: Override to alter or apply batch augmentations to your batch after it is transferred to the device.
- `on_before_backward(self, loss: torch.Tensor) -> None`: Called before ``loss.backward()``.
- `on_before_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any`: Override to alter or apply batch augmentations to your batch before it is transferred to the device.
- `on_before_optimizer_step(self, optimizer: torch.optim.optimizer.Optimizer) -> None`: Called before ``optimizer.step()``.
- `on_before_zero_grad(self, optimizer: torch.optim.optimizer.Optimizer) -> None`: Called after ``training_step()`` and before ``optimizer.zero_grad()``.
- `on_fit_end(self) -> None`: Called at the very end of fit.
- `on_fit_start(self) -> None`: Called at the very beginning of fit.
- `on_load_checkpoint(self, checkpoint: dict[str, typing.Any]) -> None`: Called by Lightning to restore your model. If you saved something with :meth:`on_save_checkpoint` this is your chance to restore this.
- `on_predict_batch_end(self, outputs: Optional[Any], batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called in the predict loop after the batch.
- `on_predict_batch_start(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called in the predict loop before anything happens for that batch.
- `on_predict_end(self) -> None`: Called at the end of predicting.
- `on_predict_epoch_end(self) -> None`: Called at the end of predicting.
- `on_predict_epoch_start(self) -> None`: Called at the beginning of predicting.
- `on_predict_model_eval(self) -> None`: Called when the predict loop starts.
- `on_predict_start(self) -> None`: Called at the beginning of predicting.
- `on_save_checkpoint(self, checkpoint: dict[str, typing.Any]) -> None`: Called by Lightning when saving a checkpoint to give you a chance to store anything else you might want to save.
- `on_test_batch_end(self, outputs: Union[torch.Tensor, collections.abc.Mapping[str, Any], NoneType], batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called in the test loop after the batch.
- `on_test_batch_start(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called in the test loop before anything happens for that batch.
- `on_test_end(self) -> None`: Called at the end of testing.
- `on_test_epoch_end(self) -> None`: Called in the test loop at the very end of the epoch.
- `on_test_epoch_start(self) -> None`: Called in the test loop at the very beginning of the epoch.
- `on_test_model_eval(self) -> None`: Called when the test loop starts.
- `on_test_model_train(self) -> None`: Called when the test loop ends.
- `on_test_start(self) -> None`: Called at the beginning of testing.
- `on_train_batch_end(self, outputs: Union[torch.Tensor, collections.abc.Mapping[str, Any], NoneType], batch: Any, batch_idx: int) -> None`: Called in the training loop after the batch.
- `on_train_batch_start(self, batch: Any, batch_idx: int) -> Optional[int]`: Called in the training loop before anything happens for that batch.
- `on_train_end(self)`: Undo the process-wide dynamo state that ``compile=True`` turned on.
- `on_train_epoch_end(self) -> None`: Called in the training loop at the very end of the epoch.
- `on_train_epoch_start(self) -> None`: Called in the training loop at the very beginning of the epoch.
- `on_train_start(self) -> None`: Called at the beginning of training after sanity check.
- `on_validation_batch_end(self, outputs: Union[torch.Tensor, collections.abc.Mapping[str, Any], NoneType], batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called in the validation loop after the batch.
- `on_validation_batch_start(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called in the validation loop before anything happens for that batch.
- `on_validation_end(self) -> None`: Called at the end of validation.
- `on_validation_epoch_end(self) -> None`: Called in the validation loop at the very end of the epoch.
- `on_validation_epoch_start(self) -> None`: Called in the validation loop at the very beginning of the epoch.
- `on_validation_model_eval(self) -> None`: Called when the validation loop starts.
- `on_validation_model_train(self) -> None`: Called when the validation loop ends.
- `on_validation_model_zero_grad(self) -> None`: Called by the training loop to release gradients before entering the validation loop.
- `on_validation_start(self) -> None`: Called at the beginning of validation.
- `optimizer_step(self, epoch: int, batch_idx: int, optimizer: Union[torch.optim.optimizer.Optimizer, lightning.pytorch.core.optimizer.LightningOptimizer], optimizer_closure: Optional[Callable[[], Any]] = None) -> None`: Override this method to adjust the default way the :class:`~lightning.pytorch.trainer.trainer.Trainer` calls the optimizer.
- `optimizer_zero_grad(self, epoch: int, batch_idx: int, optimizer: torch.optim.optimizer.Optimizer) -> None`: Override this method to change the default behaviour of ``optimizer.zero_grad()``.
- `optimizers(self, use_pl_optimizer: bool = True) -> Union[torch.optim.optimizer.Optimizer, lightning.pytorch.core.optimizer.LightningOptimizer, lightning.fabric.wrappers._FabricOptimizer, list[torch.optim.optimizer.Optimizer], list[lightning.pytorch.core.optimizer.LightningOptimizer], list[lightning.fabric.wrappers._FabricOptimizer]]`: Returns the optimizer(s) that are being used during training. Useful for manual optimization.
- `parameters(self, recurse: bool = True) -> collections.abc.Iterator[torch.nn.parameter.Parameter]`: Return an iterator over module parameters.
- `predict_dataloader(self) -> Any`: An iterable or collection of iterables specifying prediction samples.
- `predict_step(self, *args: Any, **kwargs: Any) -> Any`: Step function called during :meth:`~lightning.pytorch.trainer.trainer.Trainer.predict`. By default, it calls :meth:`~lightning.pytorch.core.LightningModule.forward`. Override to add any processing logic.
- `prepare_data(self) -> None`: Use this to download and prepare data. Downloading and saving data with multiple processes (distributed settings) will result in corrupted data. Lightning ensures this method is called only within a single process, so you can safely add your downloading logic within.
- `prepare_scib_autotune(self, loss_outputs, stage)`: Collect the per-cell outputs of the current epoch for the scib-metrics autotune.
- `print(self, *args: Any, **kwargs: Any) -> None`: Prints only from process 0. Use this in any distributed mode to log only once.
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
- `remove_ignored_hparams(self, ignore_list: list[str]) -> None`: Remove ignored hyperparameters from the stored state.
- `requires_grad_(self, requires_grad: bool = True) -> Self`: Change if autograd should record operations on parameters in this module.
- `save_hyperparameters(self, *args: Any, ignore: Union[collections.abc.Sequence[str], str, NoneType] = None, frame: Optional[frame] = None, logger: bool = True) -> None`: Save arguments to ``hparams`` attribute.
- `set_extra_state(self, state: Any) -> None`: Set extra state contained in the loaded `state_dict`.
- `set_submodule(self, target: str, module: 'Module', strict: bool = False) -> None`: Set the submodule given by ``target`` if it exists, otherwise throw an error.
- `setup(self, stage: str) -> None`: Called at the beginning of fit (train + validate), validate, test, or predict. This is a good hook when you need to build models dynamically or adjust something about them. This hook is called on every process when using DDP.
- `share_memory(self) -> Self`: See :meth:`torch.Tensor.share_memory_`.
- `state_dict(self, *args, destination=None, prefix='', keep_vars=False)`: Return a dictionary containing references to the whole state of the module.
- `teardown(self, stage: str) -> None`: Called at the end of fit (train + validate), validate, test, or predict.
- `test_dataloader(self) -> Any`: An iterable or collection of iterables specifying test samples.
- `test_step(self, *args: Any, **kwargs: Any) -> Union[torch.Tensor, collections.abc.Mapping[str, Any], NoneType]`: Operates on a single batch of data from the test set. In this step you'd normally generate examples or calculate anything of interest such as accuracy.
- `to(self, *args: Any, **kwargs: Any) -> Self`: See :meth:`torch.nn.Module.to`.
- `to_empty(self, *, device: str | torch.device | int | None, recurse: bool = True) -> Self`: Move the parameters and buffers to the specified device without copying storage.
- `to_onnx(self, file_path: Union[str, pathlib._local.Path, _io.BytesIO, NoneType] = None, input_sample: Optional[Any] = None, **kwargs: Any) -> Optional[ForwardRef('ONNXProgram')]`: Saves the model in ONNX format.
- `to_tensorrt(self, file_path: Union[str, pathlib._local.Path, _io.BytesIO, NoneType] = None, input_sample: Optional[Any] = None, ir: Literal['default', 'dynamo', 'ts'] = 'default', output_format: Literal['exported_program', 'torchscript'] = 'exported_program', retrace: bool = False, default_device: Union[str, torch.device] = 'cuda', **compile_kwargs: Any) -> Union[torch.ScriptModule, torch.fx.graph_module.GraphModule]`: Export the model to ScriptModule or GraphModule using TensorRT compile backend.
- `to_torchscript(self, file_path: Union[str, pathlib._local.Path, NoneType] = None, method: Optional[str] = 'script', example_inputs: Optional[Any] = None, **kwargs: Any) -> Union[torch.ScriptModule, dict[str, torch.ScriptModule]]`: By default compiles the whole model to a ``torch.jit.ScriptModule``. If you want to use tracing, please provided the argument ``method='trace'`` and make sure that either the `example_inputs` argument is provided, or the model has :attr:`example_input_array` set. If you would like to customize the modules that are scripted you should override this method. In case you want to return multiple modules, we recommend using a dictionary.
- `toggle_optimizer(self, optimizer: Union[torch.optim.optimizer.Optimizer, lightning.pytorch.core.optimizer.LightningOptimizer]) -> None`: Makes sure only the gradients of the current optimizer's parameters are calculated in the training step to prevent dangling gradients in multiple-optimizer setup.
- `toggled_optimizer(self, optimizer: Union[torch.optim.optimizer.Optimizer, lightning.pytorch.core.optimizer.LightningOptimizer]) -> collections.abc.Generator`: Makes sure only the gradients of the current optimizer's parameters are calculated in the training step to prevent dangling gradients in multiple-optimizer setup. Combines :meth:`toggle_optimizer` and :meth:`untoggle_optimizer` into context manager.
- `train_dataloader(self) -> Any`: An iterable or collection of iterables specifying training samples.
- `training_step(self, batch, batch_idx)`: Training step for the model.
- `transfer_batch_to_device(self, batch: Any, device: torch.device, dataloader_idx: int) -> Any`: Override this hook if your :class:`~torch.utils.data.DataLoader` returns tensors wrapped in a custom data structure.
- `type(self, dst_type: Union[str, torch.dtype]) -> Self`: See :meth:`torch.nn.Module.type`.
- `unfreeze(self) -> Self`: Unfreeze all parameters for training.
- `untoggle_optimizer(self, optimizer: Union[torch.optim.optimizer.Optimizer, lightning.pytorch.core.optimizer.LightningOptimizer]) -> None`: Resets the state of required gradients that were toggled with :meth:`toggle_optimizer`.
- `val_dataloader(self) -> Any`: An iterable or collection of iterables specifying validation samples.
- `validation_step(self, batch, batch_idx)`: Validation step for the model.
- `xpu(self, device: int | torch.device | None = None) -> Self`: Move all model parameters and buffers to the XPU.
- `zero_grad(self, set_to_none: bool = True) -> None`: Reset gradients of all model parameters.
