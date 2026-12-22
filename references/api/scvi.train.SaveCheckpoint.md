# scvi.train.SaveCheckpoint

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.train.SaveCheckpoint(dirpath: 'str | None' = None, filename: 'str | None' = None, monitor: 'str' = 'validation_loss', load_best_on_end: 'bool' = False, check_nan_gradients: 'bool' = False, **kwargs)
```

```text
Saves model checkpoints based on a monitored metric.

Inherits from :class:`~lightning.pytorch.callbacks.ModelCheckpoint` and modifies the default
behavior to save the full model state instead of just the state dict. This is necessary for
compatibility with :class:`~scvi.model.base.BaseModelClass`.

The best model save and best model score based on ``monitor`` can be accessed post-training
with the ``best_model_path`` and ``best_model_score`` attributes, respectively.

Known issues:

* Does not set ``train_indices``, ``validation_indices``, and ``test_indices`` for checkpoints.
* Does not set ``history`` for checkpoints. This can be accessed in the final model, however.
* Unsupported arguments: ``save_weights_only`` and ``save_last``.

Parameters
----------
dirpath
    Base directory to save the model checkpoints. If ``None``, defaults to a subdirectory in
    :attr:`~scvi._settings.ScviConfig.logging_dir` formatted with the current date, time, and monitor.
filename
    Name for the checkpoint directories, which can contain formatting options for auto filling.
    If ``None``, defaults to ``{epoch}-{step}-{monitor}``.
monitor
    Metric to monitor for checkpointing.
load_best_on_end
    If ``True``, loads the best model state into the model at the end of training.
check_nan_gradients
    If ``True``, will use the on exception callback to store the best model in case of training
    exception caused by NaN's in gradients or loss calculations.
**kwargs
    Additional keyword arguments passed into the constructor for
    :class:`~lightning.pytorch.callbacks.ModelCheckpoint`.
```

## Other methods

- `check_monitor_top_k(self, trainer: 'pl.Trainer', current: Optional[torch.Tensor] = None) -> bool`: 
- `file_exists(self, filepath: Union[str, pathlib._local.Path], trainer: 'pl.Trainer') -> bool`: Checks if a file exists on rank 0 and synchronizes the result to all other ranks, preventing the internal state to diverge between ranks.
- `format_checkpoint_name(self, metrics: dict[str, torch.Tensor], filename: Optional[str] = None, ver: Optional[int] = None, prefix: Optional[str] = None) -> str`: Generate a filename according to the defined template.
- `load_state_dict(self, state_dict: dict[str, typing.Any]) -> None`: 
- `on_after_backward(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called after ``loss.backward()`` and before optimizers are stepped.
- `on_before_backward(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', loss: torch.Tensor) -> None`: Called before ``loss.backward()``.
- `on_before_optimizer_step(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', optimizer: torch.optim.optimizer.Optimizer) -> None`: Called before ``optimizer.step()``.
- `on_before_zero_grad(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', optimizer: torch.optim.optimizer.Optimizer) -> None`: Called before ``optimizer.zero_grad()``.
- `on_exception(self, trainer, pl_module, exception) -> 'None'`: Save the model in case of unexpected exceptions, like Nan in loss or gradients
- `on_fit_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when fit ends.
- `on_fit_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when fit begins.
- `on_load_checkpoint(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', checkpoint: dict[str, typing.Any]) -> None`: Called when loading a model checkpoint, use to reload state.
- `on_predict_batch_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', outputs: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called when the predict batch ends.
- `on_predict_batch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called when the predict batch begins.
- `on_predict_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when predict ends.
- `on_predict_epoch_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the predict epoch ends.
- `on_predict_epoch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the predict epoch begins.
- `on_predict_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the predict begins.
- `on_sanity_check_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the validation sanity check ends.
- `on_sanity_check_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the validation sanity check starts.
- `on_save_checkpoint(self, trainer: 'pl.Trainer', *args) -> 'None'`: Saves the model state on Lightning checkpoint saves.
- `on_test_batch_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', outputs: Union[torch.Tensor, collections.abc.Mapping[str, Any], NoneType], batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called when the test batch ends.
- `on_test_batch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called when the test batch begins.
- `on_test_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the test ends.
- `on_test_epoch_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the test epoch ends.
- `on_test_epoch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the test epoch begins.
- `on_test_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the test begins.
- `on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> 'None'`: 
- `on_train_batch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', batch: Any, batch_idx: int) -> None`: Called when the train batch begins.
- `on_train_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> 'None'`: Loads the best model state into the model at the end of training.
- `on_train_epoch_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Save a checkpoint at the end of the training epoch.
- `on_train_epoch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the train epoch begins.
- `on_train_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: 
- `on_validation_batch_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', outputs: Union[torch.Tensor, collections.abc.Mapping[str, Any], NoneType], batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called when the validation batch ends.
- `on_validation_batch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None`: Called when the validation batch begins.
- `on_validation_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Save a checkpoint at the end of the validation stage.
- `on_validation_epoch_end(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the val epoch ends.
- `on_validation_epoch_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the val epoch begins.
- `on_validation_start(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule') -> None`: Called when the validation loop begins.
- `setup(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', stage: str) -> None`: 
- `state_dict(self) -> dict[str, typing.Any]`: 
- `teardown(self, trainer: 'pl.Trainer', pl_module: 'pl.LightningModule', stage: str) -> None`: Called when fit, validate, test, predict, or tune ends.
- `to_yaml(self, filepath: Union[str, pathlib._local.Path, NoneType] = None) -> None`: Saves the `best_k_models` dict containing the checkpoint paths with the corresponding scores to a YAML file.
