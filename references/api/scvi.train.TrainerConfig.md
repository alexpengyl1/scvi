# scvi.train.TrainerConfig

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.train.TrainerConfig(accelerator: 'str | Accelerator | None' = None, devices: 'list[int] | str | int | None' = None, benchmark: 'bool' = True, check_val_every_n_epoch: 'int | None' = None, max_epochs: 'int' = 400, default_root_dir: 'str | None' = None, enable_checkpointing: 'bool' = False, checkpointing_monitor: 'str' = 'validation_loss', num_sanity_val_steps: 'int' = 0, enable_model_summary: 'bool' = False, early_stopping: 'bool' = False, early_stopping_monitor: "Literal['elbo_validation', 'reconstruction_loss_validation', 'kl_local_validation']" = 'elbo_validation', early_stopping_min_delta: 'float' = 0.0, early_stopping_patience: 'int' = 45, early_stopping_warmup_epochs: 'int' = 0, early_stopping_mode: "Literal['min', 'max']" = 'min', enable_progress_bar: 'bool' = True, progress_bar_refresh_rate: 'int' = 1, simple_progress_bar: 'bool' = True, logger: 'Logger | None | bool' = None, log_every_n_steps: 'int' = 10, learning_rate_monitor: 'bool' = False, log_save_dir: 'str | None' = None, extra_kwargs: 'dict[str, Any]' = <factory>) -> None
```

```text
Config for :class:`~scvi.train.Trainer`.
```

## Other methods

- `to_kwargs(self) -> 'dict[str, Any]'`: 
