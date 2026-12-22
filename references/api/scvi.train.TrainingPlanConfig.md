# scvi.train.TrainingPlanConfig

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.train.TrainingPlanConfig(optimizer: "Literal['Adam', 'AdamW', 'Custom']" = 'Adam', optimizer_creator: 'TorchOptimizerCreator | None' = None, lr: 'float' = 0.001, update_only_decoder: 'bool' = False, weight_decay: 'float' = 1e-06, eps: 'float' = 0.01, n_steps_kl_warmup: 'int | None' = None, n_epochs_kl_warmup: 'int | None' = 400, reduce_lr_on_plateau: 'bool' = False, lr_factor: 'float' = 0.6, lr_patience: 'int' = 30, lr_threshold: 'float' = 0.0, lr_scheduler_metric: "Literal['elbo_validation', 'reconstruction_loss_validation', 'kl_local_validation']" = 'elbo_validation', lr_min: 'float' = 0.0, max_kl_weight: 'float' = 1.0, min_kl_weight: 'float' = 0.0, compile: 'bool' = False, compile_kwargs: 'dict | None' = None, on_step: 'bool | None' = False, on_epoch: 'bool | None' = True, loss_kwargs: 'dict[str, Any]' = <factory>) -> None
```

```text
Config for :class:`~scvi.train.TrainingPlan`.
```

## Other methods

- `to_kwargs(self) -> 'dict[str, Any]'`: 
