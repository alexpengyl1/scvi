<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/use_cases/autotune_scvi.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/use_cases/autotune_scvi.ipynb -->
<!-- last run with scvi-tools: 1.5.2; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Model hyperparameter tuning with scVI

```{warning}
`scvi.autotune` development is still in progress. The API is subject to change.
```

Finding an effective set of model hyperparameters (e.g. learning rate, number of hidden layers, etc.) is an important component in training a model as its performance can be highly dependent on these non-trainable parameters. Manually tuning a model often involves picking a set of hyperparameters to search over and then evaluating different configurations over a validation set for a desired metric. This process can be time consuming and can require some prior intuition about a model and dataset pair, which is not always feasible.

In this tutorial, we show how to use `scvi`'s [`autotune`](https://docs.scvi-tools.org/en/latest/api/user.html#model-hyperparameter-autotuning) module, which allows us to automatically find a good set of model hyperparameters using [Ray Tune](https://docs.ray.io/en/latest/tune/index.html). We will use `SCVI` and a subsample of the [heart cell atlas](https://www.heartcellatlas.org/#DataSources) for the task of batch correction, but the principles outlined here can be applied to any model and dataset. In particular, we will go through the following steps:

1. Installing required packages
1. Loading and preprocessing the dataset
1. Defining the tuner and discovering hyperparameters
1. Running the tuner
1. Comparing latent spaces
1. Optional: Monitoring progress with Tensorboard
1. Optional: Tuning over integration metrics with `scib-metrics`

## Installing required packages

```{note}
Running the following cell will install tutorial dependencies on Google Colab only. It will have no effect on environments other than Google Colab.
```

```python
!pip install --quiet scvi-colab
from scvi_colab import install

install()
```

```python
import os
import tempfile

import ray
import scanpy as sc
import scvi
import seaborn as sns
import torch
from ray import tune
from scvi import autotune

sc.settings.n_jobs = -1

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["TUNE_DISABLE_STRICT_METRIC_CHECKING"] = "1"
```

```python
scvi.settings.seed = 0
print("Last run with scvi-tools version:", scvi.__version__)
```

Output:

```text
Seed set to 0

Last run with scvi-tools version: 1.5.2
```

```{note}
You can modify `save_dir` below to change where the data files for this tutorial are saved.
```

```python
sc.set_figure_params(figsize=(6, 6), frameon=False)
sns.set_theme()
torch.set_float32_matmul_precision("high")
save_dir = tempfile.TemporaryDirectory()
scvi.settings.logging_dir = save_dir.name

%config InlineBackend.print_figure_kwargs={"facecolor": "w"}
%config InlineBackend.figure_format="retina"
```

## Loading and preprocessing the dataset

```python
adata = scvi.data.heart_cell_atlas_subsampled(save_path=save_dir.name)
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.filter_genes(adata, min_counts=3)
adata
```

Output:

```text
INFO     Downloading file at /tmp/tmpjlh6o4wk/hca_subsampled_20k.h5ad

Downloading...:   0%|          | 0/65714.0 [00:00<?, ?it/s]
AnnData object with n_obs × n_vars = 18641 × 26469
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender', 'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region', 'sample', 'scrublet_score', 'source', 'type', 'version', 'cell_states', 'Used'
    var: 'gene_ids-Harvard-Nuclei', 'feature_types-Harvard-Nuclei', 'gene_ids-Sanger-Nuclei', 'feature_types-Sanger-Nuclei', 'gene_ids-Sanger-Cells', 'feature_types-Sanger-Cells', 'gene_ids-Sanger-CD45', 'feature_types-Sanger-CD45', 'n_counts'
    uns: 'cell_type_colors'
    layers: None (.X), 'counts'
```

The only preprocessing step we will perform in this case will be to subsample the dataset for 2000 highly variable genes using `scanpy` for faster model training.

```python
adata.layers["counts"] = adata.X.copy()  # preserve counts
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata  # freeze the state in `.raw`
```

```python
sc.pp.highly_variable_genes(
    adata,
    n_top_genes=1200,
    subset=True,
    layer="counts",
    flavor="seurat_v3",
    batch_key="cell_source",
)
adata
```

Output:

```text
/tmp/ipykernel_383/2348941892.py:1: FutureWarning: The argument layer is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.highly_variable_genes(
/tmp/ipykernel_383/2348941892.py:1: FutureWarning: The argument batch_key is deprecated and will be removed in the future. Use `batch` instead, e.g. `batch=A.obs['b']` for `batch_key='b'`.
  sc.pp.highly_variable_genes(

AnnData object with n_obs × n_vars = 18641 × 1200
    obs: 'NRP', 'age_group', 'cell_source', 'cell_type', 'donor', 'gender', 'n_counts', 'n_genes', 'percent_mito', 'percent_ribo', 'region', 'sample', 'scrublet_score', 'source', 'type', 'version', 'cell_states', 'Used'
    var: 'gene_ids-Harvard-Nuclei', 'feature_types-Harvard-Nuclei', 'gene_ids-Sanger-Nuclei', 'feature_types-Sanger-Nuclei', 'gene_ids-Sanger-Cells', 'feature_types-Sanger-Cells', 'gene_ids-Sanger-CD45', 'feature_types-Sanger-CD45', 'n_counts', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'highly_variable_nbatches', 'variances_norm'
    uns: 'cell_type_colors', 'log1p', 'hvg'
    layers: None (.X), 'counts'
```

## Defining the tuner and discovering hyperparameters

The first part of our workflow is the same as the standard `scvi-tools` workflow: we start with our desired model class, and we register our dataset with it using `setup_anndata`. All datasets must be registered prior to hyperparameter tuning. 
It important that batch_key and labels_key will be explicitly defined to use it scib-autotune (later on).

```python
model_cls = scvi.model.SCVI
model_cls.setup_anndata(
    adata,
    layer="counts",
    labels_key="cell_type",
    batch_key="cell_source",
    categorical_covariate_keys=["donor"],
    continuous_covariate_keys=["percent_mito", "percent_ribo"],
)
```

Our main entry point to the `autotune` module is the `ModelTuner` class, a wrapper around [`ray.tune.Tuner`](https://docs.ray.io/en/latest/tune/api_docs/execution.html#tuner) with additional functionality specific to `scvi-tools`. We can define a new `ModelTuner` by providing it with our model class.

`ModelTuner` will register all tunable hyperparameters in `SCVI` and all of them are accessible to tune starting version 1.2.0.

## Running the tuner

Now that we know what hyperparameters are available to us, we can define a search space using the [search space API](https://docs.ray.io/en/latest/tune/api/search_space.html) in `ray.tune`. For this tutorial, we choose a simple search space with two model hyperparameters and one training plan hyperparameter. These can all be combined into a single dictionary that we pass into the `fit` method.

```python
search_space = {
    "model_params": {"n_hidden": tune.choice([64, 128, 256]), "n_layers": tune.choice([1, 2, 3])},
    "train_params": {"max_epochs": 100, "plan_kwargs": {"lr": tune.loguniform(1e-4, 1e-2)}},
}
```

There are a couple more arguments we should be aware of before fitting the tuner:

- `num_samples`: The total number of hyperparameter sets to sample from ``. This is the total number of models that will be trained.

  For example, if we set `num_samples=2`, based on the above search space, we might sample two models with the following hyperparameter configurations:

  ```python
  model1 = {
      "n_hidden": 64,
      "n_layers": 1,
      "lr": 0.001,
  }
  model2 = {
      "n_hidden": 64,
      "n_layers": 3,
      "lr": 0.0001,
  }
  ```

- `max_epochs`: The maximum number of epochs to train each model for.

  Note: This does not mean that each model will be trained for `max_epochs`. Depending on the scheduler used, some trials are likely to be stopped early.

- `resources`: A dictionary of maximum resources to allocate for the whole experiment. This allows us to run concurrent trials on limited hardware.

Now, we can call `fit` on the tuner to start the hyperparameter sweep. This will return a `TuneAnalysis` dataclass, which will contain the best set of hyperparameters, as well as other information.

```python
ray.init(log_to_driver=False)
```

Output:

```text
2026-12-07 08:34:59,192	WARNING services.py:2272 -- WARNING: The object store is using /tmp/ray instead of /dev/shm because /dev/shm has only 67100672 bytes available. This will harm performance! You may be able to free up space by deleting files in /dev/shm. If you are inside a Docker container, you can increase /dev/shm size by passing '--shm-size=10.24gb' to 'docker run' (or add it to the run_options list in a Ray cluster config). Make sure to set this to more than 30% of available RAM.

2026-12-07 08:35:00,409	INFO worker.py:2025 -- Started a local Ray instance.

RayContext(dashboard_url='', python_version='3.13.18', ray_version='2.61.0', ray_commit='57eb4449db0fd947ffd304817e4e063bcf7adeb3')
```

```python
results = autotune.run_autotune(
    model_cls,
    data=adata,
    mode="min",
    metrics="validation_loss",
    search_space=search_space,
    num_samples=5,
    resources={"cpu": 10, "gpu": 1},
    ignore_reinit_error=True,
)
```

Output:

```text
INFO     Running autotune experiment scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7.

2026-12-07 08:35:00,959	INFO worker.py:1845 -- Calling ray.init() again after it has already been called.

<IPython.core.display.HTML object>
<IPython.core.display.HTML object>
2026-12-07 08:38:39,376	INFO tune.py:1007 -- Wrote the latest version of all result files and experiment state to '/tmp/tmpjlh6o4wk/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7' in 0.0034s.

2026-12-07 08:38:39,379	INFO tune.py:1039 -- Total run time: 218.28 seconds (218.06 seconds for the tuning loop).
```

```python
print(results.result_grid)
```

Output:

```text
ResultGrid<[
  Result(
    metrics={'validation_loss': 285.8534851074219},
    path='/tmp/tmpjlh6o4wk/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/_trainable_738e03c7_1_n_hidden=128,n_layers=1,max_epochs=100,lr=0.0006_2026-12-07_08-35-01',
    filesystem='local',
    checkpoint=None
  ),
  Result(
    metrics={'validation_loss': 284.44769287109375},
    path='/tmp/tmpjlh6o4wk/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/_trainable_ab6b565a_2_n_hidden=256,n_layers=3,max_epochs=100,lr=0.0025_2026-12-07_08-35-10',
    filesystem='local',
    checkpoint=None
  ),
  Result(
    metrics={'validation_loss': 285.184814453125},
    path='/tmp/tmpjlh6o4wk/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/_trainable_dbaa014e_3_n_hidden=128,n_layers=2,max_epochs=100,lr=0.0015_2026-12-07_08-36-06',
    filesystem='local',
    checkpoint=None
  ),
  Result(
    metrics={'validation_loss': 499.2536315917969},
    path='/tmp/tmpjlh6o4wk/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/_trainable_c41c7dd3_4_n_hidden=64,n_layers=2,max_epochs=100,lr=0.0004_2026-12-07_08-36-52',
    filesystem='local',
    checkpoint=None
  ),
  Result(
    metrics={'validation_loss': 284.8472900390625},
    path='/tmp/tmpjlh6o4wk/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/scvi_8120d5f9-a00b-4f16-a230-6e659a29bff7/_trainable_7943760b_5_n_hidden=256,n_layers=3,max_epochs=100,lr=0.0031_2026-12-07_08-37-52',
    filesystem='local',
    checkpoint=None
[output shortened]
```

## Monitoring progress with Tensorboard

Ray by default plots the metrics and results into tensorboard. It can be accessed usually under http://localhost:6006/ once the optimization is done

## Tuning over integration metrics with `scib-metrics`

Starting SCVI-Tools v1.3 we are now able to hyperparameter tune for optimal scib-metrics of any choice. 
This is currently works only for SCVI and SCANVI models. 

The idea in performing this is very much the same as before, we just need to select a metric that can be optimize from the pool of metrics that scib-metrics holds as seen in the following list:
"Silhouette label",
"Silhouette batch/BRAS",
"Isolated labels",
"Leiden NMI",
"Leiden ARI",
"KMeans NMI",
"KMeans ARI",
"cLISI",
"iLISI",
"KBET",
"Graph connectivity",
"PCR comparison",
"Batch correction",
"Bio conservation",
"Total"
The last 3 are the aggegative metrics that are average of the relevant group.

Those metrics are the columns names of the output result table of scib metrics. For all metrics, higher means better and range [0..1]. For more information about those metrics see the [scib-metric docs](https://scib-metrics.readthedocs.io/en/stable/)

Note that usually in order to compare bio conservation metrics we need to apply a semi supervised model.
Also note that in order to save run time we select a random number of cells to calculate the scib metrics. The default is 100 but it can be changed with the parameter scib_subsample_rows, like in the following example:
Here we apply the hyper parameter tuning for the same model in the previous example, while optimizing for global batch correction metric, see [here](https://scib.readthedocs.io/en/latest/api/scib.metrics.ilisi_graph.html))

```python
search_space_scib = {
    "model_params": {"n_hidden": tune.choice([64, 128, 256]), "n_layers": tune.choice([1, 2, 3])},
    "train_params": {"max_epochs": 100, "plan_kwargs": {"lr": tune.loguniform(1e-4, 1e-2)}},
}
```

```python
results_scib = autotune.run_autotune(
    model_cls,
    data=adata,
    metrics="Batch correction",
    mode="max",
    search_space=search_space_scib,
    num_samples=2,
    seed=0,
    scheduler="asha",
    searcher="hyperopt",
    resources={"cpu": 20, "gpu": 0},
    scib_subsample_rows=10000,
    ignore_reinit_error=True,
    solver="randomized",
)
```

Output:

```text
INFO     Running autotune experiment scvi_96ab31af-faff-4b20-9688-f9be9276d926.

2026-12-07 08:38:39,402	INFO worker.py:1845 -- Calling ray.init() again after it has already been called.

<IPython.core.display.HTML object>
<IPython.core.display.HTML object>
2026-12-07 08:41:48,772	INFO tune.py:1007 -- Wrote the latest version of all result files and experiment state to '/tmp/tmpjlh6o4wk/scvi_96ab31af-faff-4b20-9688-f9be9276d926/scvi_96ab31af-faff-4b20-9688-f9be9276d926' in 0.0026s.

2026-12-07 08:41:48,774	INFO tune.py:1039 -- Total run time: 189.30 seconds (189.29 seconds for the tuning loop).
```

The second run ended with a higher score. We can visualize the different UMAPs to see that indeed the 2nd choice gives a better integration for cell source than the other:

```python
model1 = scvi.model.SCVI(adata, n_hidden=128, n_layers=1)
model1.train(max_epochs=100, plan_kwargs={"lr": 0.0005})
adata.obsm["X_scVI1"] = model1.get_latent_representation()
```

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/100 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=100` reached.
```

```python
sc.pp.neighbors(adata, use_rep="X_scVI1")
sc.tl.umap(adata, min_dist=0.3)
sc.pl.umap(
    adata,
    color=["cell_type"],
    frameon=False,
)
sc.pl.umap(
    adata,
    color=["cell_source"],
    ncols=2,
    frameon=False,
)
```

Output:

```text
/tmp/ipykernel_383/1025918993.py:1: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep="X_scVI1")

[figure]
[figure]
```

```python
model2 = scvi.model.SCVI(adata, n_hidden=256, n_layers=3)
model2.train(max_epochs=100, plan_kwargs={"lr": 0.0025})
adata.obsm["X_scVI2"] = model2.get_latent_representation()
```

Output:

```text
GPU available: True (cuda), used: True

TPU available: False, using: 0 TPU cores

💡 Tip: For seamless cloud logging and experiment tracking, try installing [litlogger](https://pypi.org/project/litlogger/) to enable LitLogger, which logs metrics and artifacts automatically to the Lightning Experiments platform.

LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

/usr/local/lib/python3.13/site-packages/lightning/pytorch/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.
/usr/local/lib/python3.13/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=63` in the `DataLoader` to improve performance.

Training:   0%|          | 0/100 [00:00<?, ?it/s]
`Trainer.fit` stopped: `max_epochs=100` reached.
```

```python
sc.pp.neighbors(adata, use_rep="X_scVI2")
sc.tl.umap(adata, min_dist=0.3)
sc.pl.umap(
    adata,
    color=["cell_type"],
    frameon=False,
)
sc.pl.umap(
    adata,
    color=["cell_source"],
    ncols=2,
    frameon=False,
)
```

Output:

```text
/tmp/ipykernel_383/3960705328.py:1: FutureWarning: The argument use_rep is deprecated and will be removed in the future. Use `use` instead.
  sc.pp.neighbors(adata, use_rep="X_scVI2")

[figure]
[figure]
```

```python
# Manual Check:
from scib_metrics.benchmark import Benchmarker

bm = Benchmarker(
    adata,
    batch_key="cell_source",
    label_key="cell_type",
    embedding_obsm_keys=["X_pca", "X_scVI1", "X_scVI2"],
    n_jobs=-1,
)
bm.benchmark()
```

Output:

```text
/usr/local/lib/python3.13/site-packages/scib_metrics/benchmark/_core.py:197: FutureWarning: The argument mask_var is deprecated and will be removed in the future. Use `mask` instead.
  sc.tl.pca(self._adata, svd_solver=self._solver, mask_var=None)

Computing neighbors:   0%|          | 0/3 [00:00<?, ?it/s]
Computing neighbors:  33%|███▎      | 1/3 [00:01<00:02,  1.45s/it]
Computing neighbors:  67%|██████▋   | 2/3 [00:02<00:00,  1.01it/s]
Computing neighbors: 100%|██████████| 3/3 [00:02<00:00,  1.15it/s]
Computing neighbors: 100%|██████████| 3/3 [00:02<00:00,  1.06it/s]
Embeddings:   0%|          | 0/3 [00:00<?, ?it/s]
Metrics:   0%|          | 0/11 [00:00<?, ?it/s]

Metrics:   0%|          | 0/11 [00:00<?, ?it/s, Bio conservation: isolated_labels]

WARNING:jax._src.xla_bridge:An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.

Metrics:   9%|▉         | 1/11 [00:01<00:19,  1.93s/it, Bio conservation: isolated_labels]

Metrics:   9%|▉         | 1/11 [00:02<00:19,  1.93s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]

Metrics:  18%|█▊        | 2/11 [00:05<00:26,  3.00s/it, Bio conservation: nmi_ari_cluster_labels_kmeans]

Metrics:  18%|█▊        | 2/11 [00:06<00:26,  3.00s/it, Bio conservation: silhouette_label]

Metrics:  27%|██▋       | 3/11 [00:07<00:18,  2.37s/it, Bio conservation: silhouette_label]

Metrics:  27%|██▋       | 3/11 [00:07<00:18,  2.37s/it, Bio conservation: clisi_knn]

Metrics:  36%|███▋      | 4/11 [00:08<00:12,  1.78s/it, Bio conservation: clisi_knn]

Metrics:  36%|███▋      | 4/11 [00:08<00:12,  1.78s/it, Batch correction: bras]
[output shortened]
```

```python
bm.plot_results_table(min_max_scale=False)
```

Output:

```text
[figure]
<plottable.table.Table at 0x72faf80e4050>
```
