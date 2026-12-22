---
id: model-class
title: 写一个模型类：BaseModelClass、mixin、train、save / load、外部划分索引
category: dev
class: scvi.model.base.BaseModelClass
zh: 要把一个 module 包成像 scvi.model.SCVI 那样能 setup_anndata、train、save、load、取结果的模型类，或者想自己指定哪些细胞进训练集、验证集、测试集
en: To wrap a module into a model class with setup_anndata, train, save, load and query methods like scvi.model.SCVI, or to fix which cells go into the training, validation and test sets
input: AnnData，count 在 .X 或某个 layer，obs 里有批次列；例子用 scvi.data.synthetic_iid()
version: 1.5.2
tested: "yes | scvi.data.synthetic_iid()，scvi-tools 1.5.3：骨架各块按顺序跑通（训练轮数在测试里减到 2 或 3）；页面不带 VAEMixin 的第一版类、两个 manager store、_validate_anndata 的重放也按页面跑过"
sources:
  - references/tutorials/dev/model_user_guide.md
---

## 最小骨架

```python
# Step: imports and parameters
# Input: none
# Output: names used below
from anndata import AnnData
from scvi import REGISTRY_KEYS
from scvi.data import AnnDataManager
from scvi.data.fields import (
    CategoricalJointObsField, CategoricalObsField, LayerField,
    NumericalJointObsField, NumericalObsField,
)
from scvi.model.base import BaseModelClass, UnsupervisedTrainingMixin, VAEMixin
from scvi.module import VAE

BATCH_KEY = "batch"
MODEL_DIR = "saved_model"
```

```python
# Step: the model class (a simple version of scvi.model.SCVI)
# Input: none
# Output: SCVI class with setup_anndata, train, save, load and the VAEMixin queries
class SCVI(VAEMixin, UnsupervisedTrainingMixin, BaseModelClass):
    def __init__(self, adata: AnnData, n_latent: int = 10, **model_kwargs):
        super().__init__(adata)
        self.module = VAE(
            n_input=self.summary_stats["n_vars"],
            n_batch=self.summary_stats["n_batch"],
            n_latent=n_latent,
            **model_kwargs,
        )
        self._model_summary_string = (
            f"SCVI Model with the following params: \nn_latent: {n_latent}"
        )
        self.init_params_ = self._get_init_params(locals())

    @classmethod
    def setup_anndata(cls, adata: AnnData, batch_key: str | None = None, layer: str | None = None, **kwargs):
        setup_method_args = cls._get_setup_method_args(**locals())
        anndata_fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
            CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            # Dummy fields required for VAE class.
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, None),
            NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, None, required=False),
            CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, None),
            NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, None),
        ]
        adata_manager = AnnDataManager(fields=anndata_fields, setup_method_args=setup_method_args)
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)
```

```python
# Step: register, build, train, query, save and load
# Input: adata with counts in .X and obs[BATCH_KEY]
# Output: latent, model saved in MODEL_DIR and loaded again
SCVI.setup_anndata(adata, batch_key=BATCH_KEY)
model = SCVI(adata)
model.train(10)
latent = model.get_latent_representation()
model.save(MODEL_DIR, save_anndata=True)
model = SCVI.load(MODEL_DIR)
```

```python
# Step: train on your own split instead of train_size
# Input: train_ind, valid_ind, test_ind: integer index arrays, no overlap, together covering all cells
# Output: model trained on exactly those cells
model.train(
    datasplitter_kwargs={
        "external_indexing": [train_ind, valid_ind, test_ind]
    },
)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `SCVI.setup_anndata(adata, batch_key=...)` | 一个 `AnnDataManager`，建模型时按 adata 的 UUID 取回 | 类的 `_setup_adata_manager_store`，键是 `adata.uns["_scvi_uuid"]` |
| `model.train(...)` | 训练好的 module；方法来自 `UnsupervisedTrainingMixin` | `model.history` |
| `model.get_latent_representation()` | 每个细胞的潜空间表示；方法来自 `VAEMixin` | 返回的数组 |
| `model.get_elbo()`、`model.get_marginal_ll()`、`model.get_reconstruction_error()` | `VAEMixin` 的另外三个方法 | 返回值 |
| `model.save(MODEL_DIR, save_anndata=True)` | module 权重、登记信息、名字以下划线结尾的属性；加上 adata | `MODEL_DIR/model.pt`、`MODEL_DIR/adata.h5ad`（实测） |
| `SCVI.load(MODEL_DIR)` | 读回的模型；adata 存在一起时不用再传 | `model` |

## 要点

- 模型类把建 module、训练、训练后查询后验这几件事包成一个接口。约定把高层的对象叫 model，底层的叫 module（`tutorials/dev/model_user_guide.md`）。
- `__init__` 里要做三件事：给 `self.module` 赋值；写 `self._model_summary_string`（打印模型时用）；`self.init_params_ = self._get_init_params(locals())`（记下初始化参数，保存和读回靠它）。建 module 要用的数从 `self.summary_stats` 取。一般只把最要紧的参数露给用户，其余经 `model_kwargs` 传（`model_user_guide.md`）。
- `BaseModelClass` 自己没有 `train`，它由 `UnsupervisedTrainingMixin` 提供，里面依次是 `DataSplitter`（划分数据、给出 dataloader）、`TrainingPlan`（优化器和学习率调度、训练步和验证步、记录 ELBO 等指标）、`TrainRunner`（包了一层 Lightning 的 `Trainer`）。需要多个优化器或复杂的训练方案时自己写 `TrainingPlan`；也可以重写 `train` 加功能，例如 TOTALVI 的早停（`model_user_guide.md`）。
- 取结果的方法固定三步：`self._validate_anndata(adata)`，`self._make_dataloader(...)`，逐批送进 module 取出要的张量。`_validate_anndata` 在传入新 adata 时检查它的结构和训练数据是否等价，允许缺少某些类别（例如训练时有批次 A、B、C，新数据只有 B、C）（`model_user_guide.md` 的 Note）。约定是 module 的代码尽量少，后验的加工都放在模型类的方法里。
- 每个 adata 对应一个 `AnnDataManager`。`setup_anndata` 建的放在 `_setup_adata_manager_store`；模型实例用过的放在 `_per_instance_manager_store`（先按模型实例的 UUID，再按 adata 的 UUID）。`adata.uns["_scvi_manager_uuid"]` 和取到的 manager 对不上时，`_validate_anndata` 会在 adata 上重放登记，所以两个模型可以交替使用同一个 adata（`model_user_guide.md`）。
- 外部索引是三个整数索引数组 `[train, valid, test]`：train 必须有，valid 和 test 可以留空或写 None；不能有重复，并且要覆盖全部数据；用了它就不看 `train_size` 和 `validation_size`。两种写法实际相同：先建 `DataSplitter`，或者直接写 `model.train(datasplitter_kwargs={"external_indexing": [...]})`。页面给的理由是可重复性，以及提高稀有细胞类型的比例让模型更快收敛，这在计算预算有限时有用（`model_user_guide.md`）。
- `VAEMixin` 的方法写得足够通用，对自己写的 VAE 也适用：`get_elbo`、`get_marginal_ll`、`get_reconstruction_error`、`get_latent_representation`（`model_user_guide.md`）。

## 文档没说的

- 骨架把页面里 `setup_anndata` 的签名写成了一行，并去掉了类的 docstring，其余和页面一致。
- 页面里 `BaseModelClass` 的草图、`train` 的伪代码、`VAEMixin` 的概览和第一种外部索引的写法都是示意，不能直接运行（实测，1.5.3）：草图里的 `adata.uns["_scvi"]` 在登记后的 adata 里不存在，`uns` 里只有 `_scvi_uuid` 和 `_scvi_manager_uuid`；`DataSplitter(external_indexing=[...])` 报缺少 `adata_manager`；正文说的 `scvi.lightning.TrainingPlan` 现在是 `scvi.train.TrainingPlan`，`import scvi.lightning` 报 `ModuleNotFoundError`。
- 外部索引（实测，1.5.3）：页面例子里的 `test_ind=np.array(None)` 报 `TypeError: iteration over a 0-d array`，要写 `None`。三组索引没有覆盖全部细胞时，`train` 抛出 `Warning: There are missing indices please fix or remove those lines`，这是当作异常抛出的，训练不会开始。train 和 valid 有重叠时报 `ValueError`。同时写 `train_size=0.5` 不起作用。训练后用 `model.train_indices`、`model.validation_indices`、`model.test_indices` 核对实际的划分。
- 外部索引的第一种写法能跑的形式是 `data_splitter = DataSplitter(model.adata_manager, external_indexing=[...])`，然后 `model.train(max_epochs=1, datamodule=data_splitter)`（实测；页面写的变量名前后不一致）。自带的 `scvi.model.SCVI` 用 `datasplitter_kwargs` 的写法同样可以（实测）。
- 页面说 `scvi.data.synthetic_iid()` 返回的对象已经跑过 `setup_anndata()`；实测 1.5.3 里新生成的对象没有任何 `_scvi` 字段，页面自己的输出也是这样。
- 页面没有解释注释里说的四个 “Dummy fields” 为什么是 `VAE` 必需的。`model.train(10)` 和 `max_epochs=20` 只是演示用的轮数。
- 实测：不带 `VAEMixin` 的那一版调用 `get_latent_representation()` 报 `AttributeError`，和页面一致。
