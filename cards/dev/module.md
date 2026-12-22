---
id: module
title: 写一个 module：inference、generative、loss 和 LossOutput
category: dev
class: scvi.module.base.BaseModuleClass
zh: 想读懂 scVI 这类模型内部怎么算（编码、解码、损失），或者要自己写一个新概率模型的 module
en: To read how a model like scVI computes inside (encoding, decoding, loss), or to write the module of a new probabilistic model
input: dataloader 给出的张量字典，键是 REGISTRY_KEYS 里的名字（count 是 REGISTRY_KEYS.X_KEY）；定义 module 本身不需要数据
version: 1.5.2
tested: "yes | scvi-tools 1.5.3：骨架里的 MyNeuralNet 和 MyModule 定义并实例化（页面做到这一步），页面的 MyPyroModule 也原样定义并实例化；另外用 scvi.data.synthetic_iid() 的一个 16 细胞 minibatch 跑了一次 MyModule 的前向计算，并把它包进模型类训练了 2 轮，这两步页面没有"
sources:
  - references/tutorials/dev/module_user_guide.md
---

## 最小骨架

```python
# Step: imports
# Input: none
# Output: names used below
import torch
from scvi import REGISTRY_KEYS
from scvi.module.base import BaseModuleClass, LossOutput, auto_move_data
from torch.distributions import NegativeBinomial, Normal
from torch.distributions import kl_divergence as kl
```

```python
# Step: one-hidden-layer network used for the decoder and the two encoders
# Input: n_input, n_output, link_var ("exp", "none" or "softmax")
# Output: MyNeuralNet
class MyNeuralNet(torch.nn.Module):
    def __init__(self, n_input, n_output, link_var):
        super().__init__()
        self.neural_net = torch.nn.Sequential(
            torch.nn.Linear(n_input, 128), torch.nn.ReLU(), torch.nn.Linear(128, n_output),
        )
        self.transformation = None
        if link_var == "softmax":
            self.transformation = torch.nn.Softmax(dim=-1)
        elif link_var == "exp":
            self.transformation = torch.exp

    def forward(self, x):
        output = self.neural_net(x)
        if self.transformation:
            output = self.transformation(output)
        return output
```

```python
# Step: the module, a simplified scVI
# Input: tensors, the dict a dataloader yields
# Output: MyModule with inference, generative and loss
class MyModule(BaseModuleClass):
    def __init__(self, n_input, n_latent=10):
        super().__init__()
        self.decoder = MyNeuralNet(n_latent, n_input, "softmax")
        self.log_theta = torch.nn.Parameter(torch.randn(n_input))
        self.mean_encoder = MyNeuralNet(n_input, n_latent, "none")
        self.var_encoder = MyNeuralNet(n_input, n_latent, "exp")

    def _get_inference_input(self, tensors):
        return {"x": tensors[REGISTRY_KEYS.X_KEY]}

    @auto_move_data
    def inference(self, x):
        x_ = torch.log1p(x)
        qz_m = self.mean_encoder(x_)
        qz_v = self.var_encoder(x_)
        z = Normal(qz_m, torch.sqrt(qz_v)).rsample()
        return {"qz_m": qz_m, "qz_v": qz_v, "z": z}

    def _get_generative_input(self, tensors, inference_outputs):
        return {
            "z": inference_outputs["z"],
            "library": torch.sum(tensors[REGISTRY_KEYS.X_KEY], dim=1, keepdim=True),
        }

    @auto_move_data
    def generative(self, z, library):
        px_scale = self.decoder(z)
        px_rate = library * px_scale
        theta = torch.exp(self.log_theta)
        return {"px_scale": px_scale, "theta": theta, "px_rate": px_rate}

    def loss(self, tensors, inference_outputs, generative_outputs) -> LossOutput:
        x = tensors[REGISTRY_KEYS.X_KEY]
        px_rate, theta = generative_outputs["px_rate"], generative_outputs["theta"]
        qz_m, qz_v = inference_outputs["qz_m"], inference_outputs["qz_v"]
        nb_logits = (px_rate + 1e-4).log() - (theta + 1e-4).log()
        log_lik = NegativeBinomial(total_count=theta, logits=nb_logits).log_prob(x).sum(dim=-1)
        prior_dist = Normal(torch.zeros_like(qz_m), torch.ones_like(qz_v))
        var_post_dist = Normal(qz_m, torch.sqrt(qz_v))
        kl_divergence = kl(var_post_dist, prior_dist).sum(dim=1)
        elbo = log_lik - kl_divergence
        loss = torch.mean(-elbo)
        return LossOutput(loss=loss, reconstruction_loss=-log_lik, kl_local=kl_divergence, kl_global=0.0)


MyModule(100, 10)
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `module._get_inference_input(tensors)` | 从登记的张量里挑出 inference 要用的：`{"x": ...}` | 传给 `inference` |
| `module.inference(x)` | 变分分布的参数 `qz_m`、`qz_v` 和一个样本 `z` | `inference_outputs` |
| `module._get_generative_input(tensors, inference_outputs)` | `z` 和 `library`（count 按细胞求和） | 传给 `generative` |
| `module.generative(z, library)` | 似然的参数 `px_scale`、`theta`、`px_rate` | `generative_outputs` |
| `module.loss(tensors, inference_outputs, generative_outputs)` | `LossOutput`：`loss`、`reconstruction_loss`、`kl_local`、`kl_global` | 交给 `Trainer` 求梯度 |
| `module(tensors)` | 依次做上面几步，返回 `(inference_outputs, generative_outputs, LossOutput)`（实测） | 训练的每一步 |

## 要点

- 一个方法由两部分组成：生成模型（尽量贴近数据的分布，并用有意义的隐变量概括数据）和推断方法（根据数据去猜隐变量或模型参数）（`tutorials/dev/module_user_guide.md`）。
- 继承 `BaseModuleClass` 必须实现 `_get_inference_input`、`inference`、`_get_generative_input`、`generative`、`loss`，`sample` 可选。`forward` 已经写好：inference，然后 generative，然后 loss；`Trainer` 再对 loss 求梯度、更新模型和推断的参数（`module_user_guide.md`）。
- `loss` 返回 `LossOutput`，这个数据类装着 loss 和计算 loss 用到的张量。AEVB 常用的键是重构损失和 KL 散度，其他损失项放在 `extra_metrics`（`module_user_guide.md`）。
- 这个简化版的模型：`z ~ Normal(0, I)`，`x ~ NegativeBinomial(l · f(z), θ)`，`f` 把隐空间映射到基因表达的单纯形，`l` 是细胞的 UMI 总数，当作观测值，`θ` 是每个基因的离散度。优化的下界是 `E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))`（`module_user_guide.md`）。
- 编码器的输入先取 `log1p`，为了数值稳定；`rsample()` 就是重参数化技巧（`module_user_guide.md` 的代码注释）。
- PyTorch 的负二项分布用另一种参数化，所以代码先换算出 `nb_logits`。scvi-tools 自带这个换算，页面为了演示用的是 PyTorch 的写法（`module_user_guide.md` 的代码注释）。
- 两种后端：原生 PyTorch（大多数模型用它；目标函数容易写出来，或者需要专门的变分推断步骤时合适）和 Pyro（大型层次贝叶斯模型，或者推断有现成套路如 ADVI、VAE 时合适）。Pyro 版继承 `PyroBaseModuleClass`，只写 `_get_fn_args_from_batch`（静态方法）、`model`、`guide`，不用自己写 ELBO 和重参数化（`module_user_guide.md`）。

## 文档没说的

- 骨架去掉了页面代码里的类型标注、docstring 和注释，把几行合并了，计算没有改。
- 页面只实例化了 `MyModule(100, 10)`，没有喂数据，也没有训练。实测（1.5.3）：`module(tensors)` 返回三元组；`LossOutput` 把 `reconstruction_loss`、`kl_local`、`kl_global` 各存成一个字典（如 `{"reconstruction_loss": tensor}`），另有 `reconstruction_loss_sum`、`kl_local_sum`、`kl_global_sum`、`n_obs_minibatch`、`extra_metrics`，以及 `classification_loss`、`logits`、`true_labels` 三个字段。
- 实测（1.5.3）：把 `MyModule` 放进一个继承 `UnsupervisedTrainingMixin, BaseModelClass` 的模型类（写法见 `tutorials/dev/model_user_guide.md`），用默认的 `train()` 能训练，`history` 里有 `elbo_train`、`reconstruction_loss_train`、`kl_local_train`、`kl_global_train`、`train_loss`。
- 这个简化版没有批次和协变量，隐藏层固定为 128 个节点；页面只说它仅供教学。
- 页面没有解释 `1e-4` 这个加在 log 里的常数、`var_encoder` 用 `exp` 作输出、`log_theta` 用 `torch.randn` 初始化。
- Pyro 版的例子写的是 `MyPyroModule(10, 100)`，而参数顺序是 `(n_input, n_latent)`，也就是 10 个基因、100 维隐变量，和 `MyModule(100, 10)` 相反。`guide` 的第二个参数叫 `log_library`，`_get_fn_args_from_batch` 传进来的是没有取 log 的 `library`。页面没有说明。实测：用 `MyPyroModule(n_vars, 10)` 跑一步 `pyro.infer.SVI` 能算出 loss。
