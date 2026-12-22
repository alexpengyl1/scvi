---
id: python-in-r-basics
title: reticulate 基础：在 R 里调用 Python 和 AnnData
category: r
class: -
zh: 要在 R 里调用 scvi-tools，先弄清 R 对象和 Python 对象怎么互相转换、怎么调用 Python 的函数、怎么把 Seurat 对象转成 AnnData
en: Before calling scvi-tools from R, learn how R and Python objects convert, how Python functions are called, and how a Seurat object becomes AnnData
input: 一个装有 scanpy 和 scvi-tools 的 conda 环境；R 里装有 reticulate、sceasy、anndata、Seurat
version: 页面未注明
tested: "no | 按任务要求没有运行 R"
sources:
  - references/tutorials/r/python_in_R.md
---

## 最小骨架

```r
# Step: load packages and point reticulate at the conda environment
# Input: name of the conda environment that has scanpy and scvi-tools
# Output: Python session bound to that environment
library(reticulate)
library(anndata)
library(sceasy)
library(Seurat)

use_condaenv("base", required = TRUE)   # "base" is the tutorial's environment name
py_config()
```

```r
# Step: convert between R and Python objects and call Python methods
# Input: an R list
# Output: a Python list, then an R object again
lst <- list(1, 2, 3)
py_lst <- r_to_py(lst)
print(class(py_lst))   # typeof() is always "environment"; class() shows the Python type
py_lst$append(5)       # Python's lst.append(5): the dot becomes $
py_lst$pop(0L)         # py_lst$pop(0) fails, a bare 0 is passed as a float
lst <- py_to_r(py_lst)
```

```r
# Step: import scanpy without automatic conversion, turn a Seurat object into AnnData
# Input: seurat_obj (Seurat object with raw counts)
# Output: adata (Python AnnData, counts in .X)
sc <- import('scanpy', convert = FALSE)
adata <- convertFormat(seurat_obj, from="seurat", to="anndata", main_layer="counts", drop_single_values=FALSE)
adata$obs$head()
head(py_to_r(adata$obs))
```

```r
# Step: switch to the R AnnDataR6 object to set a field
# Input: adata (Python AnnData)
# Output: adata (AnnDataR6) with layers["X_norm"]
class(adata)
adata <- py_to_r(adata)
X_norm <- sc$pp$normalize_total(adata, target_sum = 1e+09, inplace = FALSE)["X"]
adata$layers["X_norm"] <- X_norm
```

## 输出

| 调用 | 得到什么 | 通常存到 |
|---|---|---|
| `r_to_py(x)` | R 对象（向量、列表、数组、data frame、函数、基本类型）对应的 Python 对象 | 变量 |
| `py_to_r(x)` | 反方向的转换；`py_to_r(adata$obs)` 是 R 的 data frame，`py_to_r(adata)` 是 AnnDataR6 | 变量 |
| `import('scanpy', convert = FALSE)` | Python 模块，函数的返回值保持为 Python 对象 | `sc` |
| `convertFormat(..., from="seurat", to="anndata", main_layer="counts", drop_single_values=FALSE)` | Python 的 AnnData | `adata` |
| `class(obj)` | 对象的 Python 类型，或者 `AnnDataR6` | 打印 |

## 要点

- Python 对象的方法和属性用 `$` 取：`lst.append(5)` 写成 `lst$append(5)`，AnnData 的字段也一样（`adata$obs$head()`）（`tutorials/r/python_in_R.md`）。
- R 从 1 开始计数，Python 从 0 开始，取元素时要清楚手里是哪一种对象（`python_in_R.md`）。
- 传给 Python 函数的 R 对象会自动经过 `r_to_py()`。R 的 `0` 会被当成 float，需要整数时写 `0L` 或 `as.integer(0)`，否则报 `'float' object cannot be interpreted as an integer`（`python_in_R.md`）。
- `import(..., convert = FALSE)` 是有意的：结果保留 Python 格式，方便继续交给 Python（例如 scanpy）处理，类型转换也更明确、不容易混淆（`python_in_R.md`）。
- 任何 Python 对象的 `typeof()` 都是 `environment`，要看 Python 类型用 `class()`（`python_in_R.md`）。
- 加载了 R 的 anndata 包之后，要分清 Python 的 AnnData 和 R 的 AnnDataR6：用 `class()` 判断，用 `py_to_r()`、`r_to_py()` 互相转换。页面建议改字段时用 AnnDataR6；`adata$layers["X_norm"] <- ...` 这种写法只有在 AnnDataR6 上才好用（`python_in_R.md`）。
- Seurat 对象转 AnnData 用第三方包 sceasy 的 `convertFormat`（`python_in_R.md`）。

## 文档没说的

- `use_condaenv("base", required = TRUE)` 里的 `"base"` 是教程作者的环境；页面只说要指向分析用的 conda 环境。提醒：这台电脑上装 scvi-tools 1.5.3 的环境叫 `scvi-new`。
- `convertFormat` 的 `main_layer="counts"` 和 `drop_single_values=FALSE` 页面没有解释。
- 页面把 `target_sum = 1e+09` 那一步称为 CPM normalization，没有解释这个数值；这一步的用途只是演示怎样往 AnnData 里写字段。
- 页面没有显示 scvi-tools 的版本。session info 里是 R 4.3.3、reticulate 1.44.0、sceasy 0.0.7、R 包 anndata 0.8.0、Seurat 5.3.1，`py_config()` 显示 Python 3.11.7。
