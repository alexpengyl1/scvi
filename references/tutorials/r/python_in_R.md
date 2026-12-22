<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/r/python_in_R.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/r/python_in_R.ipynb -->
<!-- last run with scvi-tools: not shown on the page; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
# Using Python in R with `reticulate`

In this tutorial, we will demonstrate how to perform basic Python operations in R using the library `reticulate`. This includes converting between R and Python dataframe objects and running python functions. Since `scvi-tools` is written in Python, such an interface is necessary to take advantage of these models within the R environment.

## Import Libraries

```r
library(reticulate)
library(anndata)
library(sceasy)
library(Seurat)
library(SeuratData)
```

Before we use reticulate, we will need to point it to the correct conda env we use for the analysis

```r
use_condaenv("base", required = TRUE)
```

## Operating between Python and R

First, we will create a dummy list, and convert between R and Python. Note that R is 1-indexed while Python is 0-indexed, so when retrieiving elements the user should be conscious of what kind of object they are operating on.

```r
lst <- list(1, 2, 3)
print(lst)
print(typeof(lst))
```

Output:

```text
[[1]]
[1] 1

[[2]]
[1] 2

[[3]]
[1] 3

[1] "list"
```

We will convert this R list to a Python list via a function provided by the `reticulate` library called `r_to_py()`. This works for various fundamental R types like vectors, lists, arrays, data frames, functions, and primitives. Any python object will have `typeof(obj)` as `environment`. To see the Python type, we can call `class(obj)` instead.

```r
py_lst <- r_to_py(lst)
print(py_lst)
print(typeof(py_lst))
print(class(py_lst))
```

Output:

```text
[1.0, 2.0, 3.0]
[1] "environment"
[1] "python.builtin.list"   "python.builtin.object"
```

We can call instance functions of a Python object by replacing the usual dot notation with `$` instead. So something like `lst.append(5)` would become `lst$append(5)`.

```r
py_lst$append(5)
print(py_lst)
```

Output:

```text
None
[1.0, 2.0, 3.0, 5.0]
```

Note, arguments passed into these functions can either be Python or R objects. R objects passed in as arguments will automatically converted to the corresponding Python type via the `r_to_py()` function. However, this can sometimes result in unexpected results. For example, `0` in R will be automatically inferred as a float, which can result in an error when trying to pop an element below. We workaround this by explictly casting the R term to an integer with `as.integer(0)` or using the `0L` syntax, which results in the proper type conversion.

```r
# This will fail.
py_lst$pop(0)
```

Output:

```text
ERROR: 'float' object cannot be interpreted as an integer
```

```r
py_lst$pop(0L)
print(py_lst)
```

Output:

```text
1.0
[2.0, 3.0, 5.0]
```

Finally, we will convert back into an R list with the function `py_to_r()` which executes the inverse of `r_to_py()`.

```r
lst <- py_to_r(py_lst)
print(lst)
```

Output:

```text
[1] 2 3 5
```

## Import Python libraries

Now, we load the scanpy library via reticulate using the `import()` function. The `convert` boolean argument determines whether the output of Python functions is automatically converted to an R object equivalent via the `py_to_r()` function. Here, we set it to `FALSE` intentionally since often times we would like to retain the Python format for further manipulation in Python (e.g. with scanpy). Additionally, this keeps data type conversion more explicit, avoiding type confusion.

```r
py_config()
```

Output:

```text
python:         /opt/anaconda3/bin/python
libpython:      /opt/anaconda3/lib/libpython3.11.so
pythonhome:     /opt/anaconda3:/opt/anaconda3
version:        3.11.7 (main, Dec 15 2023, 18:12:31) [GCC 11.2.0]
numpy:          /opt/anaconda3/lib/python3.11/site-packages/numpy
numpy_version:  1.26.4

NOTE: Python version was forced by use_python() function
```

```r
sc <- import('scanpy', convert = FALSE)
```

## Load Dataset with SeuratData

```r
data("pbmc3k")
pbmc <- pbmc3k
```

```r
pbmc
```

In order to make use of `scvi-tools`, we use a third-party library called `sceasy` to convert the SeuratObject into an AnnData object, the primary format used by `scanpy` and `scvi-tools`.

```r
adata <- convertFormat(pbmc, from="seurat", to="anndata", main_layer="counts", drop_single_values=FALSE)
adata
```

Output:

```text
AnnData object with n_obs × n_vars = 2700 × 13714
    obs: 'orig.ident', 'nCount_RNA', 'nFeature_RNA', 'seurat_annotations'
    var: 'name'
```

We can access the AnnData fields in the same way we call instance functions, with the `$` syntax.

```r
adata$obs$head()
```

Output:

```text
               orig.ident  nCount_RNA  nFeature_RNA seurat_annotations
AAACATACAACCAC     pbmc3k      2419.0           779       Memory CD4 T
AAACATTGAGCTAC     pbmc3k      4903.0          1352                  B
AAACATTGATCAGC     pbmc3k      3147.0          1129       Memory CD4 T
AAACCGTGCTTCCG     pbmc3k      2639.0           960         CD14+ Mono
AAACCGTGTATGCG     pbmc3k       980.0           521                 NK
```

```r
class(adata$obs)
```

Output:

```text
[1] "pandas.core.frame.DataFrame"        "pandas.core.generic.NDFrame"
[3] "pandas.core.base.PandasObject"      "pandas.core.accessor.DirNamesMixin"
[5] "pandas.core.indexing.IndexingMixin" "pandas.core.arraylike.OpsMixin"
[7] "python.builtin.object"
```

```r
head(py_to_r(adata$obs))
```

Output:

```text
               orig.ident nCount_RNA nFeature_RNA seurat_annotations
AAACATACAACCAC pbmc3k     2419        779         Memory CD4 T
AAACATTGAGCTAC pbmc3k     4903       1352         B
AAACATTGATCAGC pbmc3k     3147       1129         Memory CD4 T
AAACCGTGCTTCCG pbmc3k     2639        960         CD14+ Mono
AAACCGTGTATGCG pbmc3k      980        521         NK
AAACGCACTGGTAC pbmc3k     2163        781         Memory CD4 T
```

Above, we loaded the `anndata` R library. It is important to know when dealing with a Python AnnData object and an R AnnDataR6 Object. We can distinguish these by using the `class()` method, then using the `py_to_r(), r_to_py()` functions to interoperate between the two. Generally, it is recommended to use the R AnnDataR6 object to manipulate fields.

```r
class(adata)
```

Output:

```text
[1] "anndata._core.anndata.AnnData" "python.builtin.object"
```

```r
class(py_to_r(adata))
```

Output:

```text
[1] "AnnDataR6" "R6"
```

```r
# Convert adata object to R AnnDataR6 object.
adata <- py_to_r(adata)
```

We can set fields in the AnnData object using the `$` syntax. Here, we run CPM normalization using scanpy and save it to a new layer in the AnnData object. For the sake of demonstration, we do not use the inplace update option that scanpy provides. Note, this only works well if using the AnnDataR6 object.

```r
X_norm <- sc$pp$normalize_total(adata, target_sum = 1e+09, inplace = FALSE)["X"]
adata$layers["X_norm"] <- X_norm
```

```r
head(as.data.frame(adata$layers["X_norm"]))
```

Output:

```text
               AL627309.1 AP006222.2 RP11-206L10.2 RP11-206L10.9 LINC00115
AAACATACAACCAC 0          0          0             0             0
AAACATTGAGCTAC 0          0          0             0             0
AAACATTGATCAGC 0          0          0             0             0
AAACCGTGCTTCCG 0          0          0             0             0
AAACCGTGTATGCG 0          0          0             0             0
AAACGCACTGGTAC 0          0          0             0             0
               NOC2L KLHL17 PLEKHN1 RP11-54O7.17 HES4 ⋯ MT-ND4L  MT-ND4
AAACATACAACCAC 0     0      0       0            0    ⋯      0.0 4133939.6
AAACATTGAGCTAC 0     0      0       0            0    ⋯      0.0 6730573.1
AAACATTGATCAGC 0     0      0       0            0    ⋯      0.0  953288.8
AAACCGTGCTTCCG 0     0      0       0            0    ⋯ 378931.4 1136794.2
AAACCGTGTATGCG 0     0      0       0            0    ⋯      0.0       0.0
AAACGCACTGGTAC 0     0      0       0            0    ⋯      0.0 1849283.4
               MT-ND5    MT-ND6 MT-CYB    AC145212.1 AL592183.1 AL354822.1
AAACATACAACCAC  413394.0 0      1653575.9 0               0.0   0
AAACATTGAGCTAC  203956.8 0      1631654.1 0          203956.8   0
AAACATTGATCAGC  635525.9 0      1271051.8 0               0.0   0
AAACCGTGCTTCCG  757862.8 0       757862.8 0               0.0   0
AAACCGTGTATGCG 2040816.3 0      1020408.2 0               0.0   0
AAACGCACTGGTAC       0.0 0      1386962.6 0               0.0   0
               PNRC2.1 SRSF10.1
AAACATACAACCAC 0       0
AAACATTGAGCTAC 0       0
AAACATTGATCAGC 0       0
AAACCGTGCTTCCG 0       0
AAACCGTGTATGCG 0       0
AAACGCACTGGTAC 0       0
```

Now you should be comfortable interoperating between R and Python. Once you configure your AnnData object to contain all the necessary fields for your model of choice, you can intialize and train with the AnnData object. Visit our tutorials page for examples of running `scvi-tools` in R.

## Session Info

```r
sI <- sessionInfo()
sI$loadedOnly <- NULL
print(sI, locale=FALSE)
```

Output:

```text
R version 4.3.3 (2024-02-29)
Platform: x86_64-pc-linux-gnu (64-bit)
Running under: Ubuntu 24.04.3 LTS

Matrix products: default
BLAS:   /usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0
LAPACK: /opt/anaconda3/lib/libmkl_rt.so.2;  LAPACK version 3.10.1

attached base packages:
[1] stats     graphics  grDevices utils     datasets  methods   base

other attached packages:
 [1] stxBrain.SeuratData_0.1.2 pbmc3k.SeuratData_3.1.4
 [3] ifnb.SeuratData_3.0.0     SeuratData_0.2.2.9002
 [5] Seurat_5.3.1              SeuratObject_5.2.0
 [7] sp_2.2-0                  sceasy_0.0.7
 [9] anndata_0.8.0             reticulate_1.44.0
```
