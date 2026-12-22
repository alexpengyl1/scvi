<!-- source: https://docs.scvi-tools.org/en/latest/tutorials/notebooks/r/python_in_R.html -->
<!-- notebook: https://docs.scvi-tools.org/en/latest/_sources/tutorials/notebooks/r/python_in_R.ipynb -->
<!-- last run with scvi-tools: not shown on the page; converted 2026-12-22 -->
<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->
<!-- code only: headings and code cells of references/tutorials/r/python_in_R.md; prose and outputs removed -->

# Using Python in R with `reticulate`

## Import Libraries

```r
library(reticulate)
library(anndata)
library(sceasy)
library(Seurat)
library(SeuratData)
```

```r
use_condaenv("base", required = TRUE)
```

## Operating between Python and R

```r
lst <- list(1, 2, 3)
print(lst)
print(typeof(lst))
```

```r
py_lst <- r_to_py(lst)
print(py_lst)
print(typeof(py_lst))
print(class(py_lst))
```

```r
py_lst$append(5)
print(py_lst)
```

```r
# This will fail.
py_lst$pop(0)
```

```r
py_lst$pop(0L)
print(py_lst)
```

```r
lst <- py_to_r(py_lst)
print(lst)
```

## Import Python libraries

```r
py_config()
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

```r
adata <- convertFormat(pbmc, from="seurat", to="anndata", main_layer="counts", drop_single_values=FALSE)
adata
```

```r
adata$obs$head()
```

```r
class(adata$obs)
```

```r
head(py_to_r(adata$obs))
```

```r
class(adata)
```

```r
class(py_to_r(adata))
```

```r
# Convert adata object to R AnnDataR6 object.
adata <- py_to_r(adata)
```

```r
X_norm <- sc$pp$normalize_total(adata, target_sum = 1e+09, inplace = FALSE)["X"]
adata$layers["X_norm"] <- X_norm
```

```r
head(as.data.frame(adata$layers["X_norm"]))
```

## Session Info

```r
sI <- sessionInfo()
sI$loadedOnly <- NULL
print(sI, locale=FALSE)
```
