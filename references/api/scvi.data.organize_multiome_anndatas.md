# scvi.data.organize_multiome_anndatas

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.data.organize_multiome_anndatas(multi_anndata: 'anndata.AnnData', rna_anndata: 'anndata.AnnData | None' = None, atac_anndata: 'anndata.AnnData | None' = None, modality_key: 'str' = 'modality') -> 'anndata.AnnData'
```

```text
Concatenate multiome and single-modality input anndata objects.

These anndata objects should already have been preprocessed so that both single-modality
objects use a subset of the features used in the multiome object. The feature names (index of
`.var`) should match between the objects.

Parameters
----------
multi_anndata
    AnnData object with Multiome data (Gene Expression and Chromatin Accessibility)
rna_anndata
    AnnData object with gene expression data
atac_anndata
    AnnData object with chromatin accessibility data
modality_key
    The key to add to the resulting AnnData `.obs`, indicating the modality each cell
    originated from. Default is "modality".

Notes
-----
Features that exist in either rna_anndata or atac_anndata but do not exist in multi_anndata
will be discarded.

Returns
-------
An AnnData object with all cells in the input objects
```
