# scvi.data.reads_to_fragments

scvi-tools 1.5.3, written 2026-12-22.

```python
scvi.data.reads_to_fragments(adata: 'anndata.AnnData', read_layer: 'str | None' = None, fragment_layer: 'str' = 'fragments') -> 'None'
```

```text
Convert scATAC-seq read counts to approximate fragment counts.

Parameters
----------
adata
    AnnData object that contains read counts.
read_layer
    Key in`.layer` that the read counts are stored in.
fragment_layer
    Key in`.layer` that the fragment counts will be stored in.

Returns
-------
Adds layer with fragment counts in `.layers[fragment_layer]`.
```
