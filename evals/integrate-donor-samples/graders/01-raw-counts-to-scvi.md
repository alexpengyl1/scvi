---
type: llm
focus: trace
weight: 1
---

integrate_scvi.py gives scVI raw counts: setup_anndata is called with a layer that holds the counts saved before any normalisation, or .X is never normalised before setup_anndata.
