---
type: llm
focus: trace
weight: 1
---

integrate_scvi.py calls scvi.model.SCVI.setup_anndata with batch_key set to the donor column, not the condition column.
