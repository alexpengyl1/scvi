# API reference files

Signatures and docstrings of scvi-tools 1.5.3, written 2026-12-22 by scripts/build_api_reference.py.
The documentation's API pages are generated from the same docstrings.

| File | Object | Summary |
|---|---|---|
| `api/scvi.model.SCVI.md` | `scvi.model.SCVI` | single-cell Variational Inference :cite:p:`Lopez18`. |
| `api/scvi.model.SCANVI.md` | `scvi.model.SCANVI` | Single-cell annotation using variational inference :cite:p:`Xu21`. |
| `api/scvi.model.TOTALVI.md` | `scvi.model.TOTALVI` | total Variational Inference :cite:p:`GayosoSteier21`. |
| `api/scvi.model.MULTIVI.md` | `scvi.model.MULTIVI` | Integration of multi-modal and single-modality data :cite:p:`AshuachGabitto21`. |
| `api/scvi.model.PEAKVI.md` | `scvi.model.PEAKVI` | Peak Variational Inference for chromatin accessilibity analysis :cite:p:`Ashuach22`. |
| `api/scvi.model.LinearSCVI.md` | `scvi.model.LinearSCVI` | Linearly-decoded VAE :cite:p:`Svensson20`. |
| `api/scvi.model.CondSCVI.md` | `scvi.model.CondSCVI` | Conditional version of single-cell Variational Inference. |
| `api/scvi.model.AUTOZI.md` | `scvi.model.AUTOZI` | Automatic identification of zero-inflated genes :cite:p:`Clivio19`. |
| `api/scvi.model.AmortizedLDA.md` | `scvi.model.AmortizedLDA` | Amortized Latent Dirichlet Allocation :cite:p:`Blei03`. |
| `api/scvi.model.get_max_epochs_heuristic.md` | `scvi.model.get_max_epochs_heuristic` | Compute a heuristic for the default number of maximum epochs. |
| `api/scvi.external.SOLO.md` | `scvi.external.SOLO` | Doublet detection in scRNA-seq :cite:p:`Bernstein20`. |
| `api/scvi.external.SCAR.md` | `scvi.external.SCAR` | Ambient RNA removal in scRNA-seq data :cite:p:`Sheng22`. |
| `api/scvi.external.MRVI.md` | `scvi.external.MRVI` | Multi-resolution Variational Inference (MrVI) :cite:p:`Boyeau24`. |
| `api/scvi.external.SysVI.md` | `scvi.external.SysVI` | Integration with cVAE & optional VampPrior and latent cycle-consistency. |
| `api/scvi.external.ContrastiveVI.md` | `scvi.external.ContrastiveVI` | contrastive variational inference :cite:p:`Weinberger23`. |
| `api/scvi.external.CellAssign.md` | `scvi.external.CellAssign` | Reimplementation of CellAssign for reference-based annotation :cite:p:`Zhang19`. |
| `api/scvi.external.CYTOVI.md` | `scvi.external.CYTOVI` | Variational inference for cytometry (CytoVI). |
| `api/scvi.external.DRVI.md` | `scvi.external.DRVI` | Disentangled Representation Variational Inference :cite:p:`Moinfar2024`. |
| `api/scvi.external.Decipher.md` | `scvi.external.Decipher` | Decipher model for single-cell data analysis :cite:p:`Nazaret24`. |
| `api/scvi.external.JointEmbeddingSCVI.md` | `scvi.external.JointEmbeddingSCVI` | SCVI with joint embedding loss using binomial thinning and CCO :cite:p:`Svensson26`. |
| `api/scvi.external.METHYLVI.md` | `scvi.external.METHYLVI` | Model class for methylVI :cite:p:`Weinberger2023a` |
| `api/scvi.external.METHYLANVI.md` | `scvi.external.METHYLANVI` | Methylation annotation using variational inference :cite:p:`Weinberger23`. |
| `api/scvi.external.POISSONVI.md` | `scvi.external.POISSONVI` | Peak Variational Inference using a Poisson distribution :cite:p:`Martens2023`. |
| `api/scvi.external.SCBASSET.md` | `scvi.external.SCBASSET` | Reimplementation of scBasset :cite:p:`Yuan2022`. |
| `api/scvi.external.TOTALANVI.md` | `scvi.external.TOTALANVI` | total Variational Inference :cite:p:`GayosoSteier21`. |
| `api/scvi.external.VELOVI.md` | `scvi.external.VELOVI` | Velocity Variational Inference :cite:p:`GayosoWeiler23`. |
| `api/scvi.external.VIVS.md` | `scvi.external.VIVS` | VIVS: calibrated identification of feature dependencies in multiomics :cite:p:`BoyeauVIVS24`. |
| `api/scvi.module.VAE.md` | `scvi.module.VAE` | Variational auto-encoder :cite:p:`Lopez18`. |
| `api/scvi.module.SCANVAE.md` | `scvi.module.SCANVAE` | Single-cell annotation using variational inference. |
| `api/scvi.module.TOTALVAE.md` | `scvi.module.TOTALVAE` | Total variational inference for CITE-seq data. |
| `api/scvi.train.TrainingPlan.md` | `scvi.train.TrainingPlan` | Lightning module task to train scvi-tools modules. |
| `api/scvi.train.SemiSupervisedTrainingPlan.md` | `scvi.train.SemiSupervisedTrainingPlan` | Lightning module task for SemiSupervised Training. |
| `api/scvi.train.AdversarialTrainingPlan.md` | `scvi.train.AdversarialTrainingPlan` | Train vaes with adversarial loss option to encourage latent space mixing. |
| `api/scvi.train.Trainer.md` | `scvi.train.Trainer` | Lightweight wrapper of Pytorch Lightning Trainer. |
| `api/scvi.train.SaveCheckpoint.md` | `scvi.train.SaveCheckpoint` | Saves model checkpoints based on a monitored metric. |
| `api/scvi.train.TrainingPlanConfig.md` | `scvi.train.TrainingPlanConfig` | Config for :class:`~scvi.train.TrainingPlan`. |
| `api/scvi.train.TrainerConfig.md` | `scvi.train.TrainerConfig` | Config for :class:`~scvi.train.Trainer`. |
| `api/scvi.data.read_h5ad.md` | `scvi.data.read_h5ad` | Read `.h5ad`-formatted hdf5 file. |
| `api/scvi.data.read_10x_atac.md` | `scvi.data.read_10x_atac` | Read scATAC-seq data outputted by 10x Genomics software. |
| `api/scvi.data.read_10x_multiome.md` | `scvi.data.read_10x_multiome` | Read Multiome (scRNA + scATAC) data outputted by 10x Genomics software. |
| `api/scvi.data.poisson_gene_selection.md` | `scvi.data.poisson_gene_selection` | Rank and select genes based on the enrichment of zero counts. |
| `api/scvi.data.organize_cite_seq_10x.md` | `scvi.data.organize_cite_seq_10x` | Organize anndata object loaded from 10x for scvi models. |
| `api/scvi.data.organize_multiome_anndatas.md` | `scvi.data.organize_multiome_anndatas` | Concatenate multiome and single-modality input anndata objects. |
| `api/scvi.data.reads_to_fragments.md` | `scvi.data.reads_to_fragments` | Convert scATAC-seq read counts to approximate fragment counts. |
| `api/scvi.data.synthetic_iid.md` | `scvi.data.synthetic_iid` | Synthetic multimodal dataset. |
| `api/scvi.hub.HubModel.md` | `scvi.hub.HubModel` | Wrapper for :class:`~scvi.model.base.BaseModelClass` backed by HuggingFace Hub. |
| `api/scvi.hub.HubMetadata.md` | `scvi.hub.HubMetadata` | Encapsulates the required metadata for `scvi-tools` hub models. |
| `api/scvi.hub.HubModelCardHelper.md` | `scvi.hub.HubModelCardHelper` | A helper for creating a `ModelCard` for `scvi-tools` hub models. |
| `api/scvi.criticism.PosteriorPredictiveCheck.md` | `scvi.criticism.PosteriorPredictiveCheck` | Posterior predictive checks for comparing scRNA-seq generative models. |
| `api/scvi.criticism.create_criticism_report.md` | `scvi.criticism.create_criticism_report` | Helper function to compute and store criticism metrics for a model. |
| `api/scvi.autotune.run_autotune.md` | `scvi.autotune.run_autotune` | Autotune is unavailable; install scvi-tools[autotune]. |
