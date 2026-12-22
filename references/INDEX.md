# Index of reference files

Built 2026-12-22 from https://docs.scvi-tools.org/en/latest/ by scripts/build_references.py. One file per documentation page.
Tutorials: code cells verbatim, outputs shortened, figures omitted. Guide pages: Markdown source as published.

## project

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `project/changelog.md` | changelog |  |  |
| `project/citation.md` | Citation |  |  |
| `project/developer-code.md` | Contributing code |  |  |
| `project/developer-maintenance.md` | Maintenance guide |  |  |
| `project/faq.md` | Frequently asked questions |  |  |
| `project/installation.md` | Installation |  |  |
| `project/references.md` | Bibliography |  |  |

## tutorials/atac

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/atac/PeakVI.md` | PeakVI: Analyzing scATACseq data | 1.5.2 | Go through the PeakVI workflow to analyze a scATAC-seq dataset (tags: Analysis, Differential-comparison) |
| `tutorials/atac/PoissonVI.md` | PoissonVI: Analyzing quantitative scATAC-seq fragment counts | 1.5.2 | Go through the PoissonVI workflow to analyze scATAC-seq data using quantitative fragment counts (tags: Analysis, Differential-comparison) |
| `tutorials/atac/scbasset.md` | ScBasset: Analyzing scATACseq data | 1.4.2 | Go through the scBasset workflow to analyze a scATAC-seq dataset (tags: Analysis, Integration) |
| `tutorials/atac/scbasset_batch.md` | scBasset: Batch correction of scATACseq data | 1.4.2 | Use scBasset to integrate data across several samples (tags: Integration, Dimensionality-reduction, Removal-of-variance) |

## tutorials/custom_dl

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/custom_dl/ann_collection.md` | Train a scVI model using Anncollection dataloader wrapper | 1.5.2 | Use the AnnCollection dataloader for a scalable approach to training an scVI model on multiple adata’s. (tags: Analysis, Custom-Dataloaders, Integration, Dev, Semi-supervised, Cell-type-annotation) |
| `tutorials/custom_dl/api_overview_annbatch.md` | Introduction to scvi-tools with Annbatch and Rapids-singlecell | 1.4.3 | Use annbatch for AnnData-native disk-backed training with scvi-tools models. (tags: Analysis, Custom-Dataloaders, Integration, Dev) |
| `tutorials/custom_dl/lamin.md` | Train a scVI model using Lamin |  | Use the Lamin MappedCollectionDataModule for a scalable approach to training an scVI model on multiple adata’s. (tags: Analysis, Custom-Dataloaders, Integration, Dev, Semi-supervised, Cell-type-annotation) |
| `tutorials/custom_dl/tiledb.md` | Train a scVI model using Census data |  | Learn a scalable approach using TileDBDataModule dataloader to training an scVI model on Census data. (tags: Analysis, Custom-Dataloaders, Integration, Dev, Semi-supervised, Cell-type-annotation) |

## tutorials/cytometry

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/cytometry/CytoVI_advanced_tutorial.md` | Advanced Tutorial: Multi-Panel Integration and Downstream Analysis with CytoVI | 1.5.2 | Perform multi-panel integration and downstream advanced analysis with CytoVI (tags: Integration, Analysis, Cytometry, Modality-imputation) |
| `tutorials/cytometry/CytoVI_batch_correction_tutorial.md` | Quick start tutorial for CytoVI | 1.5.2 | Correct batch effects in cytometry data experiments with cytoVI (tags: Integration, Analysis, Cytometry) |

## tutorials/dev

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/dev/data_tutorial.md` | Data handling in scvi-tools | 1.5.2 | Learn about how data is handled in scvi-tools (tags: Dev) |
| `tutorials/dev/model_user_guide.md` | Constructing a high-level model | 1.5.2 | Implement an scvi-tools model class to provide a convenient interface for the lower-level module objects (tags: Dev) |
| `tutorials/dev/module_user_guide.md` | Constructing a probabilistic module | 1.5.2 | Implement a novel statistical method for single-cell omics data as a module (tags: Dev) |

## tutorials/hub

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/hub/Tahoe100.md` | Use pretrained models of scVI-hub for Tahoe100M | 1.3.2 | Query pre-trained SCVI model that was trained over Tahoe100M cells dataset and stored on hub (tags: Integration, Minification, Analysis, Differential-comparison, Semi-supervised) |
| `tutorials/hub/cellxgene_census_model.md` | Use pretrained models of scVI-hub for CELLxGENE | 1.5.2 | Perform analysis of a CELLxGENE dataset using a pretrained model from scVI-hub (tags: Analysis, Differential-comparison, Dimensionality-reduction, Minification) |
| `tutorials/hub/query_hlca_knn.md` | Querying the Human Lung Cell Atlas | 1.4.2 | Use scANVI, scArches, and scvi-hub to query the Human Lung Cell Atlas (tags: Integration, Transfer-learning, Minification, Analysis, Semi-supervised, Cell-type-annotation) |
| `tutorials/hub/scvi_hub_intro_and_download.md` | Using scvi-hub to download pretrained scvi-tools models | 1.5.2 | Learn how to use Hugging Face and scvi-hub to download pretrained scvi-tools models (tags: Minification) |
| `tutorials/hub/scvi_hub_upload_and_large_files.md` | Using scvi-hub to upload pretrained scvi-tools models | 1.5.2 | Learn how to upload pretrained scvi-tools models to Hugging Face (tags: Minification) |

## tutorials/multimodal

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/multimodal/MultiVI_tutorial.md` | Joint analysis of paired and unpaired multiomic data with MultiVI | 1.5.2 | Go through the MultiVI workflow to perform joint analysis of paired and unpaired multi omic data (tags: Analysis, Integration, Modality-imputation) |
| `tutorials/multimodal/cite_scrna_integration_w_totalVI.md` | Integration of CITE-seq and scRNA-seq data | 1.5.2 | Use totalVI to integrate CITE-seq and scRNA-seq datasets (tags: Analysis, Integration, Modality-imputation) |
| `tutorials/multimodal/scarches_scvi_tools.md` | Reference mapping with SCVI-Tools | 1.5.2 | Map cells from a query dataset to the latent space of a reference dataset with the scArches method (tags: Integration, Transfer-learning, Dimensionality-reduction, Removal-of-variance, Analysis, Modality-imputation, Semi-supervised, Cell-type-annotation) |
| `tutorials/multimodal/totalVI.md` | CITE-seq analysis with totalVI | 1.5.2 | Go through the totalVI workflow to analyze CITE-seq datasets (tags: Analysis, Integration, Differential-comparison, Dimensionality-reduction, Removal-of-variance) |
| `tutorials/multimodal/totalVI_reference_mapping.md` | CITE-seq reference mapping with totalVI | 1.5.2 | Use totalVI to train a reference model and map CITE-seq query data (tags: Analysis, Integration, Transfer-learning, Dimensionality-reduction, Removal-of-variance) |
| `tutorials/multimodal/totalanvi.md` | Comparing integration metrics using scib-metrics package | 1.4.3 | Use TotalANVI to perform semi-supervised analysis of CITE-seq data, leveraging partial cell type annotations for label prediction, protein imputation, and differential abundance (tags: Analysis, Semi-supervised, Cell-type-annotation, Modality-imputation, Differential-comparison) |

## tutorials/quick_start

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/quick_start/api_overview.md` | Introduction to scvi-tools | 1.5.2 | Go through the typical steps of an scvi-tools workflow (tags: Analysis, Differential-comparison, Dimensionality-reduction, Removal-of-variance, Dev, Integration) |
| `tutorials/quick_start/data_loading.md` | Data loading and preparation | 1.5.2 | Load, preprocess, and register data for use with scvi-tools (tags: Dev) |

## tutorials/r

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/r/api_overview_in_R.md` | Introduction to scvi-tools in R |  | Go through the typical steps of an scvi-tools workflow in R (tags: Analysis, Differential-comparison, Dimensionality-reduction, Removal-of-variance, Dev, Integration) |
| `tutorials/r/peakvi_in_R.md` | ATAC-seq analysis in R |  | Use scvi-tools functionality in R to analyze scATAC-seq data (tags: Analysis, Integration, Differential-comparison, Modality-imputation, Dimensionality-reduction, Semi-supervised, Cell-type-annotation) |
| `tutorials/r/python_in_R.md` | Using Python in R with `reticulate` |  | Perform basic Python operations in an R environment (tags: Dev) |
| `tutorials/r/scvi_in_R.md` | Integrating datasets with scVI in R |  | Use basic scvi-tools functionality in R including integration of datasets (tags: Analysis, Integration, Differential-comparison, Dimensionality-reduction, Removal-of-variance) |
| `tutorials/r/totalvi_in_R.md` | CITE-seq analysis in R |  | Use scvi-tools functionality in R to analyze CITE-seq data (tags: Dimensionality-reduction, Removal-of-variance) |

## tutorials/scbs

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/scbs/MethylVI_batch.md` | Integrating single-cell methylation data from different scBS-seq experiments with methylVI | 1.5.2 | Correct batch effects in across different scBS-seq experiments with methylVI (tags: Integration, Analysis) |

## tutorials/scrna

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/scrna/AutoZI_tutorial.md` | Identification of zero-inflated genes | 1.5.2 | Use the AutoZI model to enable gene-specific treatment of zero-inflation (tags: Analysis) |
| `tutorials/scrna/DRVI_pipeline.md` | Disentangled representation learning with DRVI | 1.5.2 | Learn an interpretable, disentangled representation of scRNA-seq data with DRVI and link latent dimensions to genes. (tags: Analysis, Dimensionality-reduction, Interpretability, Factor-Analysis) |
| `tutorials/scrna/JointEmbeddingSCVI_tutorial.md` | Improving embeddings for low-count cells with JointEmbeddingSCVI |  | Use JointEmbeddingSCVI for improving SCVI for low-count cells through self-supervised augmentation (tags: Analysis) |
| `tutorials/scrna/MrVI_tutorial.md` | MrVI Quick Start Tutorial | 1.5.2 | Analyze multi-sample scRNA-seq data with MrVI (tags: Analysis, Differential-comparison, Dimensionality-reduction, Removal-of-variance) |
| `tutorials/scrna/Tahoe100_mrVI.md` | MrVI analysis over Tahoe100M cells dataset | 1.5.0 | Analyze Tahoe100M cells dataset with MrVI in PyTorch (tags: Analysis, Differential-comparison, Dimensionality-reduction, Removal-of-variance) |
| `tutorials/scrna/amortized_lda.md` | Topic Modeling with Amortized LDA | 1.5.2 | Run the amortized Latent Dirichlet Allocation model in scvi-tools to learn topics of an scRNA-seq dataset (tags: Analysis, Topic-modeling) |
| `tutorials/scrna/cellassign_tutorial.md` | Annotation with CellAssign | 1.5.2 | Use CellAssign to assign cell types using only knowledge of marker genes (tags: Analysis, Cell-type-annotation) |
| `tutorials/scrna/contrastiveVI_tutorial.md` | Isolating perturbation-induced variations with contrastiveVI | 1.5.2 | Use contrastiveVI to isolate perturbation-induced variation in Perturb-seq data (tags: Analysis, Integration, Removal-of-variance) |
| `tutorials/scrna/decipher_tutorial.md` | Decipher Quick Start Tutorial | 1.5.2 | Use Decipher to jointly analyze samples from distinct conditions. (tags: Analysis, Integration) |
| `tutorials/scrna/harmonization.md` | Atlas-level integration of lung data | 1.5.2 | Perform integration of multiple scRNA-seq datasets both with and without cell type annotation (scVI and scANVI) (tags: Analysis, Integration, Semi-supervised, Cell-type-annotation) |
| `tutorials/scrna/linear_decoder.md` | Linearly decoded VAE | 1.5.2 | Fit an LDVAE model to scRNA-seq data and interpret how genes are linked to latent variables of cells (tags: Dimensionality-reduction, Removal-of-variance, Linear-model) |
| `tutorials/scrna/scVI_DE_worm.md` | Differential expression on C. elegans data | 1.5.2 | Perform DE analysis on C. elegans data with scVI to quantify differences in gene expression between groups of cells (tags: Analysis, Differential-comparison, Dimensionality-reduction, Integration) |
| `tutorials/scrna/scanvi_fix.md` | Benchmarking the scANVI fix |  | Compare scANVI to other models following a bug fix in scvi-tools 1.1.0 (tags: Analysis, Semi-supervised, Cell-type-annotation) |
| `tutorials/scrna/seed_labeling.md` | Seed labeling with scANVI | 1.5.2 | Create seed labels and transfer cell type annotations to an entire dataset (tags: Transfer-learning, Semi-supervised, Cell-type-annotation) |
| `tutorials/scrna/sysVI.md` | Integration of scRNA-seq data with substantial batch effects using sysVI | 1.5.2 | Integrate scRNA-seq datasets with substantial batch effects. (tags: Integration, Analysis) |
| `tutorials/scrna/tabula_muris.md` | Integration and label transfer with Tabula Muris | 1.5.2 | Perform de novo integration of a labeled reference dataset with an unlabeled query dataset (label transfer) (tags: Integration, Transfer-learning, Analysis, Semi-supervised, Cell-type-annotation) |
| `tutorials/scrna/velovi.md` | Variational inference for RNA velocity with VeloVI |  | Use VeloVI to estimate RNA velocity. (tags: Analysis) |

## tutorials/use_cases

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `tutorials/use_cases/VIVS_niche_gene_selection.md` | VIVS: identifying genes that depend on the cellular niche | 1.5.0.post1 | Identify genes conditionally dependent on niche composition or another response using VIVS’s conditional randomization test. (tags: Analysis, Gene-selection, Differential-comparison) |
| `tutorials/use_cases/autotune_scvi.md` | Model hyperparameter tuning with scVI | 1.5.2 | Automatically find optimal set of hyperparameters using autotune. (tags: Analysis, Integration, Dev) |
| `tutorials/use_cases/interpretability.md` | Using SHAP values and IntegratedGradients for cell type classification interpretability | 1.5.2 | Use integrated gradient or SHAP values for model explainability (tags: Analysis, Interpretability, Semi-supervised, Cell-type-annotation) |
| `tutorials/use_cases/minification.md` | Minification | 1.5.2 | Minify a dataset by replacing count data with the model’s estimated parameters of the latent posterior distribution (tags: Minification, Dev) |
| `tutorials/use_cases/multiGPU.md` | Train a scVI model using multiGPU | 1.5.2 | Example of how to train an SCVI model using multi GPU settings (tags: Analysis) |
| `tutorials/use_cases/preprocessing.md` | Preprocessing datasets for analysis with scvi-tools | 1.4.2 | Learn how to preprocess various types of data for use with scvi-tools models. (tags: Dev) |

## user-guide/background

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `user-guide/background/codebase_overview.md` | Overview of the scvi-tools codebase |  |  |
| `user-guide/background/counterfactual_prediction.md` | Counterfactual prediction |  |  |
| `user-guide/background/differential_abundance.md` | Differential Abundance |  |  |
| `user-guide/background/differential_expression.md` | Differential Expression |  |  |
| `user-guide/background/index.md` | Background |  |  |
| `user-guide/background/transfer_learning.md` | Transfer learning |  |  |
| `user-guide/background/variational_inference.md` | Variational Inference |  |  |

## user-guide/index.md

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `user-guide/index.md` | User guide |  |  |

## user-guide/models

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `user-guide/models/amortizedlda.md` | Amortized LDA |  |  |
| `user-guide/models/autozi.md` | AUTOZI |  |  |
| `user-guide/models/cellassign.md` | CellAssign |  |  |
| `user-guide/models/contrastivevi.md` | contrastiveVI |  |  |
| `user-guide/models/cytovi.md` | CytoVI |  |  |
| `user-guide/models/decipher.md` | Decipher |  |  |
| `user-guide/models/drvi.md` | DRVI |  |  |
| `user-guide/models/index.md` | Models |  |  |
| `user-guide/models/jointembeddingscvi.md` | Joint-Embedding SCVI |  |  |
| `user-guide/models/linearscvi.md` | LDVAE |  |  |
| `user-guide/models/methylanvi.md` | MethylANVI |  |  |
| `user-guide/models/methylvi.md` | MethylVI |  |  |
| `user-guide/models/mrvi.md` | MrVI |  |  |
| `user-guide/models/multivi.md` | MultiVI |  |  |
| `user-guide/models/peakvi.md` | PeakVI |  |  |
| `user-guide/models/poissonvi.md` | PoissonVI |  |  |
| `user-guide/models/scanvi.md` | scANVI |  |  |
| `user-guide/models/scar.md` | scAR |  |  |
| `user-guide/models/scbasset.md` | scBasset |  |  |
| `user-guide/models/scvi.md` | scVI |  |  |
| `user-guide/models/solo.md` | Solo |  |  |
| `user-guide/models/sysvi.md` | SysVI |  |  |
| `user-guide/models/totalanvi.md` | TotalANVI |  |  |
| `user-guide/models/totalvi.md` | totalVI |  |  |
| `user-guide/models/velovi.md` | VeloVI |  |  |
| `user-guide/models/vivs.md` | VIVS |  |  |

## user-guide/use-cases

| File | Title | Last run with | What it covers |
|---|---|---|---|
| `user-guide/use-cases/custom_dataloaders.md` | Train SCVI model with custom dataloaders |  |  |
| `user-guide/use-cases/downstream_analysis_tasks.md` | Perform downstream analysis tasks of SCVI models |  |  |
| `user-guide/use-cases/hyper_parameters_tuning.md` | Optimize SCVI model with hyperparameter tuning |  |  |
| `user-guide/use-cases/index.md` | Use Cases |  |  |
| `user-guide/use-cases/llm_assisted_analysis.md` | Using LLM Engines with scvi-tools |  |  |
| `user-guide/use-cases/multi_gpu_training.md` | Train SCVI model with multi-GPU support |  |  |
| `user-guide/use-cases/saving_and_loading_models.md` | Saving and loading SCVI models |  |  |
| `user-guide/use-cases/scvi_criticism.md` | SCVI Criticism |  |  |
| `user-guide/use-cases/training_configuration.md` | Training configuration |  |  |
| `user-guide/use-cases/using_callbacks.md` | Train SCVI model with callbacks |  |  |

## Tutorials hosted on other sites (not copied)

- Discourse: https://discourse.scverse.org/c/help/scvi-tools/7
- GitHub: https://github.com/scverse/scvi-tools
- Model hub: https://huggingface.co/scvi-tools
- Integration of scRNA-seq and spatial proteomics data with DiagVI: https://scviva-tools.readthedocs.io/en/latest/tutorials/DiagVI_spatial_proteomics.html
- Integration of scRNA-seq and spatial transcriptomics data with DiagVI: https://scviva-tools.readthedocs.io/en/latest/tutorials/DiagVI_spatial_transcriptomics.html
- scGen: Perturbation Response Prediction: https://pertpy.readthedocs.io/en/stable/tutorials/notebooks/scgen_perturbation_prediction.html
- Introduction to gimVI: https://scviva-tools.readthedocs.io/en/latest/tutorials/gimvi_tutorial.html
- Mapping human lymph node cell types to 10X Visium with Cell2location: https://scviva-tools.readthedocs.io/en/latest/tutorials/cell2location_lymph_node_spatial_tutorial.html
- Multi-resolution deconvolution of spatial transcriptomics: https://scviva-tools.readthedocs.io/en/latest/tutorials/DestVI_tutorial.html
- ResolVI to address noise and biases in spatial transcriptomics.: https://scviva-tools.readthedocs.io/en/latest/tutorials/resolVI_tutorial.html
- Spatial mapping with Tangram: https://scviva-tools.readthedocs.io/en/latest/tutorials/tangram_scvi_tools.html
- Stereoscope applied to left ventricule data: https://scviva-tools.readthedocs.io/en/latest/tutorials/stereoscope_heart_LV_tutorial.html
- scVIVA for representing cells and their environment in spatial transcriptomics: https://scviva-tools.readthedocs.io/en/latest/tutorials/scVIVA_tutorial.html
