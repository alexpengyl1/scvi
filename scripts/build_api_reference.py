"""Write the signatures and docstrings of the main scvi-tools classes as Markdown.

The API reference pages of the documentation are generated from these same
docstrings, so this gives the same content for the version that is installed.
Run it with the Python of the environment that has scvi-tools.

Usage:
    python build_api_reference.py <skill_dir>

Example:
    conda run -n scvi-new python build_api_reference.py ~/.claude/skills/scvi-integration
"""

import datetime
import importlib
import inspect
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import scvi

SKILL_DIR = sys.argv[1]
OUT = os.path.join(SKILL_DIR, "references", "api")
TODAY = datetime.date.today().isoformat()

# Methods whose whole docstring is copied; the others get one line each.
FULL = [
    "setup_anndata", "setup_mudata", "from_scvi_model", "from_totalvi_model", "train",
    "prepare_query_anndata", "load_query_data", "get_latent_representation",
    "get_normalized_expression", "differential_expression", "differential_abundance",
    "predict", "save", "load", "minify_adata", "get_ambient_profile", "get_denoised_counts",
    "get_local_sample_distances", "differential_accessibility", "get_normalized_accessibility",
    "get_protein_foreground_probability", "posterior_predictive_sample", "get_likelihood_parameters",
]

TARGETS = {
    "scvi.model": ["SCVI", "SCANVI", "TOTALVI", "MULTIVI", "PEAKVI", "LinearSCVI", "CondSCVI", "AUTOZI",
                   "AmortizedLDA", "get_max_epochs_heuristic"],
    "scvi.external": ["SOLO", "SCAR", "MRVI", "SysVI", "ContrastiveVI", "CellAssign", "CYTOVI", "DRVI",
                      "Decipher", "JointEmbeddingSCVI", "METHYLVI", "METHYLANVI", "POISSONVI", "SCBASSET",
                      "TOTALANVI", "VELOVI", "VIVS"],
    "scvi.module": ["VAE", "SCANVAE", "TOTALVAE"],
    "scvi.train": ["TrainingPlan", "SemiSupervisedTrainingPlan", "AdversarialTrainingPlan", "Trainer",
                   "SaveCheckpoint", "TrainingPlanConfig", "TrainerConfig"],
    "scvi.data": ["read_h5ad", "read_10x_atac", "read_10x_multiome", "poisson_gene_selection",
                  "organize_cite_seq_10x", "organize_multiome_anndatas", "reads_to_fragments", "synthetic_iid"],
    "scvi.hub": ["HubModel", "HubMetadata", "HubModelCardHelper"],
    "scvi.criticism": ["PosteriorPredictiveCheck", "create_criticism_report"],
    "scvi.autotune": ["run_autotune"],
}


def signature(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "(...)"


def doc(obj):
    return inspect.cleandoc(obj.__doc__) if getattr(obj, "__doc__", None) else ""


def first_line(obj):
    text = doc(obj)
    return text.split("\n\n")[0].replace("\n", " ") if text else ""


def fenced(text):
    return "```text\n" + text.replace("```", "'''") + "\n```"


def describe_class(qualname, cls):
    lines = [f"# {qualname}", "", f"scvi-tools {scvi.__version__}, written {TODAY}.", "",
             "```python", f"{qualname}{signature(cls)}", "```", "", fenced(doc(cls)), ""]
    names = [n for n in dir(cls) if not n.startswith("_") and callable(getattr(cls, n, None))]
    main = [n for n in FULL if n in names]
    rest = [n for n in names if n not in main]
    if main:
        lines += ["## Main methods", ""]
    for name in main:
        method = getattr(cls, name)
        lines += [f"### {name}", "", "```python", f"{cls.__name__}.{name}{signature(method)}", "```", "",
                  fenced(doc(method)) if doc(method) else "(no docstring)", ""]
    if rest:
        lines += ["## Other methods", ""]
        for name in rest:
            method = getattr(cls, name)
            lines.append(f"- `{name}{signature(method)}`: {first_line(method)}")
        lines.append("")
    return "\n".join(lines)


def describe_function(qualname, fn):
    return "\n".join([f"# {qualname}", "", f"scvi-tools {scvi.__version__}, written {TODAY}.", "",
                      "```python", f"{qualname}{signature(fn)}", "```", "", fenced(doc(fn)), ""])


os.makedirs(OUT, exist_ok=True)
index = ["# API reference files", "",
         f"Signatures and docstrings of scvi-tools {scvi.__version__}, written {TODAY} by scripts/build_api_reference.py.",
         "The documentation's API pages are generated from the same docstrings.", "",
         "| File | Object | Summary |", "|---|---|---|"]
missing = []
for module_name, names in TARGETS.items():
    try:
        module = importlib.import_module(module_name)
    except Exception as err:
        missing.append(f"{module_name} ({type(err).__name__})")
        continue
    for name in names:
        obj = getattr(module, name, None)
        if obj is None:
            missing.append(f"{module_name}.{name}")
            continue
        qualname = f"{module_name}.{name}"
        text = describe_class(qualname, obj) if inspect.isclass(obj) else describe_function(qualname, obj)
        fname = qualname + ".md"
        with open(os.path.join(OUT, fname), "w", encoding="utf-8") as fh:
            fh.write(text)
        index.append(f"| `api/{fname}` | `{qualname}` | {first_line(obj)[:160]} |")
if missing:
    index += ["", "Not available in this installation: " + ", ".join(missing)]
with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(index) + "\n")
print("written", len(index) - 7 - (2 if missing else 0), "API files; missing:", missing)
