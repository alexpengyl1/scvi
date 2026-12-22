"""Write a code-only version of every tutorial reference.

Keeps the headings and the code cells of references/tutorials/**.md and drops
the prose and the outputs, so a tutorial's code can be read or copied quickly.

Usage:
    python -I build_code_digests.py <skill_dir>
"""

import os
import re
import sys

SKILL_DIR = sys.argv[1]
SRC = os.path.join(SKILL_DIR, "references", "tutorials")
OUT = os.path.join(SKILL_DIR, "references", "code")
SKIP = ("scvi_colab", "%config", "sns.set_theme", "sc.set_figure_params", "torch.set_float32_matmul_precision")

rows = []
for folder, _, files in sorted(os.walk(SRC)):
    for name in sorted(files):
        if not name.endswith(".md"):
            continue
        path = os.path.join(folder, name)
        rel = os.path.relpath(path, SRC)
        text = open(path, encoding="utf-8").read()
        header = "\n".join(ln for ln in text.split("\n")[:4] if ln.startswith("<!--"))
        title = re.search(r"^#\s+(.+)$", text, flags=re.M)
        out, in_fence, lang, block, n_cells = [], False, "", [], 0
        for line in text.split("\n"):
            fence = re.match(r"^```(\S*)\s*$", line)
            if fence and not in_fence:
                in_fence, lang, block = True, fence.group(1), []
            elif fence and in_fence:
                in_fence = False
                code = "\n".join(ln for ln in block if not any(s in ln for s in SKIP)).strip("\n")
                if lang in ("python", "r") and code.strip() and not code.lstrip().startswith("!pip"):
                    out.append(f"```{lang}\n{code}\n```")
                    n_cells += 1
            elif in_fence:
                block.append(line)
            elif re.match(r"^#{1,4}\s", line):
                out.append(line.strip())
        target = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(header + f"\n<!-- code only: headings and code cells of references/tutorials/{rel}; prose and outputs removed -->\n\n")
            fh.write("\n\n".join(out) + "\n")
        rows.append((rel, title.group(1).strip() if title else rel, n_cells, os.path.getsize(target)))

with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as fh:
    fh.write("# Code-only versions of the tutorials\n\nHeadings and code cells only. The full text with explanations and outputs is in `references/tutorials/` under the same path.\n\n| File | Tutorial | Code cells |\n|---|---|---|\n")
    for rel, title, n, size in rows:
        fh.write(f"| `code/{rel}` | {title} | {n} |\n")
print("code digests:", len(rows), "files,", sum(r[3] for r in rows), "bytes")
