# Third-party content

This repository contains material copied or derived from the scvi-tools project.

| Part of this repository | Source | What was done to it |
|---|---|---|
| `references/tutorials/` | Tutorial notebooks of [scverse/scvi-tutorials](https://github.com/scverse/scvi-tutorials), as published at <https://docs.scvi-tools.org/en/latest/> | Converted from notebooks to Markdown. Code cells are verbatim, text output is shortened, figures are omitted. |
| `references/code/` | The same tutorials | Headings and code cells only. |
| `references/user-guide/`, `references/project/` | Documentation of [scverse/scvi-tools](https://github.com/scverse/scvi-tools), including `CHANGELOG.md` | Copied as Markdown. |
| `references/api/` | Signatures and docstrings of the scvi-tools 1.5.3 package | Extracted with `scripts/build_api_reference.py`. |
| Code skeletons in `cards/` | The same tutorials and user guide | Shortened and rearranged; variable names changed. |

Both source repositories are released under the BSD 3-Clause licence. The licence text, with its copyright notice, is in
[LICENSES/BSD-3-Clause-scvi-tools.txt](LICENSES/BSD-3-Clause-scvi-tools.txt). The `LICENSE` files of the two repositories were identical when this copy was made (2026-12-22).

This collection is unofficial. It is not produced or endorsed by the scvi-tools developers.

If you use scvi-tools in your work, cite it as described in `references/project/citation.md`.
