"""Rebuild the reference files of this skill from the scvi-tools documentation site.

Every tutorial notebook and every guide page becomes one Markdown file under
references/. Code cells are copied verbatim; text outputs are shortened and
figures are left out. Run it again whenever the documentation is updated.

Usage:
    python -I build_references.py <skill_dir> [docs_root]

Example:
    python -I build_references.py ~/.claude/skills/scvi-integration
"""

import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SKILL_DIR = sys.argv[1]
ROOT = sys.argv[2] if len(sys.argv) > 2 else "https://docs.scvi-tools.org/en/latest/"
SRC = ROOT + "_sources/"
REPO_RAW = "https://raw.githubusercontent.com/scverse/scvi-tools/main/"
OUT = os.path.join(SKILL_DIR, "references")
TODAY = datetime.date.today().isoformat()
MAX_OUTPUT_LINES = 30
MAX_OUTPUT_CHARS = 2500


def fetch(url):
    """Return the text at url, or None if the page does not exist."""
    req = urllib.request.Request(url, headers={"User-Agent": "docs-reader/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def resolve(current, entry):
    """Turn a toctree entry into a docs path relative to the site root."""
    entry = entry.strip()
    if entry.endswith(".md"):
        entry = entry[:-3]
    if entry.startswith("/"):
        return entry.lstrip("/")
    base = os.path.dirname(current)
    return os.path.normpath(os.path.join(base, entry)).replace(os.sep, "/")


def links_in(doc, text):
    """Docs paths and external links named in one Markdown source."""
    internal, external = [], []
    for block in re.findall(r"```\{toctree\}(.*?)```", text, flags=re.S):
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith(":"):
                continue
            match = re.match(r"(.*?)<(.+?)>\s*$", line)
            title, target = (match.group(1).strip(), match.group(2).strip()) if match else ("", line)
            if target.startswith("http"):
                external.append((title, target))
            else:
                internal.append(resolve(doc, target))
    for target in re.findall(r":doc:`(?:[^`<]*<)?(/[^`>]+)>?`", text):
        internal.append(resolve(doc, target))
    return internal, external


def cards_in(text):
    """Tags and one-line descriptions from the tutorial index pages."""
    cards = {}
    for block in re.findall(r"```\{customcard\}(.*?)```", text, flags=re.S):
        path = re.search(r":path:\s*(\S+)", block)
        tags = re.search(r":tags:\s*(.+)", block)
        body = [ln.strip() for ln in block.splitlines() if ln.strip() and not ln.strip().startswith(":")]
        if path:
            cards[path.group(1)] = (tags.group(1).strip() if tags else "", " ".join(body))
    return cards


def clean_output(text):
    """Drop terminal colour codes and progress-bar repaints from an output."""
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    lines = []
    for line in text.split("\n"):
        line = line.split("\r")[-1].rstrip()
        if "WARNING: Running pip as the 'root' user" in line or line.startswith("[notice]"):
            continue
        lines.append(line)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def cell_output(cell):
    """Text of a code cell's outputs, shortened."""
    parts = []
    for out in cell.get("outputs", []):
        kind = out.get("output_type")
        if kind == "stream":
            parts.append("".join(out.get("text", [])))
        elif kind in ("execute_result", "display_data"):
            data = out.get("data", {})
            if "image/png" in data or "image/svg+xml" in data or "image/jpeg" in data:
                parts.append("[figure]")
            elif "text/plain" in data:
                parts.append("".join(data["text/plain"]))
        elif kind == "error":
            parts.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")
    text = clean_output("\n".join(p for p in parts if p.strip()))
    if not text.strip():
        return ""
    lines = text.split("\n")
    shortened = len(lines) > MAX_OUTPUT_LINES or len(text) > MAX_OUTPUT_CHARS
    text = "\n".join(lines[:MAX_OUTPUT_LINES])[:MAX_OUTPUT_CHARS]
    return text + ("\n[output shortened]" if shortened else "")


def notebook_to_markdown(doc, raw):
    """Convert one notebook to Markdown. Returns (title, version, markdown)."""
    nb = json.loads(raw)
    lang = nb.get("metadata", {}).get("kernelspec", {}).get("language", "python").lower()
    lang = "r" if lang == "r" else "python"
    title, version, body = "", "", []
    for cell in nb.get("cells", []):
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        if cell.get("cell_type") == "markdown":
            source = re.sub(r"!\[[^\]]*\]\((data:|attachment:)[^)]*\)", "[figure]", source)
            if not title:
                match = re.search(r"^#\s+(.+)$", source, flags=re.M)
                title = match.group(1).strip() if match else ""
            body.append(source.strip())
        elif cell.get("cell_type") == "code":
            body.append(f"```{lang}\n{source.rstrip()}\n```")
            if source.lstrip().startswith("!pip install"):
                continue
            output = cell_output(cell)
            found = re.search(r"scvi-tools version:?\s*(\d[\w.]*)", output)
            if found:
                version = found.group(1)
            if output:
                body.append("Output:\n\n```text\n" + output.replace("```", "'''") + "\n```")
    header = [
        f"<!-- source: {ROOT}{doc}.html -->",
        f"<!-- notebook: {SRC}{doc}.ipynb -->",
        f"<!-- last run with scvi-tools: {version or 'not shown on the page'}; converted {TODAY} -->",
        "<!-- code cells are verbatim; text outputs are shortened; figures are omitted -->",
        "",
    ]
    return title or doc, version, "\n".join(header) + "\n\n".join(body) + "\n"


def target_path(doc):
    """Where a docs page is stored inside references/."""
    if doc.startswith("tutorials/notebooks/"):
        return "tutorials/" + doc[len("tutorials/notebooks/"):] + ".md"
    if doc.startswith("user_guide/"):
        return "user-guide/" + doc[len("user_guide/"):].replace("use_case/", "use-cases/") + ".md"
    if doc.startswith("developer/"):
        return "project/developer-" + doc[len("developer/"):] + ".md"
    return "project/" + doc.replace("/", "-") + ".md"


def load(doc):
    """Fetch one docs page as (doc, kind, text)."""
    order = (".ipynb", ".md") if "/notebooks/" in doc else (".md", ".ipynb")
    for ext in order:
        text = fetch(SRC + doc + ext)
        if text is not None:
            return doc, ext, text
    return doc, None, None


# Step 1: walk the table of contents to find every page.
seen, frontier, pages, cards, externals = {"index"}, ["index"], {}, {}, []
with ThreadPoolExecutor(max_workers=6) as pool:
    while frontier:
        results = list(pool.map(load, frontier))
        frontier = []
        for doc, ext, text in results:
            if text is None:
                print("not found:", doc, flush=True)
                continue
            pages[doc] = (ext, text)
            if ext != ".md":
                continue
            cards.update(cards_in(text))
            internal, external = links_in(doc, text)
            externals.extend((doc, title, url) for title, url in external)
            for nxt in internal:
                if nxt not in seen and not nxt.startswith("api/"):
                    seen.add(nxt)
                    frontier.append(nxt)
        print(len(pages), "pages fetched,", len(frontier), "more found", flush=True)

# Step 2: write one Markdown file per page.
rows = []
for doc in sorted(pages):
    ext, text = pages[doc]
    if doc == "index" or re.match(r"tutorials/index", doc) or doc.endswith("/index") and not doc.startswith("user_guide"):
        continue
    rel = target_path(doc)
    if ext == ".ipynb":
        title, version, markdown = notebook_to_markdown(doc, text)
    else:
        include = re.search(r"```\{include\}\s*\.\./(\S+)\s*```", text)
        if include:  # the page only pulls in a file from the repository root, such as CHANGELOG.md
            text = fetch(REPO_RAW + include.group(1)) or text
        match = re.search(r"^#\s+(.+)$", text, flags=re.M)
        title, version = (match.group(1).strip() if match else doc), ""
        markdown = f"<!-- source: {ROOT}{doc}.html; copied {TODAY} -->\n\n{text}"
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(markdown)
    tags, summary = cards.get(doc.replace("tutorials/", "", 1), ("", ""))
    rows.append((rel, title, version, tags, summary, len(markdown)))

# Step 3: write the index of all reference files.
groups = {}
for row in rows:
    groups.setdefault("/".join(row[0].split("/")[:2]) if row[0].startswith(("tutorials", "user-guide")) else "project", []).append(row)
lines = [
    "# Index of reference files",
    "",
    f"Built {TODAY} from {ROOT} by scripts/build_references.py. One file per documentation page.",
    "Tutorials: code cells verbatim, outputs shortened, figures omitted. Guide pages: Markdown source as published.",
    "",
]
for group in sorted(groups):
    lines += [f"## {group}", "", "| File | Title | Last run with | What it covers |", "|---|---|---|---|"]
    for rel, title, version, tags, summary, size in sorted(groups[group]):
        about = summary + (f" (tags: {tags})" if tags else "")
        lines.append(f"| `{rel}` | {title} | {version or ''} | {about} |")
    lines.append("")
if externals:
    lines += ["## Tutorials hosted on other sites (not copied)", ""]
    for doc, title, url in sorted(set(externals)):
        lines.append(f"- {title or url}: {url}")
    lines.append("")
with open(os.path.join(OUT, "INDEX.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("DONE:", len(rows), "reference files,", sum(r[5] for r in rows), "characters,", len(set(externals)), "external links listed")
