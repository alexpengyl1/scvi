"""Check every quick-reference card and write cards/INDEX.md.

Reads cards/<category>/<id>.md, checks the format described in cards/README.md,
and writes one table per category and the card list inside SKILL.md. With --json it also writes the cards and the
code-only tutorials as JSON files for the handbook page.

Usage:
    python -I build_card_index.py <skill_dir> [--json <output_dir>]
"""

import json
import os
import re
import sys

SKILL_DIR = sys.argv[1]
JSON_DIR = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
CARDS = os.path.join(SKILL_DIR, "cards")
SECTIONS = ["最小骨架", "输出", "要点", "文档没说的"]
REQUIRED = ["id", "title", "category", "class", "zh", "en", "input", "version", "tested", "sources"]
CATEGORIES = [
    ("data-prep", "准备数据"), ("integration", "整合与图谱"), ("annotation", "注释与标签迁移"),
    ("differential", "差异分析与样本比较"), ("qc", "质控：双细胞与环境 RNA"), ("multimodal", "多模态"),
    ("atac-methylation-cytometry", "ATAC、甲基化、流式"), ("other-scrna", "其他 scRNA 模型"),
    ("training", "训练与评估"), ("saving-sharing", "保存、模型库、公开图谱"), ("scale", "大数据"),
    ("r", "在 R 里用"), ("dev", "内部结构"), ("project", "安装与版本"),
]


def unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def parse(path):
    """Return (meta, sections, problems) for one card file."""
    text = open(path, encoding="utf-8").read()
    problems = []
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, flags=re.S)
    if not match:
        return {}, {}, ["no metadata block"]
    meta, key = {}, None
    for line in match.group(1).split("\n"):
        item = re.match(r"^\s+-\s+(.*)$", line)
        pair = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if item and key:
            meta.setdefault(key, [])
            if isinstance(meta[key], list):
                meta[key].append(unquote(item.group(1)))
        elif pair:
            key = pair.group(1)
            meta[key] = unquote(pair.group(2)) if pair.group(2).strip() else []
    sections, name = {}, None
    for line in match.group(2).split("\n"):
        head = re.match(r"^##\s+(.+?)\s*$", line)
        if head and head.group(1) in SECTIONS:
            name = head.group(1)
            sections[name] = []
        elif name:
            sections[name].append(line)
    sections = {k: "\n".join(v).strip() for k, v in sections.items()}
    for key in REQUIRED:
        if not meta.get(key):
            problems.append(f"missing key: {key}")
    for name in SECTIONS:
        if not sections.get(name):
            problems.append(f"missing section: {name}")
    if "```" not in sections.get("最小骨架", ""):
        problems.append("no code block in 最小骨架")
    if not re.match(r"^(yes|no) \|", str(meta.get("tested", ""))):
        problems.append("tested must start with 'yes |' or 'no |'")
    folder = os.path.basename(os.path.dirname(path))
    if meta.get("category") != folder:
        problems.append(f"category {meta.get('category')!r} does not match folder {folder!r}")
    if meta.get("id") != os.path.basename(path)[:-3]:
        problems.append("id does not match file name")
    for src in meta.get("sources", []) if isinstance(meta.get("sources"), list) else []:
        if not os.path.exists(os.path.join(SKILL_DIR, src)):
            problems.append(f"source not found: {src}")
    return meta, sections, problems


cards, bad = [], 0
for category, _ in CATEGORIES:
    folder = os.path.join(CARDS, category)
    if not os.path.isdir(folder):
        continue
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".md"):
            continue
        meta, sections, problems = parse(os.path.join(folder, name))
        if problems:
            bad += 1
            print(f"PROBLEM {category}/{name}: " + "; ".join(problems))
        if meta:
            cards.append((meta, sections, f"cards/{category}/{name}"))
unknown = [d for d in os.listdir(CARDS) if os.path.isdir(os.path.join(CARDS, d)) and d not in dict(CATEGORIES)]
if unknown:
    print("PROBLEM unknown category folders:", unknown)

lines = ["# 速查卡索引 / Index of quick-reference cards", "",
         f"共 {len(cards)} 张卡。由 scripts/build_card_index.py 生成；卡片格式见 cards/README.md。", ""]
for category, label in CATEGORIES:
    rows = [c for c in cards if c[0].get("category") == category]
    if not rows:
        continue
    lines += [f"## {label}（`{category}`）", "", "| 卡片 | 什么时候用 | 类 | 试跑 |", "|---|---|---|---|"]
    for meta, _, rel in rows:
        tested = "已跑通" if str(meta.get("tested", "")).startswith("yes") else "未运行"
        lines.append(f"| `{rel}` | {meta.get('zh', '')} | `{meta.get('class', '-')}` | {tested} |")
    lines.append("")
with open(os.path.join(CARDS, "INDEX.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))

# Keep the card list inside SKILL.md in step with the cards.
skill_md = os.path.join(SKILL_DIR, "SKILL.md")
if os.path.exists(skill_md):
    text = open(skill_md, encoding="utf-8").read()
    if "<!-- cards:start -->" in text and "<!-- cards:end -->" in text:
        block = []
        for category, label in CATEGORIES:
            rows = [c for c in cards if c[0].get("category") == category]
            if not rows:
                continue
            block.append(f"**{label}**")
            block += [f"- `{rel}`：{meta.get('zh', '')}" for meta, _, rel in rows]
            block.append("")
        filled = "<!-- cards:start -->\n" + "\n".join(block).rstrip() + "\n<!-- cards:end -->"
        text = re.sub(r"<!-- cards:start -->.*?<!-- cards:end -->", lambda m: filled, text, flags=re.S)
        with open(skill_md, "w", encoding="utf-8") as fh:
            fh.write(text)

if JSON_DIR:
    os.makedirs(JSON_DIR, exist_ok=True)
    data = {
        "categories": [{"id": c, "label": l} for c, l in CATEGORIES],
        "cards": [dict(meta, sections=sections, path=rel) for meta, sections, rel in cards],
    }
    with open(os.path.join(JSON_DIR, "cards.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    code_root = os.path.join(SKILL_DIR, "references", "code")
    tutorials = []
    for folder, _, files in sorted(os.walk(code_root)):
        for name in sorted(files):
            if name == "README.md" or not name.endswith(".md"):
                continue
            text = open(os.path.join(folder, name), encoding="utf-8").read()
            title = re.search(r"^#\s+(.+)$", text, flags=re.M)
            source = re.search(r"<!-- source: (\S+) -->", text)
            version = re.search(r"last run with scvi-tools: ([^;]+);", text)
            body = re.sub(r"<!--.*?-->\n?", "", text).strip()
            tutorials.append({
                "path": os.path.relpath(os.path.join(folder, name), code_root),
                "group": os.path.basename(folder),
                "title": title.group(1).strip() if title else name,
                "source": source.group(1) if source else "",
                "version": version.group(1).strip() if version else "",
                "body": body,
            })
    with open(os.path.join(JSON_DIR, "code.json"), "w", encoding="utf-8") as fh:
        json.dump(tutorials, fh, ensure_ascii=False)
    print("json written:", len(data["cards"]), "cards,", len(tutorials), "tutorials")

tested = sum(str(m.get("tested", "")).startswith("yes") for m, _, _ in cards)
print(f"cards: {len(cards)}  with problems: {bad}  tested: {tested}  not run: {len(cards) - tested}")
