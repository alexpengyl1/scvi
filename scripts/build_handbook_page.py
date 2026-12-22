"""Build the searchable handbook page from the cards and the code-only tutorials.

Writes index.html, cards.json and code.json into the output folder. With
--inline it also writes preview.html, one file with the data embedded, which
opens straight from disk.

Usage:
    python -I build_handbook_page.py <skill_dir> <output_dir> [--inline]
"""

import os
import shutil
import subprocess
import sys

SKILL_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(SKILL_DIR, "assets", "handbook", "index.html")

os.makedirs(OUT_DIR, exist_ok=True)
subprocess.run([sys.executable, "-I", os.path.join(HERE, "build_card_index.py"), SKILL_DIR, "--json", OUT_DIR], check=True)
shutil.copyfile(TEMPLATE, os.path.join(OUT_DIR, "index.html"))

if "--inline" in sys.argv:
    page = open(TEMPLATE, encoding="utf-8").read()
    cards = open(os.path.join(OUT_DIR, "cards.json"), encoding="utf-8").read().replace("</", "<\\/")
    code = open(os.path.join(OUT_DIR, "code.json"), encoding="utf-8").read().replace("</", "<\\/")
    data = f"<script>window.__HANDBOOK__ = {{cards: {cards}, code: {code}}};</script>\n<script>\nconst state"
    assert page.count("<script>\nconst state") == 1
    with open(os.path.join(OUT_DIR, "preview.html"), "w", encoding="utf-8") as fh:
        fh.write(page.replace("<script>\nconst state", data))
print("handbook written to", OUT_DIR, "->", sorted(os.listdir(OUT_DIR)))
