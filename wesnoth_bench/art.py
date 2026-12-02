"""Finding Wesnoth's own art: terrain tiles by terrain code, unit sprites by unit type.

Used by the model's optional visual observation (wesnoth_bench/vision.py). The lookups match the spectator
bundler's (scripts/spectator_bundle.py), so the model and the viewer draw the same tiles.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "wesnoth" / "data"
HELDOUT = REPO / "heldout" / "campaigns"


def image_roots() -> list[Path]:
    return [DATA / "core" / "images"] + sorted((DATA / "campaigns").glob("*/images")) + sorted(HELDOUT.glob("*/images"))


@lru_cache(maxsize=1)
def terrain_table() -> dict[str, str]:
    """terrain code -> image path (relative to images/terrain, no extension), from every [terrain_type]."""
    table = {}
    for f in [DATA / "core" / "terrain.cfg"] + sorted((DATA / "campaigns").rglob("*.cfg")) + sorted(HELDOUT.rglob("*.cfg")):
        try:
            txt = f.read_text(errors="replace")
        except OSError:
            continue
        for block in re.findall(r"\[terrain_type\](.*?)\[/terrain_type\]", txt, re.S):
            fields = dict(re.findall(r"^\s*(string|symbol_image|editor_image)\s*=\s*\"?([^\"\n#]+?)\"?\s*$", block, re.M))
            code = fields.get("string")
            img = fields.get("editor_image") or fields.get("symbol_image")
            if code and img and code not in table:
                table[code.strip()] = img.strip()
    return table


@lru_cache(maxsize=1)
def unit_images() -> dict[str, str]:
    """unit type id -> its base sprite (relative to an images folder), from every [unit_type]."""
    table = {}
    files = sorted((DATA / "core" / "units").rglob("*.cfg")) + sorted((DATA / "campaigns").rglob("*.cfg")) + \
        sorted(HELDOUT.rglob("*.cfg"))
    for f in files:
        try:
            txt = f.read_text(errors="replace")
        except OSError:
            continue
        for block in re.findall(r"\[unit_type\](.*?)\[/unit_type\]", txt, re.S):
            uid = re.search(r"^\s*id\s*=\s*\"?([^\"\n#]+?)\"?\s*$", block, re.M)
            img = re.search(r"^\s*image\s*=\s*\"?([^\"\n#]+?)\"?\s*$", block, re.M)    # the first one: the base sprite
            if uid and img and uid.group(1) not in table:
                table[uid.group(1).strip()] = re.split(r"[~:\[]", img.group(1).strip())[0]
    return table


def find_image(rel: str) -> Path | None:
    for root in image_roots():
        p = root / rel
        if p.exists():
            return p
    return None


def terrain_layers(code: str) -> list[Path]:
    """The tile images for one terrain code: its base, then its overlay if it has one."""
    table = terrain_table()
    base, _, over = code.partition("^")
    layers = []
    for part in [base] + ([f"^{over}"] if over else []):
        img = table.get(part)
        if img and (src := find_image(f"terrain/{img}.png")):
            layers.append(src)
    return layers
