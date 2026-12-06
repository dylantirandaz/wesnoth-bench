"""Build the standings window's and title screen's art from the Wesnoth source tree: the table boards, the painted
header, a parchment sheet, the title screen's map, the five battle-track campaign maps and a champion portrait per
faction. All of it is the game's own art (GPL-2.0+), re-encoded smaller for the web.

  python scripts/war_table_art.py OUT_DIR      # e.g. the site's wesnoth/ui folder

The parchment is a stretch of empty desert on the Dead Water map with its place name painted out, stacked on its
mirror image so it covers a taller sheet.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W = Path(__file__).resolve().parent.parent / "wesnoth" / "data"
MAPS = {"httt": "Heir_To_The_Throne/images/maps/httt.webp", "tsg": "The_South_Guard/images/maps/tsg.webp",
        "tb": "Two_Brothers/images/maps/tb.webp", "liberty": "Liberty/images/maps/liberty.webp",
        "dw": "Dead_Water/images/maps/dw.webp"}
CHAMPIONS = {"drakes": "drakes/flameheart", "northerners": "orcs/warlord", "undead": "undead/lich",
             "knalgan": "dwarves/lord", "loyalists": "humans/marshal", "rebels": "elves/captain"}


def save(im, out, name, q):
    im.save(out / name, "WEBP", quality=q, method=6)
    print(f"{name} {im.size[0]}x{im.size[1]} {(out / name).stat().st_size // 1024} KB")


def wide(im, w):
    return im.resize((w, round(w * im.height / im.width)), Image.LANCZOS)


def paper():
    d = np.asarray(Image.open(W / "campaigns" / MAPS["dw"]).convert("RGB")).astype(np.float32)
    p = d[155:345, 620:1140].copy()                       # 520x190 of open desert
    ty, tx, th, tw = 68, 166, 50, 284                     # where "Desert of Death" is lettered
    src = p[ty - 52:ty - 52 + th, tx:tx + tw]             # clean paper just above it
    yy, xx = np.mgrid[0:th, 0:tw]
    m = np.minimum(np.minimum(yy, th - 1 - yy) / 8, np.minimum(xx, tw - 1 - xx) / 14).clip(0, 1)[..., None]
    p[ty:ty + th, tx:tx + tw] = p[ty:ty + th, tx:tx + tw] * (1 - m) + src * m
    f, ov = p[::-1], 70                                   # its mirror below, the seam cross-faded
    out = np.zeros((p.shape[0] * 2 - ov, p.shape[1], 3), np.float32)
    out[:p.shape[0]] = p
    a = np.linspace(0, 1, ov)[:, None, None]
    out[p.shape[0] - ov:p.shape[0]] = p[-ov:] * (1 - a) + f[:ov] * a
    out[p.shape[0]:] = f[ov:]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save(wide(Image.open(W / "core/images/maps/background.webp").convert("RGB"), 1600), out, "wt-table.webp", 60)
    save(wide(Image.open(W / "core/images/story/landscape-plain.webp").convert("RGB"), 1400), out, "wt-header.webp", 62)
    save(paper(), out, "wt-paper.webp", 72)
    save(Image.open(W / "core/images/maps/titlescreen.webp").convert("RGBA"), out, "title-map.webp", 64)   # the title screen's map
    for k, f in MAPS.items():
        save(Image.open(W / "campaigns" / f).convert("RGBA"), out, f"map-{k}.webp", 64)
    for k, f in CHAMPIONS.items():
        im = Image.open(W / "core/images/portraits" / f"{f}.webp").convert("RGBA")
        im = im.crop(im.getbbox())
        im.thumbnail((380, 380), Image.LANCZOS)
        save(im, out, f"champ-{k}.webp", 78)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "viewer/ui-built")
