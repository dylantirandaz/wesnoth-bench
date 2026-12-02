"""The model's optional visual observation: a picture of the map as the model sees it.

Drawn only from the observation state the model already gets as text (its fog of war, its units, the enemies
it can see), with the game's own tiles and sprites, so a picture adds no information the text lacks; it only
changes the form. Overlays make it usable for acting: column and row numbers on every edge, a side-coloured
ring and an HP bar under each unit, and each unit's id (the name the tools take) beneath it.

Needs Pillow (`pip install -e ".[vision]"`).
"""
from __future__ import annotations

import io
from functools import lru_cache

from .art import find_image, terrain_layers, unit_images

HW, HH, TILE = 54, 72, 72              # Wesnoth's hex layout: columns 54 px apart, odd/even columns offset by 36
MARGIN = 34                            # room for the coordinate rulers
SIDE_COLOURS = ["#e63b3b", "#3f5bd6", "#62b664", "#a24ac2", "#5a5a5a", "#945027", "#ff7e00", "#e1e1e1", "#30cbc0"]
MAX_SIDE = 1568                        # long side in pixels: about what vision models take before shrinking


def hex_xy(x: int, y: int) -> tuple[int, int]:
    return MARGIN + (x - 1) * HW, MARGIN + (y - 1) * HH + (HH // 2 if x % 2 == 0 else 0)


def short_id(uid: str) -> str:
    """The label drawn under a unit: "#22" for a numbered unit like "Orcish Archer#22" (the sprite shows the type and
    the text ties the number to the full id), the name itself for a named unit, cut to fit a hex."""
    uid = str(uid)
    if "#" in uid:
        return "#" + uid.rsplit("#", 1)[1]
    return uid if len(uid) <= 10 else uid[:9] + "."


def side_colour(side: int) -> str:
    return SIDE_COLOURS[(side - 1) % len(SIDE_COLOURS)]


@lru_cache(maxsize=512)
def _tile(path: str):
    from PIL import Image
    return Image.open(path).convert("RGBA")


def _sprite(unit_type: str, colour: str):
    rel = unit_images().get(unit_type)
    return _tinted(rel, colour) if rel else None


@lru_cache(maxsize=512)
def _tinted(rel: str, colour: str):
    """An image with its magenta team-colour markings recoloured, the way the game does it."""
    from PIL import Image
    src = find_image(rel)
    if not src:
        return None
    im = Image.open(src).convert("RGBA")
    tr, tg, tb = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    px = im.load()
    for yy in range(im.height):
        for xx in range(im.width):
            r, g, b, a = px[xx, yy]
            if not a or r - g < 40 or b - g < 8 or b > r + 20:
                continue
            lum, mid = (0.3 * r + 0.59 * g + 0.11 * b) / 255, 0.31
            k = lum / mid if lum <= mid else (lum - mid) / (1 - mid)
            px[xx, yy] = ((int(tr * k), int(tg * k), int(tb * k), a) if lum <= mid else
                          (int(tr + (255 - tr) * k), int(tg + (255 - tg) * k), int(tb + (255 - tb) * k), a))
    return im


@lru_cache(maxsize=8)
def _font(size: int):
    """DejaVu Sans Bold, which ships with the Wesnoth source."""
    from PIL import ImageFont
    from .art import REPO
    for name in (str(REPO / "wesnoth" / "fonts" / "DejaVuSans-Bold.ttf"), "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_view(state: dict, map_info: dict, max_side: int = MAX_SIDE) -> bytes:
    """JPEG bytes of the model's view: terrain, fog, village owners, the units it can see, rulers and labels.
    JPEG keeps the picture well under the 5 MB API limit; its token cost depends only on its size."""
    from PIL import Image, ImageDraw
    rows = [r.split(" ") for r in map_info["rows"]]
    w, h = map_info["width"], len(rows)
    W, H = 2 * MARGIN + w * HW + 18, 2 * MARGIN + h * HH + 36
    img = Image.new("RGBA", (W, H), (12, 12, 14, 255))
    fogged = set(state.get("fogged_set", []))

    # Terrain, odd columns before even ones in each row so overlapping tiles stack as in the game.
    for y in range(1, h + 1):
        for parity in (1, 0):
            for x in range(1, w + 1):
                if x % 2 != parity:
                    continue
                for path in terrain_layers(rows[y - 1][x - 1]):
                    img.alpha_composite(_tile(str(path)), hex_xy(x, y))
    # Fog: darken what the model cannot currently see.
    fog = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fog)
    for key in fogged:
        x, y = map(int, key.split(","))
        px, py = hex_xy(x, y)
        fd.polygon([(px + 18, py), (px + 54, py), (px + 72, py + 36), (px + 54, py + 72), (px + 18, py + 72), (px, py + 36)],
                   fill=(0, 0, 0, 120))
    img.alpha_composite(fog)

    draw = ImageDraw.Draw(img)
    small, ruler, tiny = _font(13), _font(15), _font(11)

    def outline(x, y):
        px, py = hex_xy(x, y)
        return [(px + 18, py + 2), (px + 54, py + 2), (px + 70, py + 36), (px + 54, py + 70), (px + 18, py + 70), (px + 2, py + 36)]

    # Owned villages: a thick hex border and a flag in the owner's colour (the text lists owners too;
    # villages whose owner is hidden by fog get neither).
    for v in state.get("villages", []):
        if v.get("owner", 0) > 0:
            colour = side_colour(v["owner"])
            draw.polygon(outline(v["x"], v["y"]), outline=colour, width=5)
            if (flag := _tinted("flags/flag-1.png", colour)) is not None:
                px, py = hex_xy(v["x"], v["y"])
                img.alpha_composite(flag, (px + 40, py + 4))
    # Every hex's own x,y, faint, at its top: models misread rows on the staggered columns from rulers alone.
    for y in range(1, h + 1):
        for x in range(1, w + 1):
            px, py = hex_xy(x, y)
            t = f"{x},{y}"
            tw = draw.textlength(t, font=tiny)
            draw.text((px + 36 - tw / 2, py + 4), t, font=tiny, fill=(255, 255, 255, 150), stroke_width=1, stroke_fill=(0, 0, 0, 150))
    units = [(u, True) for u in state["units"]] + [(u, False) for u in state.get("allies", []) + state["enemies"]]
    for u, own in sorted(units, key=lambda t: (t[0]["y"], t[0]["x"] % 2 == 0)):
        px, py = hex_xy(u["x"], u["y"])
        colour = side_colour(u.get("side", 1))
        draw.ellipse([px + 14, py + 50, px + 58, py + 66], outline=colour, width=4)
        if (sprite := _sprite(u["type"], colour)) is not None:
            img.alpha_composite(sprite, (px + (TILE - sprite.width) // 2, py + (TILE - sprite.height) // 2))
        # HP bar on the left edge of the hex, as in the game.
        frac = max(0.0, min(1.0, u["hp"] / max(1, u["max_hp"])))
        bar = "#3bc43b" if frac > 0.66 else "#e6c23b" if frac > 0.33 else "#e23b3b"
        draw.rectangle([px + 10, py + 12, px + 15, py + 52], fill=(20, 20, 20, 220))
        draw.rectangle([px + 10, py + 52 - int(40 * frac), px + 15, py + 52], fill=bar)
        if u.get("leader"):
            draw.polygon([(px + 54, py + 8), (px + 60, py + 20), (px + 48, py + 20)], fill="#f0d36a", outline="#000")
        label = f"{short_id(u['id'])} {u['x']},{u['y']}"
        tw = draw.textlength(label, font=small)
        draw.rectangle([px + 36 - tw / 2 - 3, py + 66, px + 36 + tw / 2 + 3, py + 81], fill=(0, 0, 0, 190))
        draw.text((px + 36 - tw / 2, py + 66), label, font=small, fill="#ffffff" if own else colour)

    # Coordinate rulers on all four edges: x across, y down, as in the text map and the tools.
    for x in range(1, w + 1):
        cx = hex_xy(x, 1)[0] + 36
        for ty in (6, H - MARGIN + 8):
            t = str(x)
            draw.text((cx - draw.textlength(t, font=ruler) / 2, ty), t, font=ruler, fill="#e8e4da")
    for y in range(1, h + 1):
        cy = hex_xy(1, y)[1] + 36
        for tx in (4, W - MARGIN + 4):
            draw.text((tx, cy - 8), str(y), font=ruler, fill="#e8e4da")

    scale = min(1.0, max_side / max(W, H))
    if scale < 1:
        img = img.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
    out = io.BytesIO()
    img.convert("RGB").save(out, "JPEG", quality=90)
    return out.getvalue()
