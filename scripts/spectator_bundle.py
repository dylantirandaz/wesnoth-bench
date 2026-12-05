"""Bundle spectator replays into the viewer's data folder: one JSON per run plus the Wesnoth art it uses.

  python scripts/spectator_bundle.py OUT_DIR  label=SPECTATE.jsonl:TRACE.jsonl  [label=...]

SPECTATE comes from `scripts/replay.py TRACE --spectate SPECTATE`. The art (terrain tiles, unit sprites,
village flag) is copied from the Wesnoth source tree; it is GPL-2.0+ like the game.
"""
import json, re, shutil, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "wesnoth" / "data"
IMAGE_ROOTS = [DATA / "core" / "images"] + sorted((DATA / "campaigns").glob("*/images")) + \
    sorted((REPO / "heldout" / "campaigns").glob("*/images"))


def terrain_table():
    """terrain code -> image path (relative to images/terrain, no extension), from every [terrain_type]."""
    table = {}
    files = [DATA / "core" / "terrain.cfg"] + sorted((DATA / "campaigns").rglob("*.cfg")) + \
        sorted((REPO / "heldout" / "campaigns").rglob("*.cfg"))
    for f in files:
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


def find_image(rel: str) -> Path | None:
    for root in IMAGE_ROOTS:
        p = root / rel
        if p.exists():
            return p
    return None


# The viewer's frame, buttons, icons and type, taken from the game so the page looks like it.
UI_COPY = {
    "landscape-castle.webp": "data/core/images/story/landscape-castle.webp",
    "runemaster.webp": "data/core/images/portraits/dwarves/runemaster.webp",
    "menubar.png": "data/core/images/themes/game/classic/menubar.png",
    "replaybar.png": "data/core/images/themes/game/classic/replaybar.png",
    "button.png": "images/buttons/button_normal/button_H22@2x.png",
    "button-active.png": "images/buttons/button_normal/button_H22-active@2x.png",
    "button-pressed.png": "images/buttons/button_normal/button_H22-pressed@2x.png",
    "tab.png": "images/buttons/button_menu/menu_button_copper_H20@2x.png",
    "tab-active.png": "images/buttons/button_menu/menu_button_copper_H20-active@2x.png",
    "tab-pressed.png": "images/buttons/button_menu/menu_button_copper_H20-pressed@2x.png",
    "square.png": "images/buttons/button_square/button_square_60.png",
    "square-active.png": "images/buttons/button_square/button_square_60-active.png",
    "square-pressed.png": "images/buttons/button_square/button_square_60-pressed.png",
    "dropdown.png": "images/buttons/button_dropdown/button_dropdown.png",
    "play.png": "images/icons/action/play_30.png",
    "pause.png": "images/icons/action/pause_30.png",
    "step.png": "images/icons/action/play_move_30.png",
    "gold.png": "data/core/images/themes/gold.png",
    "villages.png": "data/core/images/themes/villages.png",
    "units.png": "data/core/images/themes/units.png",
    "upkeep.png": "data/core/images/themes/upkeep.png",
    "income.png": "data/core/images/themes/income.png",
    "turn.png": "data/core/images/themes/sand-clock.png",
    "dialog-bg.png": "images/dialogs/opaque-background.png",
    "check.png": "images/buttons/checkbox@2x.png",
    "check-on.png": "images/buttons/checkbox-pressed@2x.png",
    "OldaniaADFStd-Regular.otf": "fonts/OldaniaADFStd-Regular.otf",
    "OldaniaADFStd-Bold.otf": "fonts/OldaniaADFStd-Bold.otf",
}
BOARD_CACHE = REPO / "runs" / "spectate" / "boards"     # terrain drawn by the engine, kept between publishes
TOD_IMAGES = ["dawn", "morning", "afternoon", "dusk", "firstwatch", "secondwatch"]


def frame(prefix: str, dst: Path, inner: int = 40):
    """Stitch a dialog border (corner and edge pieces) into one image with a clear middle, for CSS border-image.
    Needs Pillow; the results are kept in viewer/ui, so bundling itself does not (run this to rebuild them)."""
    from PIL import Image
    W = REPO / "wesnoth"
    def piece(name):
        for n in (name, name.replace("border-bottom", "border_bottom")):
            f = W / f"{prefix}-{n}.png"
            if f.exists():
                return Image.open(f).convert("RGBA")
        raise FileNotFoundError(f"{prefix}-{name}")
    tl = piece("border-topleft"); b = tl.width
    img = Image.new("RGBA", (2 * b + inner, 2 * b + inner), (0, 0, 0, 0))
    for name, xy, axis in (("border-top", (b, 0), 0), ("border-bottom", (b, b + inner), 0),
                           ("border-left", (0, b), 1), ("border-right", (b + inner, b), 1)):
        edge = piece(name)
        edge = edge.crop((0, 0, inner, edge.height)) if axis == 0 else edge.crop((0, 0, edge.width, inner))
        img.paste(edge, xy)
    for name, xy in (("border-topleft", (0, 0)), ("border-topright", (b + inner, 0)),
                     ("border-botleft", (0, b + inner)), ("border-botright", (b + inner, b + inner))):
        img.paste(piece(name), xy)
    img.save(dst)
    return b


def ui_assets(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    W = REPO / "wesnoth"
    for name, rel in UI_COPY.items():
        if (W / rel).exists():
            shutil.copyfile(W / rel, dst / name)
    for t in TOD_IMAGES:
        f = W / "data/core/images/misc/time-schedules/default" / f"schedule-{t}.png"
        if f.exists():
            shutil.copyfile(f, dst / f"tod-{t}.png")
    for t in ("underground", "indoors", "midday", "midnight"):
        f = W / "data/core/images/misc/time-schedules" / f"schedule-{t}.png"
        if f.exists():
            shutil.copyfile(f, dst / f"tod-{t}.png")
    for name in ("frame.png", "frame-thin.png"):       # stitched once by frame(), kept in the repository
        shutil.copyfile(REPO / "viewer" / "ui" / name, dst / name)


def render_board(rows, out_dir: Path, cache: Path) -> str | None:
    """The map's terrain drawn by the game itself (`wesnoth --screenshot`): its transitions, castle walls and
    multi-hex art, which the per-hex tiles cannot show. Returns the image's name (a hash of the map), or None
    when the engine cannot draw it, in which case the viewer falls back to tiles. Cached, since a draw takes
    about 15 seconds."""
    import hashlib, subprocess, tempfile
    key = hashlib.sha1("\n".join(rows).encode()).hexdigest()[:16]
    name = f"{key}.webp"
    cached = cache / name
    if not cached.exists():
        grid = [r.split(" ") for r in rows]
        bordered = [grid[0]] + grid + [grid[-1]]                   # the border repeats the edge, so edges blend naturally
        bordered = [[r[0]] + r + [r[-1]] for r in bordered]
        try:
            from PIL import Image
            with tempfile.TemporaryDirectory() as tmp:
                mp, png = Path(tmp) / "board.map", Path(tmp) / "board.png"
                mp.write_text("\n".join(", ".join(c.split(" ", 1)[-1] for c in r) for r in bordered) + "\n")
                binary = next(b for b in (REPO / "wesnoth" / "wesnoth", REPO / "wesnoth" / "build" / "wesnoth") if b.exists())
                subprocess.run([str(binary), "--data-dir", str(REPO / "wesnoth"), "--userdata-dir", str(Path(tmp) / "ud"),
                                "--screenshot", str(mp), str(png)], capture_output=True, timeout=180)
                im = Image.open(png).convert("RGB")
                w, h = len(grid[0]) * 54 + 18, len(grid) * 72 + 36
                im = im.crop((27, 36, 27 + w, 36 + h))             # the screenshot shows half the border on each side
                cache.mkdir(parents=True, exist_ok=True)
                im.save(cached, "WEBP", quality=82, method=5)
        except Exception:
            return None
    (out_dir / "images" / "boards").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, out_dir / "images" / "boards" / name)
    return name


def load(path):
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:        # the last line of a file still being written
            pass
    return rows


def panel_from_trace(rows):
    """Per decision: what the model wrote, the commands it ran with their results, and its cost.
    Keyed by decision number, or by "side:decision" in a head-to-head game, where each side counts its own."""
    panel = {}
    for r in rows:
        t = r["type"]
        side = r.get("side")
        def entry(d, side=side):
            return panel.setdefault(f"{side}:{d}" if side else str(d), {"text": "", "actions": [], "cost": 0.0})
        if t == "model":
            e = entry(r["decision"])
            e["text"] = (r.get("text") or "")[:1500]
            e["cost"] = round((r.get("usage") or {}).get("cost_usd", 0.0), 4)
            if r.get("reasoning"):
                e["reasoning"] = r["reasoning"][:2500]
            for c in r.get("calls") or []:
                if c.get("name") == "update_notes" and isinstance((c.get("input") or {}).get("notes"), str):
                    e["notes"] = c["input"]["notes"][:4000]
        elif t == "action":
            entry(r["decision"])["actions"].append({"tool": r["tool"], "input": r["input"], "result": (r.get("result") or "")[:300]})
        elif t == "memory_reset":
            entry(r["decision"])["reset_notes"] = (r.get("notes") or "")[:2500]
        elif t == "choice":
            entry(r["decision"]).setdefault("choices", []).append(
                {"speaker": r.get("speaker"), "message": r.get("message"), "options": r.get("options"), "picked": r.get("picked")})
        elif t == "debrief":
            e = entry(r["decision"])
            e["debrief"] = (r.get("text") or "")[:1200]
            for c in r.get("calls") or []:
                if c.get("name") == "update_notes" and isinstance((c.get("input") or {}).get("notes"), str):
                    e["notes"] = c["input"]["notes"][:4000]
    return panel


def match_meta(rid, label, start, summary):
    """A head-to-head game: who played which side and faction, who won, what it cost. What each side was shown
    is left out (it is most of a game's data); the trace has it."""
    sides = {}
    for k, pol in (start.get("match") or {}).items():
        s = ((summary or {}).get("sides") or {}).get(k) or {}
        sides[k] = {"model": pol.get("model"), "effort": pol.get("reasoning_effort"),
                    "faction": start["factions"][int(k) - 1], "cost_usd": s.get("cost_usd"), "decisions": s.get("decisions"),
                    "units_lost": s.get("units_lost")}
    meta = {"id": rid, "label": label, "kind": "match", "campaign": start["campaign"], "map": start["map"],
            "seed": start.get("seed"), "turns": start.get("turns"), "sides": sides, "finished": summary is not None,
            "has_obs": False, "resumes": 0}
    if summary:
        meta.update({"winner_side": summary.get("winner_side"), "draw": summary.get("draw"),
                     "forfeit_side": summary.get("forfeit_side"),
                     "stop_reason": summary.get("stop_reason"), "turns_played": summary.get("turns_played"),
                     "cost_usd": round(sum(v["cost_usd"] or 0 for v in sides.values()), 4)})
    return meta


def main(out, specs):
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    terrain = terrain_table()
    runs, used_terrain, used_units, boards = [], {}, set(), {}
    for spec in specs:
        label, paths = spec.split("=", 1)
        spect, trace = paths.split(":", 1)
        events = load(spect)
        obs = {str(e["d"]): e["text"] for e in events if e["ev"] == "obs"}
        events = [e for e in events if e["ev"] != "obs"]
        rows = load(trace)
        summary = next((r for r in reversed(rows) if r["type"] == "summary"), None)
        replay = Path(trace).with_suffix(".replay.jsonl")
        if summary and replay.exists():     # the replay's summary carries the newer metrics
            rs = next((r for r in reversed(load(replay)) if r["type"] == "summary"), None)
            if rs and rs.get("metrics"):
                summary = {**summary, "metrics": rs["metrics"]}
        start = next(r for r in rows if r["type"] == "start")
        for e in events:
            if e["ev"] == "turn" and e.get("map"):
                board = boards.get(tuple(e["map"]))
                if board is None:
                    board = boards[tuple(e["map"])] = render_board(e["map"], out, BOARD_CACHE) or ""
                if board:
                    e["board"] = f"images/boards/{board}"
            if e["ev"] == "turn":
                for row in e.get("map", []):
                    for code in row.split(" "):
                        used_terrain.setdefault(code, None)
                for u in e["units"]:
                    used_units.add(u["img"])
            elif e["ev"] == "unit":
                used_units.add(e["unit"]["img"])
        rid = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        if start.get("match"):
            meta = match_meta(rid, label, start, summary)
            meta["published_at"] = int(max(Path(spect).stat().st_mtime, Path(trace).stat().st_mtime))
            (out / "data" / f"{rid}.json").write_text(json.dumps({"meta": meta, "events": events,
                                                                  "panel": panel_from_trace(rows)}, separators=(",", ":")))
            runs.append(meta)
            continue
        meta = {"id": rid, "label": label, "campaign": start["campaign"], "difficulty": start["difficulty"],
                "model": (start.get("policy") or {}).get("model"), "effort": (start.get("policy") or {}).get("reasoning_effort")
                or (start.get("policy") or {}).get("effort"), "finished": summary is not None}
        if summary:
            m = summary.get("metrics") or {}
            meta.update({"scenarios_won": summary.get("scenarios_won"), "scenarios_played": summary.get("scenarios_played"),
                         "cost_usd": summary.get("cost_usd"), "stop_reason": summary.get("stop_reason"),
                         "campaign_completed": m.get("campaign_completed"), "units_lost": m.get("units_lost"),
                         "trade_ratio": m.get("trade_ratio")})
        meta["has_obs"] = bool(obs)
        meta["resumes"] = sum(1 for r in rows if r["type"] == "resume")   # a resume rewinds: the viewer reloads
        # When the newest data was written (not when this ran), so unchanged data bundles to identical files
        # and a publisher with nothing new makes no new commit.
        meta["published_at"] = int(max(Path(spect).stat().st_mtime, Path(trace).stat().st_mtime))
        (out / "data" / f"{rid}.obs.json").write_text(json.dumps(obs, separators=(",", ":")))
        (out / "data" / f"{rid}.json").write_text(json.dumps({"meta": meta, "events": events,
                                                              "panel": panel_from_trace(rows)}, separators=(",", ":")))
        runs.append(meta)
    # Terrain: each code draws a base tile and, if it has one, an overlay tile.
    tiles = {}
    for code in used_terrain:
        base, _, over = code.partition("^")
        layers = []
        for part in ([base] + ([f"^{over}"] if over else [])):
            img = terrain.get(part)
            if img is None and part.startswith("^"):
                img = terrain.get(part.split("^")[1][:2] and part[:3])
            if img and (src := find_image(f"terrain/{img}.png")):
                dst = out / "images" / "terrain" / f"{img}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                layers.append(f"images/terrain/{img}.png")
        tiles[code] = layers
    for rel in used_units:
        if src := find_image(rel):
            dst = out / "images" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    ui_assets(out / "images" / "ui")
    (out / "data" / "runs.json").write_text(json.dumps({"runs": runs, "tiles": tiles}, separators=(",", ":")))   # written last: its presence means the bundle is complete
    missing = [c for c, layers in tiles.items() if not layers]
    print(f"{len(runs)} runs, {len(tiles)} terrain codes ({len(missing)} without art: {missing[:8]}), {len(used_units)} unit sprites")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
