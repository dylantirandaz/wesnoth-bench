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


def load(path):
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:        # the last line of a file still being written
            pass
    return rows


def panel_from_trace(rows):
    """Per decision: what the model wrote, the commands it ran with their results, and its cost."""
    panel = {}
    def entry(d):
        return panel.setdefault(str(d), {"text": "", "actions": [], "cost": 0.0})
    for r in rows:
        t = r["type"]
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


def main(out, specs):
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    terrain = terrain_table()
    runs, used_terrain, used_units = [], {}, set()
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
            if e["ev"] == "turn":
                for row in e.get("map", []):
                    for code in row.split(" "):
                        used_terrain.setdefault(code, None)
                for u in e["units"]:
                    used_units.add(u["img"])
            elif e["ev"] == "unit":
                used_units.add(e["unit"]["img"])
        rid = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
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
        meta["published_at"] = int(time.time())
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
    # Title screen art: a story landscape and the narrator's portrait.
    for rel in ("story/landscape-castle.webp", "portraits/dwarves/runemaster.webp"):
        if src := find_image(rel):
            dst = out / "images" / "ui" / Path(rel).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    (out / "data" / "runs.json").write_text(json.dumps({"runs": runs, "tiles": tiles}, separators=(",", ":")))
    missing = [c for c, layers in tiles.items() if not layers]
    print(f"{len(runs)} runs, {len(tiles)} terrain codes ({len(missing)} without art: {missing[:8]}), {len(used_units)} unit sprites")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
