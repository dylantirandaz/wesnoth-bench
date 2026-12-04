"""Turns engine state into the text an agent reads. Nothing hidden (no "_eval") goes in."""

from __future__ import annotations

import html
import re

# Base terrain (first letters of the code) -> one display character.
BASE = [
    ("Wog", "~"), ("Wo", "~"), ("Ww", "-"), ("Wwr", "-"), ("Wwf", ","), ("Ss", "%"),
    ("Gg", "."), ("Gs", "."), ("Gd", "."), ("Gll", "."), ("Re", ":"), ("Rd", ":"), ("Rr", ":"), ("Rb", ":"),
    ("Rp", ":"), ("Ds", "_"), ("Dd", "_"), ("Hh", "h"), ("Hhd", "h"), ("Ha", "h"), ("Mm", "M"), ("Md", "M"),
    ("Ms", "M"), ("Mv", "M"), ("X", "X"), ("Q", "X"), ("U", "u"), ("A", "*"), ("Ai", "*"), ("C", "C"),
    ("K", "K"), ("Ch", "C"), ("Kh", "K"), ("Ce", "C"), ("Ke", "K"), ("Chr", "C"), ("Khr", "K"),
    ("Chw", "C"), ("Khw", "K"), ("Tb", "t"), ("Iw", "#"), ("Ur", "u"), ("Uu", "u"), ("Uh", "u"),
]
OVERLAY = [("^F", "f"), ("^V", "V"), ("^B", "="), ("^E", " "), ("^U", " "), ("^D", " "), ("^W", " ")]


def terrain_glyph(code: str) -> str:
    if code == "?":
        return "??"
    base, _, overlay = code.partition("^")
    b = "?"
    best = 0
    for prefix, ch in BASE:
        if base.startswith(prefix) and len(prefix) > best:
            b, best = ch, len(prefix)
    o = " "
    if overlay:
        for prefix, ch in OVERLAY:
            if ("^" + overlay).startswith(prefix):
                o = ch
                break
        else:
            o = "+"
    return b + o


GLYPH_HELP = ("Terrain: . grass/flat  : road  _ sand  h hills  M mountains  - shallow water  , ford  ~ deep water  "
              "% swamp  u cave  * frozen  C castle  K keep (leader recruits from a keep)  X impassable  t/# other. "
              "Second character: f forest  V village  = bridge  + other overlay. ?? = never seen.")


def strip_markup(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text or "")
    return html.unescape(text).strip()


def _unit_line(u: dict, own: bool) -> str:
    atk = "; ".join(f"{a['name']} {a['damage']}-{a['strikes']} {a['range']} {a['type']}"
                    + (f" [{','.join(a['specials'])}]" if a.get("specials") else "") for a in u["attacks"])
    name = strip_markup(str(u.get("name") or ""))
    extra = "".join(f", {v}" for v in (u.get("alignment"),) if v)
    named = f", named {name}" if name and name != u["id"] else ""
    bits = [f"{u['id']} ({u['type']}, L{u['level']}{extra}{named}{', LEADER' if u.get('leader') else ''})",
            f"at {u['x']},{u['y']}", f"HP {u['hp']}/{u['max_hp']}", f"XP {u['xp']}/{u['max_xp']}",
            f"defense here {u['terrain_defense']}%"]
    if u.get("local_lawful_bonus") is not None:
        bits.append(f"lawful bonus here {u['local_lawful_bonus']:+d}%")
    if own:
        bits.append(f"moves {u['moves']}/{u['max_moves']}")
        bits.append(f"attacks left {u['attacks_left']}")
    if u.get("status"):
        bits.append("status " + ",".join(u["status"]))
    if u.get("traits"):
        bits.append("traits " + ",".join(map(str, u["traits"])))
    if u.get("abilities"):
        bits.append("abilities " + ",".join(map(str, u["abilities"])))
    return "  " + " | ".join(bits) + f" | {atk}"


def render_map(state: dict, map_info: dict) -> list[str]:
    rows = [r.split(" ") for r in map_info["rows"]]
    marks: dict[tuple[int, int], str] = {}
    for u in state["units"]:
        marks[(u["x"], u["y"])] = "@"
    for u in state.get("allies", []):
        marks[(u["x"], u["y"])] = "a"
    for u in state["enemies"]:
        marks[(u["x"], u["y"])] = "E"
    fogged = set(state.get("fogged_set", []))
    width = map_info["width"]
    out = ["    " + "".join(f"{x:<3}" if x % 5 == 0 or x == 1 else "   " for x in range(1, width + 1))]
    for y, row in enumerate(rows, start=1):
        cells = []
        for x, code in enumerate(row, start=1):
            g = terrain_glyph(code)
            m = marks.get((x, y))
            if m:
                cell = g[0] + m
            elif f"{x},{y}" in fogged:
                cell = g.lower() if g != "??" else g
            else:
                cell = g
            cells.append(cell + " ")
        out.append(f"{y:>3} " + "".join(cells))
    return out


def _side_row(r: dict) -> str:
    bits = [f"side {r['side']}" + (f" ({strip_markup(r['team'])})" if r.get("team") else ""),
            "enemy" if r.get("enemy") else "ally"]
    for key, label in (("units", "units"), ("villages", "villages"), ("gold", "gold"), ("net_income", "income"),
                       ("upkeep", "upkeep")):
        if r.get(key) is not None:
            bits.append(f"{label} {r[key]}")
    if len(bits) == 2:
        bits.append("details hidden by fog")
    return "  " + ", ".join(bits)


def render_observation(state: dict, map_info: dict | None, notes: list[str] | None = None,
                       include_map: bool = True, story: str | None = None, own_villages: bool = False) -> str:
    """story: text shown since the agent last looked (the harness collects it across decisions).
    If not given, the state's own story field is used. own_villages: list the side's own villages too
    (harness version 4 on; before, they were only counted)."""
    s = state
    if story is None:
        story = s.get("story") or ""
    tod, nxt = s["time_of_day"], s.get("next_time_of_day")
    out = [f"SCENARIO {strip_markup(s['scenario_name'])} ({s['scenario']})   TURN {s['turn']}"
           + (f"/{s['max_turns']}" if s.get("max_turns", -1) and s["max_turns"] > 0 else "")
           + (f" (no turn limit; the benchmark stops the run after turn {s['turn_cap']})" if s.get("turn_cap") else "")
           + f"   TIME OF DAY {tod['name']} (lawful bonus {tod['lawful_bonus']:+d}%)"
           + (f", next turn {nxt['name']} ({nxt['lawful_bonus']:+d}%)" if nxt else "")]
    villages = s.get("villages", [])
    mine = sum(1 for v in villages if v["owner"] == s["side"])
    out.append(f"GOLD {s['gold']}   INCOME {s.get('net_income', '?')} per turn (income {s.get('income', '?')}, "
               f"upkeep {s.get('upkeep', '?')})   VILLAGES yours {mine} of {len(villages)} seen   "
               f"RECALL COST {s['recall_cost']}"
               + (f"   DIFFICULTY {s['difficulty']}" if s.get("difficulty") else ""))
    if notes:
        out += [""] + notes
    if story:
        out += ["", "WHAT HAPPENED", strip_markup(story)]
    obj = strip_markup(s.get("objectives", ""))
    if obj:
        out += ["", "OBJECTIVES", obj]
    out += ["", "YOUR UNITS"] + [_unit_line(u, True) for u in s["units"]]
    if s.get("allies"):
        out += ["", "ALLIED UNITS"] + [_unit_line(u, False) for u in s["allies"]]
    out += ["", "ENEMY UNITS IN SIGHT"] + ([_unit_line(u, False) for u in s["enemies"]] or ["  none"])
    if s.get("recruits"):
        out += ["", "CAN RECRUIT (leader on a keep, onto empty castle hexes connected to it): "
                + ", ".join(f"{r['type']} ({r['cost']}g)" for r in s["recruits"])]
    if s.get("recall_list"):
        out += ["", "RECALL LIST"] + [f"  {r['id']} ({r['type']}, L{r['level']}, XP {r['xp']}/{r['max_xp']}, "
                                       f"{r['cost']}g)" for r in s["recall_list"]]
    if villages:
        theirs = [f"{v['x']},{v['y']}" for v in villages if v["owner"] not in (0, -1, s["side"])]
        free = [f"{v['x']},{v['y']}" for v in villages if v["owner"] == 0]
        unknown = [f"{v['x']},{v['y']}" for v in villages if v["owner"] == -1]
        ours = [f"{v['x']},{v['y']}" for v in villages if v["owner"] == s["side"]]
        out += ["", "VILLAGES  " + (f"yours: {' '.join(ours) or 'none'}   " if own_villages else "")
                + "unowned: " + (" ".join(free) or "none") + "   enemy/other: " + (" ".join(theirs) or "none")
                + (f"   owner unknown (fogged): {' '.join(unknown)}" if unknown else "")]
    if s.get("sides"):
        out += ["", "SIDES"] + [_side_row(r) for r in s["sides"]]
    if s.get("labels"):
        out += ["", "MAP LABELS  " + "   ".join(f"{l['x']},{l['y']}: {strip_markup(l['text'])}" for l in s["labels"])]
    if s.get("items"):
        out += ["", "ITEMS ON THE MAP  " + "   ".join(f"{i['x']},{i['y']}: {i['image']}" for i in s["items"])]
    if s.get("menu_items"):
        out += ["", "MENU ITEMS (use_menu_item)  " + "   ".join(
            f"{m['id']}: {strip_markup(m['description'])}" for m in s["menu_items"])]
    if include_map and map_info:
        out += ["", "MAP (x across, y down; @ your unit, E enemy, a ally; lowercase = fogged)", GLYPH_HELP]
        out += render_map(s, map_info)
    return "\n".join(out)
