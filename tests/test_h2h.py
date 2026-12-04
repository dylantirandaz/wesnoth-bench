"""Head-to-head: two policies in one multiplayer game, each with its own side's view, its own memory schedule,
and a winner decided from who is still standing. Scripted and fake players; no network, no cost."""
import json, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import ClaudePolicy, EndTurnPolicy, hex_neighbors, send
from wesnoth_bench.h2h import MatchConfig, play_match

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

def match(policies, **kw):
    t = Path(tempfile.mkdtemp()) / "m.jsonl"
    s = play_match(policies, MatchConfig(trace_path=t, **kw))
    return s, [json.loads(l) for l in open(t)]

class Seen(EndTurnPolicy):
    """Ends every turn, remembering what each decision showed it."""
    def __init__(self): self.views = []
    def step(self, run):
        st = run.msg.state
        self.views.append((st["side"], {u["side"] for u in st["units"]}, {e["side"] for e in st["enemies"]}, st.get("fog")))
        return super().step(run)

a, b = Seen(), Seen()
s, rows = match({1: a, 2: b}, seed=3, turns=6)
check(all(v[0] == 1 and v[1] == {1} for v in a.views) and all(v[0] == 2 and v[1] == {2} for v in b.views),
      "each player is only ever asked to move its own side, and sees its own units")
check(all(v[3] for v in a.views + b.views) and not any(v[2] for v in a.views + b.views),
      "fog is on, and neither sees the other's units across the map at the start")
check(s["stop_reason"] == "exit" and s["draw"] and s["winner_side"] is None, "both leaders alive when the turns run out: a draw")
check(s["sides"]["1"]["decisions"] == s["sides"]["2"]["decisions"] > 0, f"each side's decisions are counted separately ({s['sides']['1']['decisions']} each)")

class Assassin(EndTurnPolicy):
    """Harness self-test: teleports its leader two hexes from the enemy leader, walks the last step (a real move,
    so its fog updates and the target becomes visible), sets that leader to 1 HP, and attacks."""
    done = False
    def step(self, run):
        if self.done:
            return super().step(run)
        self.done = True
        st = run.msg.state
        truth = run.env.send({"cmd": "__debug_all_units"}).last_result
        foe = next(u for u in truth["units"] if u["side"] != st["side"])
        me = next(u for u in st["units"] if u.get("leader"))
        placed = False
        for n in hex_neighbors(foe["x"], foe["y"]):
            for m in hex_neighbors(*n):
                if m == (foe["x"], foe["y"]) or placed:
                    continue
                if send(run, {"cmd": "__debug_place", "id": me["id"], "x": m[0], "y": m[1]})["ok"]:
                    r = send(run, {"cmd": "move", "unit": me["id"], "x": n[0], "y": n[1]})
                    placed = bool(r and r.get("ok"))
            if placed:
                break
        send(run, {"cmd": "__debug_set_hp", "id": foe["id"], "hp": 1})
        target = next(e["id"] for e in run.msg.state["enemies"] if e.get("leader"))
        send(run, {"cmd": "attack", "unit": me["id"], "target": target})
        return "ok"

for seat in (1, 2):
    pols = {seat: Assassin(), 3 - seat: EndTurnPolicy()}
    s, rows = match(pols, seed=5, turns=8, debug=True)
    end = next((r for r in rows if r["type"] == "scenario_end"), {})
    check(s["winner_side"] == seat and not s["draw"], f"the side that kills the enemy leader wins (killer in seat {seat}; standing {end.get('standing')})")

# Two model players with memory resets every 4 of their own decisions.
def fake():
    B = types.SimpleNamespace; n = [0]
    class Fake:
        def create(self, **kw):
            n[0] += 1
            usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            return B(content=[B(type="tool_use", id=f"t{n[0]}", name="end_turn", input={})], stop_reason="tool_use",
                     usage=usage, model=kw["model"])
    return ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake())))
p1, p2 = fake(), fake()
s, rows = match({1: p1, 2: p2}, seed=2, turns=9, segment=4)
resets = [(r["side"], r["decision"]) for r in rows if r["type"] == "memory_reset"]
want = sorted((side, d) for side in (1, 2) for d in range(4, s["sides"][str(side)]["decisions"], 4))
check(sorted(resets) == want and len(want) >= 2, f"each model's memory resets every 4 of its own decisions ({sorted(resets)})")
check("one-off multiplayer battle" in p1.system and "one-off multiplayer battle" in p2.system, "both are told it is a one-off battle, not a campaign")
start = next(r for r in rows if r["type"] == "start")
check(set(start["match"]) == {"1", "2"} and start["dice"] == "keyed", "the start row records who sat where, and keyed dice")
# Each model must only ever be shown its own side, and a reply's calls must stop when its side's turn ends.
# (Both sides play turn 1, so a check on the turn number alone let one side see the other's view.)
ORC = ("Orc", "Troll", "Wolf", "Goblin", "Naga")
def watcher():
    B = types.SimpleNamespace; seen = []
    class Fake:
        def create(self, **kw):
            msgs = json.loads(json.dumps(kw["messages"], default=str))
            last = msgs[-1]["content"]
            text = last if isinstance(last, str) else "\n".join(str(b.get("content") or b.get("text") or "") for b in last)
            seen.append(text)
            n = len(seen)
            usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            calls = [B(type="tool_use", id=f"t{n}a", name="end_turn", input={}), B(type="tool_use", id=f"t{n}b", name="end_turn", input={})]
            return B(content=calls, stop_reason="tool_use", usage=usage, model=kw["model"])
    return ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake()))), seen
def own_units(text):
    if "YOUR UNITS" not in text:
        return None
    block = text.split("YOUR UNITS", 1)[1].split("\n\n", 1)[0]
    return [l for l in block.splitlines() if l.strip()]
(w1, seen1), (w2, seen2) = watcher(), watcher()
s, rows = match({1: w1, 2: w2}, seed=6, turns=5)
v1 = [u for t in seen1 if (u := own_units(t))]
v2 = [u for t in seen2 if (u := own_units(t))]
check(v1 and all(not any(o in line for line in u for o in ORC) for u in v1),
      f"side 1 (Loyalists) is never shown the Northerners as its units ({len(v1)} views)")
check(v2 and all(any(o in line for line in u for o in ORC) for u in v2),
      f"side 2 (Northerners) is only ever shown its own units ({len(v2)} views)")
check(any("Skipped: your turn ended." in t for t in seen1 + seen2),
      "a call after end_turn in the same reply is skipped, not played on the opponent's turn")
check(s["sides"]["1"]["decisions"] == s["sides"]["2"]["decisions"] > 2, "both sides still play every turn")

# Every faction reaches the engine, from either seat. (An unknown id such as "Knalgans" is not an error in the
# engine: it gives that side a random faction, and did so in the version 4 pilot.)
from wesnoth_bench.h2h import FACTIONS
SIGN = {"Loyalists": "Spearman", "Rebels": "Elvish Fighter", "Northerners": "Orcish Grunt", "Undead": "Skeleton",
        "Knalgan Alliance": "Dwarvish Fighter", "Drakes": "Drake Burner"}
class Recruits(EndTurnPolicy):
    def __init__(self): self.types = None
    def step(self, run):
        if self.types is None:
            self.types = {r["type"] for r in run.msg.state["recruits"]}
        return super().step(run)
got = []
for i, f1 in enumerate(FACTIONS):
    f2 = FACTIONS[(i + 1) % len(FACTIONS)]
    r1, r2 = Recruits(), Recruits()
    match({1: r1, 2: r2}, seed=1, turns=2, factions=(f1, f2))
    got += [(f1, SIGN[f1] in (r1.types or ())), (f2, SIGN[f2] in (r2.types or ()))]
check(all(ok for _, ok in got), f"each of the six factions is the one the side gets, on side 1 and side 2 ({[f for f, ok in got if not ok]} wrong)")
try:
    play_match({1: EndTurnPolicy(), 2: EndTurnPolicy()}, MatchConfig(factions=("Knalgans", "Drakes")))
    check(False, "an unknown faction id is refused")
except ValueError:
    check(True, "an unknown faction id is refused, not left to the engine's random pick")

# Harness version 4: what one player's units go through on the other's turn reaches that player, and only that player.
def chooser():
    """A model player that ends every turn and picks option 2 at any in-game choice; keeps every prompt it was sent."""
    B = types.SimpleNamespace; seen = []
    class Fake:
        def create(self, **kw):
            msgs = json.loads(json.dumps(kw["messages"], default=str))
            last = msgs[-1]["content"]
            seen.append(last if isinstance(last, str) else "\n".join(str(b.get("content") or b.get("text") or "") for b in last))
            names = {t["name"] for t in kw.get("tools") or []}
            n = len(seen)
            call = (B(type="tool_use", id=f"c{n}", name="choose_option", input={"option": 2}) if "choose_option" in names
                    else B(type="tool_use", id=f"c{n}", name="end_turn", input={}))
            usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            return B(content=[call], stop_reason="tool_use", usage=usage, model=kw["model"])
    return ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake()))), seen

class Striker(EndTurnPolicy):
    """Harness self-test: on its first turn, puts a Spearman of its own next to its leader and an enemy Troll Whelp
    one XP short of leveling next to that, and attacks the Whelp (the defender levels up on this side's turn).
    Afterwards keeps the text it was shown and any choice it was asked to make."""
    def __init__(self): self.done, self.later, self.asked = False, [], []
    def choose(self, run, choice):
        self.asked.append(choice); return 1
    def step(self, run):
        st = run.msg.state
        if self.done:
            self.later.append(run.take_story())
            return super().step(run)
        self.done = True
        me = next(u for u in st["units"] if u.get("leader"))
        foe_side = 3 - st["side"]
        for n in hex_neighbors(me["x"], me["y"]):
            r = send(run, {"cmd": "__debug_unit", "type": "Spearman", "side": st["side"], "x": n[0], "y": n[1]})
            if not (r and r.get("ok")):
                continue
            for m in hex_neighbors(*n):
                r2 = send(run, {"cmd": "__debug_unit", "type": "Troll Whelp", "side": foe_side, "x": m[0], "y": m[1], "xp_short": 1})
                if r2 and r2.get("ok"):
                    spear = next(u["id"] for u in run.msg.state["units"] if u["type"] == "Spearman")
                    whelp = next(e["id"] for e in run.msg.state["enemies"] if e["type"] == "Troll Whelp")
                    self.attack = send(run, {"cmd": "attack", "unit": spear, "target": whelp})
                    run.take_story()        # its own turn's text so far
                    return super().step(run)
        raise AssertionError("no room for the test units")

for seat in (1, 2):
    striker, (model, seen) = Striker(), chooser()
    s, rows = match({seat: striker, 3 - seat: model}, seed=5, turns=3, debug=True)
    check(striker.attack and striker.attack.get("ok") is not False, f"the test attack went ahead (striker in seat {seat})")
    choice = next((r for r in rows if r["type"] == "choice"), None)
    check(choice and choice.get("side") == 3 - seat and choice["picked"] == 2 and not striker.asked,
          f"a unit that levels up defending is advanced by its own player, not the attacker or option 1 (seat {seat}: {choice})")
    check(any(r["type"] == "choice_reply" and r.get("side") == 3 - seat and r["calls"][0]["name"] == "choose_option" for r in rows),
          "the choice conversation's reply is in the trace, on the chooser's side")
    prompt = next((t for t in seen if "The game is asking you to choose" in t), "")
    check(prompt and "CURRENT STATE" not in prompt,
          "the level-up prompt on the other player's turn does not show that player's view")
    at = next((i for i, t in enumerate(seen) if "The game is asking you to choose" in t), len(seen))
    first_view = next((t for t in seen[at:] if "YOUR UNITS" in t), "")     # its first look after the attack
    check("[enemy turn]" in first_view and "Troll" in first_view.split("[enemy turn]", 1)[1],
          f"the attacked player is told about the attack on its unit (seat {3 - seat})")
    check("advanced into Troll Rocklobber" in first_view and any(
              "Troll Rocklobber" in l for l in own_units(first_view) or []),
          "and sees its own level-up, with the unit it picked")
    check(not any("[enemy turn]" in t or "level up" in t for t in striker.later),
          "the attacker is not sent the defender's attack report or level-up")

# A turn the harness ends is reported to the player whose turn it was, not the next one to look.
def stubborn():
    """A model player that never ends its turn (it only saves notes)."""
    B = types.SimpleNamespace; seen = []
    class Fake:
        def create(self, **kw):
            msgs = json.loads(json.dumps(kw["messages"], default=str))
            last = msgs[-1]["content"]
            seen.append(last if isinstance(last, str) else "\n".join(str(b.get("content") or b.get("text") or "") for b in last))
            usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            return B(content=[B(type="tool_use", id=f"s{len(seen)}", name="update_notes", input={"notes": "x"})],
                     stop_reason="tool_use", usage=usage, model=kw["model"])
    return ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake()))), seen
NOTE = "your previous turn was ended by the game"
(p1, seen1), (p2, seen2) = stubborn(), watcher()
s, rows = match({1: p1, 2: p2}, seed=4, turns=3, max_replies_per_turn=2)
check(any(r["type"] == "forced_end_turn" and r["side"] == 1 for r in rows), "the harness ends side 1's turns")
check(any(NOTE in t for t in seen1) and not any(NOTE in t for t in seen2),
      "only the side whose turn was ended is told so")
check(any("VILLAGES  yours:" in t for t in seen2), "views list the side's own villages")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
