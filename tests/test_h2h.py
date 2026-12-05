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

def match(policies, harness=None, **kw):
    t = Path(tempfile.mkdtemp()) / "m.jsonl"
    s = play_match(policies, MatchConfig(trace_path=t, **kw), harness=harness)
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
# ---- Harness version 5: each side names units in its own sequence (no count of the other's units leaks through) ----
import re
from wesnoth_bench.agent import HARNESS_VERSION, build_command
from wesnoth_bench import h2h as h2h_mod
from wesnoth_bench import replay as replay_mod
from wesnoth_bench.replay import ReplayPolicy
check(HARNESS_VERSION >= 5, "new head-to-head games are played under harness version 5 or later")

class Script(EndTurnPolicy):
    """A scripted player whose commands name units, logged as a model's are (model and action rows) so the game can
    be replayed: recruits two of its cheapest units on its first turn, then moves each recruit a hex, by its name.
    Keeps every unit name it was shown, its own and enemies'."""
    def __init__(self): self.turns, self.names, self.results = 0, [], []
    def describe(self): return {"name": "script"}
    def look(self, view):
        st = view.msg.state
        self.names += [u["id"] for u in st["units"] + st["enemies"]]
    def act(self, view, tool, args):
        res = send(view, build_command(tool, args))
        view.log(type="action", tool=tool, input=args, result=json.dumps(res))
        self.results.append((tool, args, bool(res) and res.get("ok") is not False))
        return res or {}
    def step(self, view):
        st = view.msg.state
        self.look(view)
        view.log(type="model", calls=[])
        if self.turns == 0:
            me = next(u for u in st["units"] if u.get("leader"))
            kind = min(st["recruits"], key=lambda r: r["cost"])["type"]
            made = 0
            for x, y in hex_neighbors(me["x"], me["y"]):
                if made < 2 and self.act(view, "recruit", {"type": kind, "x": x, "y": y}).get("ok"):
                    made += 1
                    self.look(view)
        else:
            for u in [u for u in st["units"] if not u.get("leader")]:
                for x, y in hex_neighbors(u["x"], u["y"]):
                    if self.act(view, "move", {"unit": u["id"], "x": x, "y": y}).get("ok"):
                        break
        self.turns += 1
        self.act(view, "end_turn", {})
        return "ok"

def numbers(names, side=None):
    """The numbers in generic units' names (named units such as leaders keep their own ids), and the marks."""
    out, marks = [], set()
    for n in dict.fromkeys(names):              # each unit once, in the order first shown
        m = re.match(r"^[A-Z][A-Za-z ]*#([a-z]?)(\d+)$", n)
        if m:
            marks.add(m.group(1)); out.append(int(m.group(2)))
    return out, marks

for factions in (("Loyalists", "Northerners"), ("Loyalists", "Loyalists")):
    p1, p2 = Script(), Script()
    s5, rows5 = match({1: p1, 2: p2}, seed=3, turns=3, factions=factions)
    start5 = next(r for r in rows5 if r["type"] == "start")
    (n1, m1), (n2, m2) = numbers(p1.names), numbers(p2.names)
    mirror = " (mirror)" if factions[0] == factions[1] else ""
    check(start5["harness"] == HARNESS_VERSION and n1 and n2, f"a version {HARNESS_VERSION} game was played and units were named{mirror}")
    check(n1 == list(range(1, len(n1) + 1)) and n2 == list(range(1, len(n2) + 1)),
          f"each side's numbers count only the units it has seen, 1, 2, 3... with no gaps{mirror} ({n1}, {n2})")
    check(m1 == {"a"} and m2 == {"b"} and not set(p1.names) & {n for n in p2.names if "#" in n},
          f"each side's names carry its own mark, so no name stands for two units{mirror} ({m1}, {m2})")
    check(all(ok for tool, _, ok in p1.results + p2.results if tool == "move") and any(t == "move" for t, _, _ in p1.results),
          f"units are moved by the names their own side was shown{mirror}")

# The same game under version 4's rules: one shared sequence, and the gaps show the other side's recruits.
q1, q2 = Script(), Script()
s4, rows4 = match({1: q1, 2: q2}, seed=3, turns=3, harness=4)
(o1, mk1), (o2, mk2) = numbers(q1.names), numbers(q2.names)
check(next(r for r in rows4 if r["type"] == "start")["harness"] == 4 and mk1 | mk2 == {""},
      "a game played under version 4 keeps its old names (Type#N, one sequence)")
check(o1 != list(range(1, len(o1) + 1)) or o2 != list(range(1, len(o2) + 1)),
      f"(and under version 4 a side's numbers skip the other's units: the leak this version closes; {o1}, {o2})")
check("max_cost_usd_per_side" not in next(r for r in rows4 if r["type"] == "start") and "forfeit_side" not in s4,
      "version 4 games keep version 4's summary: no per-side cap, no forfeits")

# A replay feeds back the recorded commands, which name units: it must use the recorded game's numbering.
def replayed_ok(rows, harness):
    got, orig = [], replay_mod.send
    def spy(run, cmd):
        res = orig(run, cmd)
        got.append(bool(res) and res.get("ok") is not False)
        return res
    replay_mod.send = spy
    try:
        start = next(r for r in rows if r["type"] == "start")
        pols = {side: ReplayPolicy([start] + [r for r in rows if r.get("side") == side]) for side in (1, 2)}
        t = Path(tempfile.mkdtemp()) / "replay.jsonl"
        play_match(pols, MatchConfig(seed=start["seed"], turns=start["turns"], factions=tuple(start["factions"]),
                                     trace_path=t, max_cost_usd=float("inf")), harness=harness)
    finally:
        replay_mod.send = orig
    did = lambda res: bool(res) and res.get("ok") is not False       # (an end_turn that hands over returns no result)
    want = [did(json.loads(r["result"])) for r in rows if r["type"] == "action"]
    return got == want, sum(1 for g, w in zip(got, want) if g != w)
same4, _ = replayed_ok(rows4, 4)
check(same4, "a version 4 game replayed under version 4's numbering: every recorded command does what it did")
same_wrong, bad = replayed_ok(rows4, 5)
check(not same_wrong and bad > 0, f"(replayed under the new numbering, its commands name units that do not exist: {bad} differ)")
same5, _ = replayed_ok(rows5, HARNESS_VERSION)
check(same5, "a version 5 game replays under its own numbering")
import subprocess
REPO = Path(__file__).resolve().parent.parent
for label, rows in (("4", rows4), ("5", rows5)):
    f = Path(tempfile.mkdtemp()) / f"v{label}.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = subprocess.run([sys.executable, str(REPO / "scripts/replay_match.py"), str(f), "--spectate", str(f.with_suffix(".spec"))],
                         capture_output=True, text=True, cwd=REPO)
    check(out.returncode == 0 and '"replay_matches_original": true' in out.stdout,
          f"scripts/replay_match.py replays a version {label} game with the version it was played under"
          + ("" if out.returncode == 0 else f" ({(out.stdout + out.stderr)[-600:]})"))

# An engine that does not give per-side names (built from an older patch) is refused, not played with the leak.
real_env = h2h_mod.WesnothEnv
h2h_mod.WesnothEnv = lambda *a, **kw: real_env(*a, **{**kw, "aliases": "shared"})
try:
    play_match({1: EndTurnPolicy(), 2: EndTurnPolicy()}, MatchConfig(turns=2))
    check(False, "a version 5 game on an engine with shared names is refused")
except RuntimeError as e:
    check("own unit names" in str(e), "a version 5 game on an engine with shared names is refused")
finally:
    h2h_mod.WesnothEnv = real_env

# What one side is told about units names them as that side knows them: a unit it was never shown goes by its type,
# where version 4 gave the name the other side had numbered it with.
for harness in (HARNESS_VERSION, 4):
    for seat in (1, 2):
        striker, (model, seen) = Striker(), chooser()
        match({seat: striker, 3 - seat: model}, seed=5, turns=3, debug=True, harness=harness)
        report = next((l for t in seen for l in t.splitlines() if "[enemy turn]" in l), "")
        if harness == 4:
            check(re.search(r"\(Spearman#\d+\)", report),
                  f"(under version 4 the attacked player read the attacker's number for a unit it never saw: {report[:70]!r})")
            continue
        check("(Spearman)" in report and "(Troll Whelp)" in report and "#" not in report,
              f"the [enemy turn] report names units only as the attacked player knows them (seat {3 - seat}: {report[:70]!r})")

# ---- Harness version 5: each side has its own cost cap; passing it or refusing loses the game ----
class Spender(EndTurnPolicy):
    """Ends every turn, spending `per_turn` dollars each time (or failing in the way given, on its second turn)."""
    def __init__(self, per_turn=0.0, fail=None, wallet=None):
        self.per_turn, self.fail, self.n, self.wallet = per_turn, fail, 0, wallet if wallet is not None else [0.0]
    def describe(self): return {"name": "spender"}
    def cost_usd(self): return self.wallet[0]
    def step(self, run):
        self.n += 1
        if self.fail and self.n == 2:
            if self.fail == "crash":
                raise RuntimeError("API error 400")
            if self.fail in ("refusal", "stalled"):
                return self.fail
        self.wallet[0] += self.per_turn
        return super().step(run)

for seat in (1, 2):
    s, rows = match({seat: Spender(12.0), 3 - seat: Spender(1.0)}, seed=2, turns=8, max_cost_usd_per_side=30.0)
    check(s["stop_reason"] == "cost_cap" and s["failed_side"] == seat and s["forfeit_side"] == seat
          and s["winner_side"] == 3 - seat and not s["draw"],
          f"a side that passes its own cap loses the game (spender in seat {seat}: {s['stop_reason']}, forfeit {s.get('forfeit_side')}, winner {s['winner_side']})")
    check(s["sides"][str(seat)]["cost_usd"] > 30.0 >= s["sides"][str(3 - seat)]["cost_usd"],
          "it is stopped at its first decision after passing it")
s, _ = match({1: Spender(7.0), 2: Spender(7.0)}, seed=2, turns=4, max_cost_usd_per_side=30.0, max_cost_usd=30.0)
check(s["stop_reason"] == "exit" and s["forfeit_side"] is None and s["sides"]["1"]["cost_usd"] + s["sides"]["2"]["cost_usd"] > 30,
      "the cap is per side: two sides together past the old shared cap play on")
s, _ = match({1: Spender(7.0), 2: Spender(7.0)}, seed=2, turns=4, max_cost_usd=30.0, harness=4)
check(s["stop_reason"] == "cost_cap" and s["failed_side"] is None and "forfeit_side" not in s,
      "under version 4 the cap stays shared and stopping on it forfeits nothing")
for seat in (1, 2):
    s, _ = match({seat: Spender(fail="refusal"), 3 - seat: Spender()}, seed=2, turns=4)
    check(s["stop_reason"] == "refusal" and s["forfeit_side"] == seat and s["winner_side"] == 3 - seat,
          f"a side that refuses loses the game (seat {seat})")
for fail in ("crash", "stalled"):
    s, _ = match({1: Spender(fail=fail), 2: Spender()}, seed=2, turns=4)
    check(s["stop_reason"] in ("crashed", "stalled") and s["failed_side"] == 1 and s["forfeit_side"] is None
          and s["winner_side"] is None and not s["draw"],
          f"an API or harness failure ({s['stop_reason']}) is no one's forfeit: the game is played again")
s, _ = match({1: Spender(fail="refusal"), 2: Spender()}, seed=2, turns=4, harness=4)
check(s["stop_reason"] == "refusal" and "forfeit_side" not in s and s["winner_side"] is None,
      "under version 4 a refusal forfeits nothing (that game was never rated)")
wallet = [0.0]          # both sides' spending passes the cap at once (as an in-game choice on the other's turn can)
s, _ = match({1: Spender(20.0, wallet=wallet), 2: Spender(0.0, wallet=wallet)}, seed=2, turns=4, max_cost_usd_per_side=30.0)
check(s["stop_reason"] == "cost_cap" and s["failed_side"] is None and s["forfeit_side"] is None,
      "both sides over the cap at once is no one's forfeit")

# scripts/h2h.py keeps a forfeited game (playing it again would give the side that forfeited another try).
sys.path.insert(0, str(REPO / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("h2h_script", REPO / "scripts/h2h.py")
h2h_script = importlib.util.module_from_spec(spec); spec.loader.exec_module(h2h_script)
check(h2h_script.finished({"stop_reason": "exit"}) and h2h_script.finished({"stop_reason": "refusal", "forfeit_side": 2})
      and h2h_script.finished({"stop_reason": "cost_cap", "forfeit_side": 1}),
      "scripts/h2h.py counts a game that ended, or that a side forfeited, as finished")
check(not h2h_script.finished({"stop_reason": "crashed", "forfeit_side": None}) and not h2h_script.finished(None)
      and not h2h_script.finished({"stop_reason": "cost_cap"}),
      "and plays again one stopped by a failure, or (version 4) by the shared cap")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
