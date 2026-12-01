"""Keyed dice: the same attack in the same situation rolls the same dice, whatever happened before it.

Two games from one seed are staged identically, then split: game A has an unrelated fight first, game B does
not. Then both make the same attack. With keyed dice that attack must come out the same in both games; with
the engine's original dice it usually does not (the first fight used up draws), which shows the test can tell.
Uses the debug-only commands, so it runs only in harness self-tests.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.env import WesnothEnv
from wesnoth_bench.agent import Run, RunConfig, send, advance_events, hex_neighbors

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)


def place_next_to(run, unit, enemy, taken):
    for hx, hy in hex_neighbors(enemy["x"], enemy["y"]):
        if (hx, hy) in taken:
            continue
        if send(run, {"cmd": "__debug_place", "id": unit["id"], "x": hx, "y": hy})["ok"]:
            taken.add((hx, hy))
            return True
    return False


def game(seed, dice, first_fight):
    """Returns (hp of our unit, hp of its target) after the shared attack, or None if staging failed."""
    env = WesnothEnv(campaign="Two_Brothers", difficulty=1, seed=seed, debug=True, dice=dice)
    run = Run(RunConfig(campaign="Two_Brothers", difficulty=1, seed=seed, debug=True, dice=dice), env)
    try:
        run.msg = env.start()
        advance_events(run)
        for _ in range(8):                           # let the enemy come into view
            if len([e for e in run.msg.state["enemies"] if not e["leader"]]) >= 2:
                break
            send(run, {"cmd": "end_turn"})
        st = run.msg.state
        mine = sorted((u for u in st["units"] if not u["leader"] and u["attacks_left"] > 0), key=lambda u: u["id"])
        foes = sorted((e for e in st["enemies"] if not e["leader"]), key=lambda e: e["id"])
        if len(mine) < 2 or len(foes) < 2:
            return None
        (p, q), (e1, e2) = mine[:2], foes[:2]
        taken = {(u["x"], u["y"]) for u in st["units"]} | {(e["x"], e["y"]) for e in st["enemies"]}
        if not (place_next_to(run, p, e1, taken) and place_next_to(run, q, e2, taken)):
            return None
        if first_fight:
            send(run, {"cmd": "attack", "unit": q["id"], "target": e2["id"]})
        r = send(run, {"cmd": "attack", "unit": p["id"], "target": e1["id"]})
        if not r or r.get("ok") is False:
            return None
        st = run.msg.state
        hp = lambda xs, i: next((u["hp"] for u in xs if u["id"] == i), 0)     # 0: died
        return hp(st["units"], p["id"]), hp(st["enemies"], e1["id"])
    finally:
        env.close()


tried = []
for seed in (11, 12, 13, 14):
    a, b = game(seed, "keyed", True), game(seed, "keyed", False)
    if a is None or b is None:
        print(f"   seed {seed}: could not stage the fights")
        continue
    sa, sb = game(seed, "stream", True), game(seed, "stream", False)
    tried.append((seed, a, b, sa, sb))
    print(f"   seed {seed}: keyed {a} vs {b}; original dice {sa} vs {sb}")
    if sa != sb:
        break
check(tried, "the two fights could be staged")
check(all(a == b for _, a, b, _, _ in tried), "keyed dice: the shared attack comes out the same after a different first fight")
check(any(sa != sb for *_, sa, sb in tried), "original dice: the first fight shifts the shared attack's rolls (so the test can tell)")
k1, k2 = game(11, "keyed", True), game(11, "keyed", True)
check(k1 == k2 and k1 is not None, "keyed dice are deterministic for a seed")

# Whole games: keyed dice replay exactly (resume and replay depend on it), and they are really in use.
import json, tempfile
from wesnoth_bench.agent import run_campaign, GreedyAttackPolicy
def record(dice):
    d = Path(tempfile.mkdtemp())
    run_campaign(GreedyAttackPolicy(), RunConfig(campaign="Two_Brothers", difficulty=1, seed=3, max_decisions=400,
                                                 trace_path=d / "t.jsonl", dice=dice))
    rows = [json.loads(l) for l in open(d / "t.jsonl")]
    for r in rows:
        r.pop("wall_seconds", None)
        r.pop("dice", None)
    return rows
k1, k2, st = record("keyed"), record("keyed"), record("stream")
check(k1 == k2, f"a whole game with keyed dice is the same every time ({len(k1)} rows)")
check(k1 != st, "keyed dice change the game compared with the original dice")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
