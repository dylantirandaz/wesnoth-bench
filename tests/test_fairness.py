"""Adversarial checks on what the agent can learn and do, and on how it is scored.

Uses debug-only ground-truth commands (__debug_*) that exist only when WesnothEnv(debug=True).
Scored runs never set it; check 1 confirms the commands are refused otherwise.
"""
import json, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.env import WesnothEnv
from wesnoth_bench.agent import Run, RunConfig, build_command, send, advance_events, _strip_hidden, hex_neighbors
from wesnoth_bench.render import render_observation, strip_markup as strip

failures = []
def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    if not cond:
        failures.append(label)

def pump(env, m):
    while m.kind not in ("decision", "exit"):
        m = env.send({"choice": 1}) if m.kind == "choice" else env.ack()
    return m

def first_decision(env):
    return pump(env, env.start())

def end_turn(env):
    return pump(env, env.send({"cmd": "end_turn"}))

GENERIC = re.compile(r"^[A-Z][A-Za-z' ]*-\d+$")      # the engine's own "<type>-<N>" ids

# 1. Debug commands are off unless the harness asks, even if the shell sets the variable.
os.environ["WESNOTH_BENCH_DEBUG"] = "1"
env = WesnothEnv(campaign="Two_Brothers", difficulty=1)
try:
    first_decision(env)
    r = env.send({"cmd": "__debug_all_units"}).last_result
    check(r == {"ok": False, "error": "unknown command"}, "debug commands are refused in a normal run (shell variable ignored)")
finally:
    env.close()
del os.environ["WESNOTH_BENCH_DEBUG"]

# 1b. The spectator stream (full game state, for the live viewer) is off unless asked for, and asking for it
#     does not change the game: same seed, same policy, with and without it, gives the same game record.
env = WesnothEnv(campaign="Two_Brothers", difficulty=1, seed=1)
try:
    m = first_decision(env)
    for _ in range(3):
        m = end_turn(env)
    check(not any(t.get("kind") == "spectate" for t in env.transcript),
          "no spectator data is streamed unless the harness asks for it")
finally:
    env.close()

import tempfile
from wesnoth_bench.agent import run_campaign, GreedyAttackPolicy
def greedy_record(spectate):
    d = Path(tempfile.mkdtemp())
    cfg = RunConfig(campaign="Two_Brothers", difficulty=1, seed=3, max_decisions=400, trace_path=d / "t.jsonl",
                    spectate_path=d / "s.jsonl" if spectate else None)
    run_campaign(GreedyAttackPolicy(), cfg)
    rows = [json.loads(l) for l in open(d / "t.jsonl")]
    for r in rows:
        r.pop("wall_seconds", None)
    spect = [json.loads(l) for l in open(d / "s.jsonl")] if spectate else []
    return rows, spect
plain, _ = greedy_record(False)
watched, stream = greedy_record(True)
fights = sum(1 for r in plain if r["type"] == "attack_eval")
deaths = sum(1 for r in plain if r["type"] == "unit_died")
check(plain == watched and fights > 0 and deaths > 0,
      f"spectating a live game leaves its record unchanged ({len(plain)} rows, {fights} attacks, {deaths} deaths)")
check(any(e["ev"] == "attack" for e in stream) and any(e["ev"] == "turn" for e in stream),
      "the live spectator stream has the fights and the turn snapshots")

# 2. Tool input cannot select another engine command.
c = build_command("move", {"unit": "a", "x": 1, "y": 2, "cmd": "__debug_victory", "full_state": True})
check(c == {"unit": "a", "x": 1, "y": 2, "cmd": "move"}, "injected 'cmd' and unknown fields are dropped")
c = build_command("attack", {"unit": {"nested": 1}, "target": "x"})
check("unit" not in c, "non-scalar field values are dropped")

# 3. Hidden information under fog.
tested_hidden = False
for campaign, scenario in [("Heir_To_The_Throne", "04_The_Bay_of_Pearls"), ("Heir_To_The_Throne", "01_The_Elves_Besieged"),
                           ("The_South_Guard", "05_Choice_in_the_Fog"), ("Eastern_Invasion", "01_Eastern_Invasion")]:
    env = WesnothEnv(campaign=campaign, difficulty=1, scenario=scenario, debug=True)
    try:
        m = first_decision(env)
        if m.kind != "decision":
            continue
        hidden = []
        for _ in range(6):                       # let a few turns pass so enemies spread into fog
            truth = env.send({"cmd": "__debug_all_units"}).last_result
            hidden = [u for u in truth["units"] if not u["visible"] and u["side"] != m.state["side"]]
            if hidden:
                break
            m = end_turn(env)
            if m.kind != "decision":
                break
        if m.kind != "decision" or not hidden:
            continue
        tested_hidden = True
        m = env.send({"cmd": "reach", "unit": m.state["units"][0]["id"]})     # a fresh state after the probe
        st = m.state
        visible_ids = {u["id"] for u in st["enemies"] + st["allies"]}
        hidden_names = {h["id"] for h in hidden} | {h["alias"] for h in hidden if h.get("alias")}
        check(not (hidden_names & visible_ids), f"{scenario}: {len(hidden)} hidden units absent from the state")
        own = st["units"][0]["id"]
        ghost = "No_Such_Unit_123"
        names = list(dict.fromkeys([hidden[0]["id"], hidden[0].get("alias") or hidden[0]["id"]]))
        for probe in ("preview_attack", "unit_info", "enemy_reach", "attack"):
            key = "unit" if probe == "unit_info" else "target"
            base = {"cmd": probe, "unit": own} if probe in ("preview_attack", "attack") else {"cmd": probe}
            r_ghost = _strip_hidden(env.send({**base, key: ghost}).last_result)
            for n in names:
                msg = env.send({**base, key: n})
                check(msg.kind == "decision" and _strip_hidden(msg.last_result) == r_ghost,
                      f"{scenario}: {probe} on a hidden unit ({'alias' if '#' in n else 'engine id'}) answers like a nonexistent id")
        obs = render_observation(st, st.get("map"))
        check(not any(n in obs for n in hidden_names), f"{scenario}: hidden unit names not in the rendered observation")
        state_v = {(v["x"], v["y"]): v["owner"] for v in st["villages"]}
        fogged_other = [v for v in truth["villages"] if v["fogged"] and v["owner"] != st["side"]]
        leaks = [v for v in fogged_other if state_v.get((v["x"], v["y"])) not in (-1, None)]
        check(fogged_other and not leaks,
              f"{scenario}: {len(fogged_other)} fogged villages not ours all show owner unknown (no flag drawn)")
        ids = [u["id"] for u in st["units"] + st["enemies"] + st["allies"]] + [r["id"] for r in st["recall_list"]]
        check(not [i for i in ids if GENERIC.match(i)], f"{scenario}: no engine unit counters ('Type-N') in the state")
        break
    finally:
        env.close()
check(tested_hidden, "found a state with hidden enemy units to test against")

# 4. Difficulty and seed are the ones asked for.
traits = {}
for diff, seed, want in ((1, 7, "EASY"), (1, 7, "EASY"), (2, 8, "HARD")):     # Two Brothers has two levels
    env = WesnothEnv(campaign="Two_Brothers", difficulty=diff, seed=seed)
    try:
        st = first_decision(env).state
        check(st["difficulty"] == want, f"difficulty {diff} plays as {want} (got {st['difficulty']})")
        traits.setdefault(seed, []).append([(u["id"], tuple(u["traits"])) for u in st["units"]])
    finally:
        env.close()
env = WesnothEnv(campaign="Two_Brothers", difficulty=3)
try:
    try:
        m = first_decision(env)
    except RuntimeError:
        m = None
    check(m is None or m.kind == "exit", "a difficulty level the campaign lacks is an error, not a silent fallback")
finally:
    env.close()
from wesnoth_bench.agent import run_baseline
import tempfile
def baseline_trace(seed):
    out = Path(tempfile.mkdtemp()) / "t.jsonl"
    run_baseline(RunConfig(campaign="The_South_Guard", difficulty=1, seed=seed, trace_path=out))
    return [l for l in out.read_text().splitlines() if '"summary"' not in l]
a, b, c = baseline_trace(1), baseline_trace(1), baseline_trace(2)
check(a == b, "the same seed replays the same game, enemy AI included")
check(a != c, "a different seed gives a different game")
check(traits[7][0] == traits[7][1], "the same seed gives the same unit traits")
check(traits[7][0] != traits[8][0], "a different seed gives different unit traits")
check(any(t for _, t in traits[7][0]), "unit traits are shown")

# 5. Dialogue, choices, aliases, enemy reach, preview rules, and attack scoring, through the harness itself.
cfg = RunConfig(campaign="Two_Brothers", difficulty=1, seed=3, debug=True)
env = WesnothEnv(campaign=cfg.campaign, difficulty=1, seed=3, debug=True)
run = Run(cfg, env)
try:
    run.msg = env.start()
    advance_events(run)
    st = run.msg.state
    opening = run.take_story()
    check("Baran: " in opening and "Arvith: " in opening, "dialogue lines carry the right speaker names")
    me = st["units"][1]["id"]

    send(run, {"cmd": "__debug_message", "speaker": "narrator", "text": "LINE-ONE"})
    send(run, {"cmd": "reach", "unit": me})
    send(run, {"cmd": "__debug_message", "speaker": "narrator", "text": "LINE-TWO"})
    send(run, {"cmd": "reach", "unit": me})
    told = run.take_story()
    check("LINE-ONE" in told and "LINE-TWO" in told, "dialogue shown mid-reply reaches the next observation")
    send(run, {"cmd": "__debug_message", "speaker": "Nobody_Here", "text": "GHOST-LINE"})
    send(run, {"cmd": "reach", "unit": me})
    check("GHOST-LINE" not in run.take_story(), "a message whose speaker is absent (never shown in game) is not relayed")

    msg = env.send({"cmd": "__debug_choice"})
    check(msg.kind == "choice" and msg.raw.get("options") == ["North road", "South road", "Stay"],
          "a [message] with options is forwarded to the harness as a choice")
    res = env.send({"choice": 2})
    check(res.kind == "decision" and res.last_result.get("picked") == "south", "picking option 2 takes effect")
    run.msg = res
    advance_events(run)
    check("you chose: South road" in run.take_story(), "the question and the answer stay in the main record")

    # Recruit, then check the alias form.
    st = run.msg.state
    leader = next(u for u in st["units"] if u["leader"])
    r = None
    for nx, ny in hex_neighbors(leader["x"], leader["y"]):
        r = send(run, {"cmd": "recruit", "type": st["recruits"][0]["type"], "x": nx, "y": ny})
        if r and r.get("ok"):
            break
    if r and r.get("ok"):
        send(run, {"cmd": "reach", "unit": me})
        new = [u["id"] for u in run.msg.state["units"] if u["id"] not in {x["id"] for x in st["units"]}]
        check(len(new) == 1 and re.match(r"^[A-Z][A-Za-z ]*#\d+$", new[0]), f"a recruit gets an alias ({new})")
    else:
        print("   (skipped alias check: no recruit hex free)")

    # Stage a fight: put one of our units next to an enemy that is not the leader, then next to the leader.
    for _ in range(4):
        if [e for e in run.msg.state["enemies"] if not e["leader"]]:
            break
        send(run, {"cmd": "end_turn"})
    st = run.msg.state
    grunt = next((e for e in st["enemies"] if not e["leader"]), None)
    check(grunt is not None, "an enemy recruit is in sight for the attack checks")
    if grunt:
        er = send(run, {"cmd": "enemy_reach", "target": grunt["id"]})
        check(er["ok"] and len(er["reach"]) > 1, f"enemy_reach shows a full move range ({len(er['reach'])} hexes)")
        truth = env.send({"cmd": "__debug_all_units"}).last_result
        run.msg = env.send({"cmd": "reach", "unit": me})
        engine_id = next(u["id"] for u in truth["units"] if u.get("alias") == grunt["id"])
        attacker = next(u for u in run.msg.state["units"] if not u["leader"] and u["attacks_left"] > 0)
        spots = [h for h in hex_neighbors(grunt["x"], grunt["y"])]
        placed = None
        for hx, hy in spots:
            if send(run, {"cmd": "__debug_place", "id": attacker["id"], "x": hx, "y": hy})["ok"]:
                placed = (hx, hy)
                break
        far = next(((x, y) for x, y in [(grunt["x"] + 4, grunt["y"]), (grunt["x"] - 4, grunt["y"])]), None)
        pv = send(run, {"cmd": "preview_attack", "unit": attacker["id"], "target": grunt["id"], "from_x": far[0], "from_y": far[1]})
        check(pv["ok"] is False, "preview from a hex not next to the target is refused")
        send(run, {"cmd": "__debug_set_hp", "id": engine_id, "hp": 1})
        pv = send(run, {"cmd": "preview_attack", "unit": attacker["id"], "target": grunt["id"]})
        check(pv["ok"] and {"damage", "strikes", "chance_to_hit", "chance_to_die", "hp_odds_percent"} <= set(pv["preview"]["you"]),
              "preview gives the attack dialog numbers")
        # Independent re-derivation of the dialog's preselected weapon (battle_context::better_combat, harm 0.5).
        per = {}
        for w in range(1, len(attacker["attacks"]) + 1):
            q = send(run, {"cmd": "preview_attack", "unit": attacker["id"], "target": grunt["id"], "weapon": w})
            if q["ok"]:
                per[w] = q["preview"]
        def better(a, b, harm=0.5):
            x = a["target"]["chance_to_die"] - a["you"]["chance_to_die"] * harm
            y = b["target"]["chance_to_die"] - b["you"]["chance_to_die"] * harm
            if abs(x - y) > 0.01:
                return x > y
            x = a["you"]["expected_hp_after"] * harm - a["target"]["expected_hp_after"]
            y = b["you"]["expected_hp_after"] * harm - b["target"]["expected_hp_after"]
            if abs(x - y) > 0.01:
                return x > y
            return a["target"]["expected_hp_after"] < b["target"]["expected_hp_after"]
        best_w = None
        for w in sorted(per):
            if best_w is None or better(per[w], per[best_w]):
                best_w = w
        check(pv["weapon"] == best_w, f"the default weapon is the one the attack dialog preselects ({pv['weapon']} vs {best_w}, {len(per)} weapons)")
        n0 = len([t for t in run.trace if t["type"] == "attack_eval"])
        r = send(run, {"cmd": "attack", "unit": attacker["id"], "target": grunt["id"]})
        evals = [t for t in run.trace if t["type"] == "attack_eval"]
        check(placed and r and r.get("ok") and len(evals) == n0 + 1, "an attack that kills is scored")
        check(evals and evals[-1]["chosen"]["weapon"] == pv["weapon"], "the scored weapon is the one the game picked")
        r = send(run, {"cmd": "attack", "unit": attacker["id"], "target": grunt["id"]})
        check(r and r.get("ok") is False and len([t for t in run.trace if t["type"] == "attack_eval"]) == n0 + 1,
              "a refused attack is not scored")

        # Now the enemy leader: a killing blow that ends the scenario must still be scored.
        st = run.msg.state
        boss = next(e for e in st["enemies"] if e["leader"])
        truth = env.send({"cmd": "__debug_all_units"}).last_result
        run.msg = env.send({"cmd": "reach", "unit": me})
        boss_id = next(u["id"] for u in truth["units"] if u.get("alias") == boss["id"] or u["id"] == boss["id"])
        hitter = next(u for u in run.msg.state["units"] if not u["leader"] and u["attacks_left"] > 0)
        for hx, hy in hex_neighbors(boss["x"], boss["y"]):
            if send(run, {"cmd": "__debug_place", "id": hitter["id"], "x": hx, "y": hy})["ok"]:
                break
        send(run, {"cmd": "__debug_set_hp", "id": boss_id, "hp": 1})
        n1 = len([t for t in run.trace if t["type"] == "attack_eval"])
        sc_before = run.msg.state["scenario"]
        r = send(run, {"cmd": "attack", "unit": hitter["id"], "target": boss["id"]})
        moved_on = run.msg.kind == "exit" or run.msg.state["scenario"] != sc_before
        check(moved_on and r is None, "killing the enemy leader ends the scenario")
        check(len([t for t in run.trace if t["type"] == "attack_eval"]) == n1 + 1, "the attack that ends a scenario is scored")
        check(run.ended and run.ended[-1]["result"] == "victory" and run.ended[-1]["story"],
              "the end of the scenario and its text are kept for the debrief")
finally:
    env.close()

# 5b. A move past the unit's reach is described as such, not as an enemy sighting.
env = WesnothEnv(campaign="Two_Brothers", difficulty=1, seed=3)
try:
    st = first_decision(env).state
    far = next(u for u in st["units"] if u["moves"] > 0 and not u["leader"])
    r = env.send({"cmd": "move", "unit": far["id"], "x": 2, "y": 2}).last_result
    check(r and r.get("ok") and "beyond this turn's movement" in r.get("note", ""),
          f"a move past the unit's reach says so, not that an enemy appeared ({r and r.get('note')})")
finally:
    env.close()

# 6. Level-up choices belong to the agent (the engine picks at random for AI sides).
env = WesnothEnv(campaign="Two_Brothers", difficulty=1, seed=3, debug=True)
try:
    st = first_decision(env).state
    sp = next(u for u in st["units"] if u["type"] == "Spearman")
    m = env.send({"cmd": "__debug_advance", "unit": sp["id"]})
    check(m.kind == "choice" and len(m.raw.get("options", [])) == 3 and m.raw["options"][1].startswith("Pikeman"),
          "a level-up with several options is forwarded to the agent as a choice")
    m = pump(env, env.send({"choice": 2}))
    now = next(u for u in m.state["units"] if u["id"] == sp["id"])
    check(now["type"] == "Pikeman", f"the agent's level-up pick takes effect ({now['type']})")
    check(now.get("advances_to") == ["Halberdier"],
          "the restriction does not stick to the new unit type")
    check("advanced into Pikeman" in (m.state.get("story") or ""), "the level-up is recorded under WHAT HAPPENED")
finally:
    env.close()

# 7. The agent's side counts as the player in the engine's victory check.
def kill_all_leaders(campaign, scenario):
    env = WesnothEnv(campaign=campaign, difficulty=1, scenario=scenario, seed=1, debug=True)
    result = None
    try:
        m = env.start()
        def drain(m):
            nonlocal result
            while m.kind not in ("decision", "exit"):
                if m.kind == "scenario_end" and result is None:
                    result = m.raw["result"]
                m = env.send({"choice": 1}) if m.kind == "choice" else env.ack()
            return m
        m = drain(m)
        m = drain(env.send({"cmd": "__debug_victory"}))
        if result is None and m.kind == "decision" and m.state["scenario"] == scenario:
            m = drain(env.send({"cmd": "end_turn"}))
        return result, m
    finally:
        env.close()
r, _ = kill_all_leaders("Dead_Water", "12_Revenge")
check(r == "victory", f"killing every enemy leader under the default rule is a victory (got {r})")
r, m = kill_all_leaders("The_South_Guard", "01_Born_to_the_Banner")
check(r is None and m.kind == "decision", "with victory_when_enemies_defeated=no the scenario goes on, as it does for a human")

# 8. Held-out campaigns, if fetched: each one reaches the agent's first decision.
heldout = Path(__file__).resolve().parent.parent / "heldout" / "campaigns"
if heldout.exists():
    for cid in ("Afatsumun_Yolu", "Where_the_Waters_Fell", "Not_Born_to_Die", "Blossom_Autumn_Moon", "The_Forgotten_Frontier"):
        env = WesnothEnv(campaign=cid, difficulty=1, seed=1, addons_dir=heldout)
        try:
            m = first_decision(env)
            ok = m.kind == "decision" and bool(m.state["units"]) and bool(strip(m.state.get("objectives")))
            check(ok, f"held-out {cid}: reaches the first decision with units and objectives")
        finally:
            env.close()
else:
    print("   (held-out campaigns not fetched; run heldout/fetch.py)")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
