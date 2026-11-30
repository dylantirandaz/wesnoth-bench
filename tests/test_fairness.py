"""Adversarial checks on what the agent can learn and do. Uses debug-only ground-truth commands
(WESNOTH_BENCH_DEBUG) that scored runs never enable."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["WESNOTH_BENCH_DEBUG"] = "1"
from wesnoth_bench.env import WesnothEnv
from wesnoth_bench.agent import build_command, _strip_hidden
from wesnoth_bench.render import render_observation

failures = []
def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    if not cond:
        failures.append(label)

# 1. Tool input cannot select another engine command.
c = build_command("move", {"unit": "a", "x": 1, "y": 2, "cmd": "__debug_victory", "full_state": True})
check(c == {"unit": "a", "x": 1, "y": 2, "cmd": "move"}, "injected 'cmd' and unknown fields are dropped")
c = build_command("attack", {"unit": {"nested": 1}, "target": "x"})
check("unit" not in c, "non-scalar field values are dropped")

# 2. Hidden information: find a scenario state with fog and hidden enemies.
def first_decision(env):
    m = env.start()
    while m.kind not in ("decision", "exit"):
        m = env.send({"choice": 1}) if m.kind == "choice" else env.ack()
    return m

tested_hidden = False
for campaign, scenario in [("Heir_To_The_Throne", "04_The_Bay_of_Pearls"), ("Heir_To_The_Throne", "01_The_Elves_Besieged"),
                           ("The_South_Guard", "05_Choice_in_the_Fog"), ("Eastern_Invasion", "01_Eastern_Invasion")]:
    env = WesnothEnv(campaign=campaign, difficulty=1, scenario=scenario)
    try:
        m = first_decision(env)
        if m.kind != "decision":
            continue
        for _ in range(6):                       # let a few turns pass so enemies spread into fog
            truth = env.send({"cmd": "__debug_all_units"}).last_result
            hidden = [u for u in truth["units"] if not u["visible"] and u["side"] != m.state["side"]]
            if hidden:
                break
            m = env.send({"cmd": "end_turn"})
            while m.kind not in ("decision", "exit"):
                m = env.send({"choice": 1}) if m.kind == "choice" else env.ack()
            if m.kind != "decision":
                break
        if m.kind != "decision" or not hidden:
            continue
        tested_hidden = True
        st = m.state
        visible_ids = {u["id"] for u in st["enemies"] + st["allies"]}
        check(not any(h["id"] in visible_ids for h in hidden), f"{scenario}: {len(hidden)} hidden units absent from the state")
        own = st["units"][0]["id"]
        ghost = "No_Such_Unit_123"
        for probe in ("preview_attack", "unit_info", "enemy_reach", "attack"):
            key = "unit" if probe == "unit_info" else "target"
            base = {"cmd": probe, "unit": own} if probe in ("preview_attack", "attack") else {"cmd": probe}
            r_hidden = _strip_hidden(env.send({**base, key: hidden[0]["id"]}).last_result)
            r_ghost = _strip_hidden(env.send({**base, key: ghost}).last_result)
            check(r_hidden == r_ghost, f"{scenario}: {probe} on a hidden unit answers exactly like a nonexistent id")
        obs = render_observation(st, st.get("map"))
        check(hidden[0]["id"] not in obs, f"{scenario}: hidden unit id not in the rendered observation")
        # villages under fog owned by enemies must not show their owner
        fogged_enemy = [v for v in truth["villages"] if v["fogged"] and v["owner"] not in (0, st["side"])]
        state_v = {(v["x"], v["y"]): v["owner"] for v in st["villages"]}
        leaks = [v for v in fogged_enemy if state_v.get((v["x"], v["y"])) not in (-1, None)]
        check(not leaks, f"{scenario}: {len(fogged_enemy)} fogged enemy villages, none show their owner")
        break
    finally:
        env.close()
check(tested_hidden, "found a state with hidden enemy units to test against")

# 3. Dialogue reaches the agent, and choices are the agent's.
env = WesnothEnv(campaign="Two_Brothers", difficulty=1)
try:
    m = first_decision(env)
    check(bool(m.state.get("story")), "scenario story/dialogue text is passed to the agent")
    print("   sample:", (m.state.get("story") or "")[:160].replace("\n", " | "))
    for want, label in ((2, "south"), (3, "stay")):
        msg = env.send({"cmd": "__debug_choice"})
        check(msg.kind == "choice" and msg.raw.get("options") == ["North road", "South road", "Stay"],
              "a [message] with options is forwarded to the harness as a choice")
        res = env.send({"choice": want})
        check(res.kind == "decision" and res.last_result.get("picked") == label, f"picking option {want} takes effect ({label})")
finally:
    env.close()

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
