"""Plays a Wesnoth campaign with a policy and writes a JSONL trace.

Policies
  * ClaudePolicy        Claude on the Messages API with tool use and agent-managed notes
  * OpenAICompatPolicy  the same game loop on any OpenAI-compatible endpoint (Prime Inference by default)
  * EndTurnPolicy  does nothing (harness self-test)
Baselines (the game's own AI) run through run_baseline().

Scoring is computed from engine messages only:
  * campaign progress: scenarios won, furthest scenario, turns used vs allowed
  * army stewardship: own units lost, veterans (level 2+) carried into each scenario, gold carried
  * attack quality: for each attack that went ahead, its value against the best attack the same unit had
    from the same hex (engine combat simulation, sent by the engine just before the attack; the agent
    never sees this)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .env import Message, WesnothEnv
from .render import render_observation, strip_markup

# ---------------------------------------------------------------- tools

def _tool(name, description, props=None, required=None):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props or {}, "required": required or [],
                             "additionalProperties": False}}

UNIT = {"unit": {"type": "string", "description": "unit id, as listed under YOUR UNITS"}}
XY = {"x": {"type": "integer"}, "y": {"type": "integer"}}

GAME_TOOLS = [
    _tool("move", "Move one of your units toward a hex. It stops early if it runs into a hidden enemy. A move that "
          "stops short still returns ok: true; now_at says where the unit ended up and note says why.",
          {**UNIT, **XY}, ["unit", "x", "y"]),
    _tool("attack", "Attack an adjacent enemy with one of your units. weapon is the attack number (1 = first listed); "
          "omit it to let the game pick the best weapon.",
          {**UNIT, "target": {"type": "string", "description": "enemy unit id"}, "weapon": {"type": "integer"}},
          ["unit", "target"]),
    _tool("recruit", "Recruit a unit onto an empty castle hex connected to the keep your leader stands on.",
          {"type": {"type": "string"}, **XY}, ["type", "x", "y"]),
    _tool("recall", "Recall a unit from your recall list onto an empty castle hex connected to your leader's keep.",
          {**UNIT, **XY}, ["unit", "x", "y"]),
    _tool("use_menu_item", "Use one of the scenario's own menu items (listed under MENU ITEMS) on a hex, as a "
          "human would by right-clicking that hex.",
          {"id": {"type": "string", "description": "menu item id"}, **XY}, ["id", "x", "y"]),
    _tool("end_turn", "End your turn."),
]
QUERY_TOOLS = [
    _tool("reach", "List the hexes one of your units can reach this turn (x, y, moves left, its defense % there).",
          UNIT, ["unit"]),
    _tool("enemy_reach", "Hexes a visible enemy unit could move to (what a human sees when hovering it).",
          {"target": {"type": "string", "description": "enemy unit id"}}, ["target"]),
    _tool("unit_info", "Full details of a visible unit, a unit on your recall list, or a unit type you can recruit: "
          "abilities and weapon specials with descriptions, resistances, and defense and movement cost on each "
          "terrain on this map. Give unit (an id) or type.",
          {"unit": {"type": "string"}, "type": {"type": "string"}}, []),
    _tool("preview_attack", "The game's attack prediction (what a human player sees before attacking): expected HP "
          "after the fight and chance each side dies. Optionally from another hex the unit could move to.",
          {**UNIT, "target": {"type": "string"}, "weapon": {"type": "integer"},
           "from_x": {"type": "integer"}, "from_y": {"type": "integer"}}, ["unit", "target"]),
]
META_TOOLS = [
    _tool("update_notes", "Replace your saved notes. They are the only thing that survives a memory reset.",
          {"notes": {"type": "string"}}, ["notes"]),
]
TOOLS = GAME_TOOLS + QUERY_TOOLS + META_TOOLS
# The only fields each tool may pass to the engine. Anything else the model sends is dropped,
# so tool input can never select a different engine command.
ALLOWED_FIELDS = {t["name"]: set(t["input_schema"]["properties"]) for t in GAME_TOOLS + QUERY_TOOLS}
CHOICE_TOOL = _tool("choose_option", "Pick one of the options the game is offering.",
                    {"option": {"type": "integer", "description": "option number, starting at 1"}}, ["option"])


UNIT_FIELDS = {"unit", "target"}


def build_command(name: str, tool_input: dict) -> dict:
    allowed = ALLOWED_FIELDS[name]
    cmd = {k: v for k, v in (tool_input or {}).items() if k in allowed and isinstance(v, (str, int, float))}
    for k in UNIT_FIELDS & cmd.keys():
        if isinstance(cmd[k], str):
            # A model may copy a unit as shown with its name ('Dark Adept#4 "Aeraent"'); a human would just
            # click it. Keep the id part.
            cmd[k] = re.sub(r'\s*["(].*$', "", cmd[k]).strip()
    cmd["cmd"] = name
    return cmd
GAME_TOOL_NAMES = {t["name"] for t in GAME_TOOLS}
QUERY_TOOL_NAMES = {t["name"] for t in QUERY_TOOLS}

SYSTEM_PROMPT = """You are playing a campaign of The Battle for Wesnoth, a turn-based fantasy strategy game, as the player's side.

HOW TO PLAY
Each turn you receive the visible state: your units, enemies in sight, gold, villages, objectives and the map. Act with tools; you may call several in one reply and they run in order, stopping at the first one that fails. Call end_turn when you are done with the turn.
Read the OBJECTIVES: they say how to win and lose each scenario, and scenarios differ. A scenario with no turn limit is stopped by the benchmark after turn 100, which ends the run.
Coordinates are hex columns x and rows y. Hexes in even-numbered columns sit half a hex lower than odd ones, so the six neighbours of (x, y) are (x, y-1), (x, y+1), and, for odd x: (x-1, y-1), (x-1, y), (x+1, y-1), (x+1, y); for even x: (x-1, y), (x-1, y+1), (x+1, y), (x+1, y+1).
To attack, first move next to the enemy, then attack. Use reach to see where a unit can go, enemy_reach to see where an enemy could go, preview_attack for the game's own attack prediction, and unit_info for full unit details (abilities, resistances, terrain defense).
Story text and dialogue the game shows appear under WHAT HAPPENED, including lines marked [enemy turn] that summarize the attacks made on other sides' turns. When the game offers a choice, you will be asked to pick an option.
Map labels, items drawn on the map, and the scenario's own right-click menu items (use them with use_menu_item) are listed when the scenario has them. SIDES is the game's status table.
Units in a campaign carry over: surviving units, their experience and part of your gold go into the next scenario, and units that gain enough experience level up. Losing veterans now makes later scenarios harder.

YOUR MEMORY
Your conversation is cleared every {segment} decisions and at the start of each new scenario. {decision_rule}After a reset you see only the notes you saved with update_notes and the current state. Keep your notes current.
"""

PRICES = {
    "claude-opus-5-5": {"in": 4.0, "out": 20.0, "cache_read": 0.20},
    "claude-sonnet-5-5": {"in": 2.0, "out": 10.0, "cache_read": 0.10},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01},
    "claude-fable-5-2": {"in": 8.0, "out": 40.0, "cache_read": 0.20},
}

# ---------------------------------------------------------------- run

STORY_CAP = 20000
MAX_QUERIES_PER_REPLY = 25

@dataclass
class RunConfig:
    campaign: str
    difficulty: int = 1
    scenario: str | None = None
    seed: int | None = None
    max_decisions: int = 3000
    segment: int = 40
    max_actions_per_reply: int = 15
    max_replies_per_turn: int = 40      # after this many replies in one turn the harness ends the turn
    max_cost_usd: float = 50.0
    trace_path: Path | None = None
    addons_dir: str | None = None       # folder of add-on campaigns (the held-out set)
    debug: bool = False                 # enables engine debug commands; never for scored runs
    spectate_path: Path | None = None   # write the viewer's full-state stream here (read by people, never by a model)
    data_dir: str | None = None         # alternative game data folder (development)
    resume_rows: list | None = None     # resuming: the recorded run, written back to the trace file first
    max_wall_seconds: float | None = None   # stop cleanly after this long (stop_reason time_limit, resumable)
    dice: str = "stream"                 # "keyed" for new benchmark runs (scripts/run.py); replays use the run's own
    max_scenarios: int | None = None    # stop once this many scenarios have ended (stop_reason scenario_limit)
    vision: str = "off"                 # "add": a picture of the view with each text map; "swap": the picture instead of it
    actions: str = "tools"              # "tools": one tool call per command; "code": Python against the game (code_mode.py)


@dataclass
class Run:
    cfg: RunConfig
    env: WesnothEnv
    decision: int = 0
    msg: Message | None = None
    map_info: dict | None = None
    scenario: str | None = None
    trace: list[dict] = field(default_factory=list)
    scenarios: list[dict] = field(default_factory=list)
    turn_key: tuple | None = None
    replies_this_turn: int = 0
    policy: object = None
    pending_eval: list | None = None     # attack scoring data, held until the attack's outcome is known
    story_buf: list[str] = field(default_factory=list)   # text shown since the agent last looked
    ended: list[dict] = field(default_factory=list)      # scenarios that ended and have not been debriefed
    forced_end_turn: bool = False        # the harness ended the agent's last turn for it
    capped: bool = False                 # a scenario without a turn limit passed the benchmark's turn cap
    spectate_file: object = None         # full-state stream for the viewer, never shown to a model
    replaying: bool = False              # resuming: the recorded part is replayed and already in the trace file
    harness: int | None = None           # the harness version this run started on (None: the current one)
    side_story: dict | None = None       # head to head: each side's own text, by side (else story_buf)
    choosers: dict | None = None         # head to head: side -> (policy, that side's view) for in-game choices
    aliases: str | None = None           # how the engine says it names units ("shared", "per_side"; None: too old to say)

    def spectate(self, record: dict):
        if self.spectate_file is not None:
            self.spectate_file.write(json.dumps(record) + "\n")

    def take_story(self) -> str:
        text = "\n".join(self.story_buf).strip()
        self.story_buf.clear()
        if len(text) > STORY_CAP:
            text = "(earlier text cut)\n" + text[-STORY_CAP:]
        return text

    def log(self, **record):
        record.setdefault("decision", self.decision)
        self.trace.append(record)
        if self.cfg.trace_path and not self.replaying:
            with open(self.cfg.trace_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def current(self) -> dict | None:
        return self.scenarios[-1] if self.scenarios else None


def _log_end_turn(run: Run):
    """For degradation curves: how many of the model's units it left completely unused this turn."""
    own = run.msg.state["units"]
    idle = sum(1 for u in own if u["moves"] == u["max_moves"] and u.get("attacks_left", 0) > 0)
    run.log(type="end_turn", turn=run.msg.state["turn"], idle=idle, units=len(own))


def _strip_hidden(result: dict | None) -> dict | None:
    if not result:
        return result
    return {k: v for k, v in result.items() if not k.startswith("_")}


def _handle_event(run: Run, m: Message):
    """Bookkeeping for non-decision engine messages. Returns nothing; caller acks."""
    r = m.raw
    if m.kind == "scenario_start":
        army = r["armies"][0] if r.get("armies") else {"gold": None, "units": []}
        rec = {"scenario": r["scenario"], "max_turns": r.get("max_turns"), "start_gold": army["gold"],
               "army_size": len(army["units"]), "veterans": sum(1 for u in army["units"] if u["level"] >= 2),
               "army_levels": sum(u["level"] for u in army["units"]),
               "army_xp": sum(u.get("xp") or 0 for u in army["units"]),
               "own_deaths": 0, "kills": 0, "result": None, "end_turn": None, "report": None}
        run.scenarios.append(rec)
        run.aliases = r.get("alias")
        run.map_info = None
        run.log(type="scenario_start", **rec)
    elif m.kind == "unit_died":
        cur = run.current()
        if cur:
            cur["own_deaths" if r.get("own") else "kills"] += 1
        run.log(type="unit_died", **{k: r.get(k) for k in ("unit", "unit_type", "level", "own", "turn", "cost", "xp",
                                                           "loyal", "named", "leader", "unit_side", "killer_side")})
    elif m.kind == "scenario_end":
        cur = run.current()
        if cur and cur["result"] is None:
            cur["result"], cur["end_turn"] = r["result"], r["turn"]
            cur["report"] = r.get("report")
        run.ended.append({"scenario": r["scenario"], "result": r["result"], "turn": r["turn"],
                          "story": r.get("story") or ""})
        run.log(type="scenario_end", scenario=r["scenario"], result=r["result"], turn=r["turn"], report=r.get("report"),
                **({"standing": r["standing"]} if r.get("standing") else {}))
    elif m.kind == "attack_eval":
        run.pending_eval = r.get("options") or []
    elif m.kind == "spectate":
        run.spectate({k: v for k, v in r.items() if k != "type"})
    elif m.kind == "turn_cap":
        cur = run.current()
        if cur and cur["result"] is None:
            cur["result"], cur["end_turn"] = "turn_cap", r["turn"]
            cur["report"] = r.get("report")
        run.capped = True
        run.log(type="turn_cap", scenario=r["scenario"], turn=r["turn"], cap=r.get("cap"), report=r.get("report"))


def advance_events(run: Run):
    """Ack engine messages (answering any in-game choice) until the next decision or exit."""
    while run.msg.kind not in ("decision", "exit"):
        if run.msg.kind == "choice":
            r = run.msg.raw
            pick, pol, who = 1, run.policy, run
            if run.choosers and r.get("side") in run.choosers:     # head to head: the unit's owner chooses
                pol, who = run.choosers[r["side"]]
            if pol is not None and hasattr(pol, "choose"):
                pick = pol.choose(who, r)
            who.log(type="choice", speaker=r.get("speaker"), message=r.get("message"), options=r.get("options"),
                    picked=pick)
            run.msg = run.env.send({"choice": pick})
            continue
        _handle_event(run, run.msg)
        if run.capped:          # the run stops here; the engine is closed by the caller
            run.msg = Message("exit", {"reason": "turn_cap"})
            break
        run.msg = run.env.ack()
    if run.msg.kind == "decision":
        st = run.msg.state
        if st.get("story"):
            # The engine queues each side's text separately; head to head, it goes to that side's buffer.
            buf = run.side_story.setdefault(st.get("side"), []) if run.side_story is not None else run.story_buf
            buf.append(st["story"])
            if sum(len(t) for t in buf) > 4 * STORY_CAP:     # policies that never read it
                text = "\n".join(buf).strip()
                buf[:] = ["(earlier text cut)\n" + text[-STORY_CAP:]]
        if st.get("map"):
            run.map_info = st["map"]
            run.map_info["legend"] = st.get("terrain_legend", {})
            st["fogged_set"] = st.get("fogged", [])
            run._fogged = st["fogged_set"]
        else:
            st["fogged_set"] = getattr(run, "_fogged", [])


def send(run: Run, cmd: dict) -> dict | None:
    """Send one command, ack any events it caused, and return its result (None if the scenario ended or the
    game exited before the engine could report one)."""
    run.pending_eval = None
    scenario_before = run.msg.state["scenario"] if run.msg is not None and run.msg.kind == "decision" else None
    run.msg = run.env.send(cmd)
    advance_events(run)
    same = run.msg.kind == "decision" and run.msg.state["scenario"] == scenario_before
    result = run.msg.last_result if same else None
    if cmd.get("cmd") == "attack" and run.pending_eval is not None:
        # The engine sends scoring data just before it attacks. Score the attack if it went ahead: the result
        # says ok, or there is no result because the attack ended the scenario or the game.
        went_ahead = result is None or result.get("ok") is not False
        opts = run.pending_eval
        chosen = [o for o in opts if o.get("chosen")]
        best = max((o["value"] for o in opts), default=None)
        if went_ahead and chosen and best is not None:
            run.log(type="attack_eval", chosen=chosen[0], best_value=best,
                    regret=best - chosen[0]["value"], options=len(opts))
        run.pending_eval = None
    return result


def collect_open_report(run: Run):
    """A run that stops mid-scenario (decision or cost cap) still gets that scenario's metrics."""
    cur = run.current()
    if cur and cur["result"] is None and run.msg is not None and run.msg.kind == "decision":
        try:
            res = run.env.send({"cmd": "__bench_report"})
            if res.kind == "decision" and res.last_result:
                cur["report"] = res.last_result.get("report")
                cur["end_turn"] = res.state["turn"]
            run.msg = res
        except Exception as e:      # metrics must never break a run's summary
            run.log(type="error", error=f"report query failed: {e}")


def player_metrics(run: Run) -> dict:
    """What Wesnoth players judge a run by, from engine events only."""
    sc, trace = run.scenarios, run.trace
    deaths = [t for t in trace if t["type"] == "unit_died"]
    own = [d for d in deaths if d.get("own")]
    theirs = [d for d in deaths if not d.get("own")]
    def gold(ds):
        return sum(d.get("cost") or 0 for d in ds)
    reports = [s.get("report") or {} for s in sc]
    stats = [r.get("stats") for r in reports if r.get("stats")]
    mets = [r.get("metrics") for r in reports if r.get("metrics")]
    def total(rows, key):
        return sum(r.get(key) or 0 for r in rows)
    def luck(actual, expected):
        return round(actual / expected - 1, 3) if expected else None
    attacks, attacked, vturns = total(mets, "agent_attacks"), total(mets, "attacked"), total(mets, "village_turns")
    last = sc[-1] if sc else None
    return {
        "campaign_completed": bool(last and last["result"] == "victory" and run.msg is not None
                                   and run.msg.kind == "exit" and run.env.exit_code == 0),
        "difficulty": run.cfg.difficulty,
        "furthest_scenario_index": len(sc),
        "units_lost": len(own),
        "levels_lost": sum(d.get("level") or 0 for d in own),
        "veterans_lost": sum(1 for d in own if (d.get("level") or 0) >= 2),
        "named_or_loyal_lost": sum(1 for d in own if d.get("named") or d.get("loyal")),
        "xp_lost": sum(d.get("xp") or 0 for d in own),
        "gold_value_lost": gold(own),
        "gold_value_killed": gold(theirs),
        "trade_ratio": round(gold(theirs) / gold(own), 2) if gold(own) else None,
        "turns_used": [s["end_turn"] for s in sc],
        "turn_limits": [s["max_turns"] for s in sc],
        "gold_carried": [s["start_gold"] for s in sc],
        "army_levels_carried": [s.get("army_levels") for s in sc],
        "army_xp_carried": [s.get("army_xp") for s in sc],
        "luck_damage_dealt": luck(total(stats, "damage_inflicted"), total(stats, "expected_damage_inflicted")),
        "luck_damage_taken": luck(total(stats, "damage_taken"), total(stats, "expected_damage_taken")),
        "damage_dealt": total(stats, "damage_inflicted"),
        "damage_taken": total(stats, "damage_taken"),
        "recruits": total(stats, "recruits"),
        "recalls": total(stats, "recalls"),
        "level_ups": total(stats, "advances"),
        "gold_spent_recruiting": total(stats, "recruit_cost") + total(stats, "recall_cost"),
        "attack_tod_bonus_mean": round(total(mets, "attack_tod_sum") / attacks, 1) if attacks else None,
        "attacks_at_bad_tod_share": round(total(mets, "attacks_bad_tod") / attacks, 3) if attacks else None,
        "defense_when_attacking_mean": round(total(mets, "attack_defense_sum") / attacks, 1) if attacks else None,
        "defense_when_attacked_mean": round(total(mets, "defend_defense_sum") / attacked, 1) if attacked else None,
        "village_share_mean": round(total(mets, "village_share_sum") / vturns, 3) if vturns else None,
    }


def summarize(run: Run, policy, stop: str, t0: float) -> dict:
    sc = run.scenarios
    won = [s for s in sc if s["result"] == "victory"]
    evals = [t for t in run.trace if t["type"] == "attack_eval"]
    return {
        "type": "summary", "campaign": run.cfg.campaign, "difficulty": run.cfg.difficulty,
        "policy": policy.describe(), "stop_reason": stop,
        "scenarios_won": len(won), "scenarios_played": len(sc),
        "furthest_scenario": sc[-1]["scenario"] if sc else None,
        "own_deaths": sum(s["own_deaths"] for s in sc), "kills": sum(s["kills"] for s in sc),
        "veterans_by_scenario": [s["veterans"] for s in sc],
        "gold_by_scenario": [s["start_gold"] for s in sc],
        "turn_use": [(s["end_turn"], s["max_turns"]) for s in sc],
        "attacks": len(evals),
        "mean_attack_regret": (sum(e["regret"] for e in evals) / len(evals)) if evals else None,
        "decisions": run.decision, "cost_usd": round(policy.cost_usd(), 3),
        "choices": sum(1 for t in run.trace if t["type"] == "choice"),
        "replies_by_other_model": getattr(policy, "other_model_replies", 0),
        "forced_end_turns": sum(1 for t in run.trace if t["type"] == "forced_end_turn"),
        "metrics": player_metrics(run),
        "debug_commands_enabled": run.env.debug,
        "usage": dict(getattr(policy, "usage", {}) or {}),
        "seed": run.cfg.seed,
        "wall_seconds": round(time.time() - t0, 1),
    }


def run_campaign(policy, cfg: RunConfig) -> dict:
    if cfg.trace_path:
        Path(cfg.trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.trace_path).write_text("".join(json.dumps(r) + "\n" for r in (cfg.resume_rows or [])
                                                if r.get("type") != "summary"))
    env = WesnothEnv(campaign=cfg.campaign, difficulty=cfg.difficulty, scenario=cfg.scenario, seed=cfg.seed,
                     addons_dir=cfg.addons_dir, debug=cfg.debug, spectate=cfg.spectate_path is not None,
                     data_dir=cfg.data_dir, dice=cfg.dice)
    run = Run(cfg, env)
    run.policy = policy
    run.replaying = bool(cfg.resume_rows)
    if cfg.resume_rows:                  # a run keeps the rules it started with, across resumes
        run.harness = next((r.get("harness") or 1 for r in cfg.resume_rows if r.get("type") == "start"), None)
    if cfg.spectate_path:
        Path(cfg.spectate_path).parent.mkdir(parents=True, exist_ok=True)
        run.spectate_file = open(cfg.spectate_path, "w", buffering=1)    # line-buffered: a publisher reads it while we play
    t0 = time.time()
    stop = "exit"
    try:
        if hasattr(policy, "prepare"):
            policy.prepare(run)     # a choice can come before the first decision
        run.msg = env.start()
        advance_events(run)
        run.log(type="start", campaign=cfg.campaign, difficulty=cfg.difficulty, seed=cfg.seed, addons_dir=cfg.addons_dir,
                policy=policy.describe(), dice=cfg.dice, max_scenarios=cfg.max_scenarios, vision=cfg.vision,
                start_scenario=cfg.scenario, actions=cfg.actions, harness=HARNESS_VERSION)
        if run.msg.kind != "decision":
            stop = "exit_before_first_decision"
        else:
            policy.begin(run)
        while run.msg.kind == "decision":
            if run.decision >= cfg.max_decisions:
                stop = "max_decisions"
                break
            if policy.cost_usd() > cfg.max_cost_usd:
                stop = "cost_cap"
                break
            if cfg.max_wall_seconds and time.time() - t0 > cfg.max_wall_seconds:
                stop = "time_limit"
                break
            key = (run.msg.state["scenario"], run.msg.state["turn"])
            if key != run.turn_key:
                run.turn_key, run.replies_this_turn = key, 0
            if run.replies_this_turn >= cfg.max_replies_per_turn:
                run.log(type="forced_end_turn", scenario=key[0], turn=key[1])
                run.forced_end_turn = True
                send(run, {"cmd": "end_turn"})
                continue
            run.replies_this_turn += 1
            try:
                status = policy.step(run)
            except Exception as e:      # an API or harness failure: stop with a summary, so the run can be resumed
                import traceback
                run.log(type="error", error=f"{type(e).__name__}: {e}"[:500],
                        where=traceback.format_exc(limit=4)[-1500:])
                stop = "crashed"
                break
            run.decision += 1
            if status in ("refusal", "stalled"):
                stop = status
                break
            if cfg.max_scenarios and sum(1 for s in run.scenarios if s["result"]) >= cfg.max_scenarios:
                stop = "scenario_limit"
                run.scenarios = [s for s in run.scenarios if s["result"]]     # the next one only began
                break
        collect_open_report(run)
    finally:
        env.close()
        if hasattr(policy, "close"):
            policy.close()              # e.g. the code-mode worker process
        if run.spectate_file is not None:
            run.spectate_file.close()
    if run.capped:
        stop = "turn_cap"
    s = summarize(run, policy, stop, t0)
    run.log(**s)
    return s


def run_baseline(cfg: RunConfig, ai_config: str = "ai/ais/ai_default_rca.cfg") -> dict:
    """The game's own AI plays the campaign. No model, no cost."""
    if cfg.trace_path:
        Path(cfg.trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.trace_path).write_text("")
    env = WesnothEnv(campaign=cfg.campaign, difficulty=cfg.difficulty, scenario=cfg.scenario, seed=cfg.seed,
                     baseline_ai=ai_config, addons_dir=cfg.addons_dir, debug=cfg.debug)
    run = Run(cfg, env)
    t0 = time.time()

    class _B:
        def describe(self): return {"name": "builtin_ai", "config": ai_config}
        def cost_usd(self): return 0.0
    try:
        run.msg = env.start()
        while run.msg.kind != "exit":
            if run.msg.kind == "decision":      # should not happen in baseline mode
                run.msg = env.send({"cmd": "end_turn"})
                continue
            _handle_event(run, run.msg)
            if run.capped:
                break
            run.msg = env.ack()
    finally:
        env.close()
    s = summarize(run, _B(), "turn_cap" if run.capped else "exit", t0)
    run.log(**s)
    return s


# ---------------------------------------------------------------- policies

class EndTurnPolicy:
    notes = ""
    def describe(self): return {"name": "end_turn"}
    def begin(self, run): pass
    def cost_usd(self): return 0.0
    def step(self, run):
        send(run, {"cmd": "end_turn"})
        return "ok"


def hex_neighbors(x: int, y: int) -> list[tuple[int, int]]:
    if x % 2 == 1:
        return [(x, y - 1), (x, y + 1), (x - 1, y - 1), (x - 1, y), (x + 1, y - 1), (x + 1, y)]
    return [(x, y - 1), (x, y + 1), (x - 1, y), (x - 1, y + 1), (x + 1, y), (x + 1, y + 1)]


class GreedyAttackPolicy:
    """Scripted floor: attacks any adjacent enemy, otherwise holds position. Never moves or recruits."""
    notes = ""
    def describe(self): return {"name": "greedy_attack"}
    def begin(self, run): pass
    def cost_usd(self): return 0.0
    def step(self, run):
        st = run.msg.state
        enemies = {(e["x"], e["y"]): e for e in st["enemies"]}
        for u in st["units"]:
            if u["attacks_left"] <= 0:
                continue
            for nx, ny in hex_neighbors(u["x"], u["y"]):
                if (nx, ny) in enemies:
                    send(run, {"cmd": "attack", "unit": u["id"], "target": enemies[(nx, ny)]["id"]})
                    return "ok"
        send(run, {"cmd": "end_turn"})
        return "ok"


VISION_NOTE = """

PICTURE OF THE MAP
Whenever you get the map as text you also get a picture of the same view: the game's own terrain, your units and the enemies you can see, each labelled with its id, with an HP bar on its left and a ring in its side's colour; village flags show owners and darker hexes are fogged. Column numbers run along the top and bottom and row numbers down both sides, matching the x,y the tools use. It shows nothing the text does not; use whichever helps."""
VISION_SWAP_NOTE = """ In this game the map comes only as the picture: the text lists units, villages and everything else, but not the terrain rows."""

# API errors worth waiting out: rate limits, server and gateway errors, timeouts, and the odd 404 a gateway
# returns for a model it served a minute earlier. Each is retried with growing waits, about six minutes in all.
API_RETRIES = 7


def transient(e) -> bool:
    status = getattr(e, "status_code", None)
    if status is not None:
        return status in (404, 408, 409, 425, 429) or status >= 500
    return type(e).__name__ in ("APIConnectionError", "APITimeoutError")


def wait_before_retry(attempt: int):
    time.sleep(min(90, 10 * (attempt + 1)))


@dataclass
class Call:
    id: str
    name: str
    input: dict
    error: str | None = None        # set when the provider returned arguments that are not valid JSON


# Harness version, written to every start row. 3 (2026-12-03): replies cut off by the output limit are reported to
# the model (CUTOFF_NOTE). 4 (2026-12-04): the prompt defines a decision as one reply, and every view counts down
# the replies left before the next memory reset (memory_line), so a model can plan around it; views list the side's
# own villages; the move tool says a short stop still returns ok; head-to-head fixes are listed in h2h.py. Version 4 changes
# what every model sees, so it is rated apart from 2 and 3 until shown to agree (scripts/ratings.py --harness).
# 5 (2026-12-05) changes head to head only (listed in h2h.py): each side names units in its own sequence, and each side
# has its own cost cap, a side that passes it or refuses losing the game. A campaign plays exactly as under version 4.
HARNESS_VERSION = 5
DECISION_RULE = ("A decision is one reply from you, however many tools it calls: several commands in one reply use one "
                 "decision. Every view of the game says how many replies you have left before the next clear. ")


def harness_of(run) -> int:
    return getattr(run, "harness", None) or HARNESS_VERSION


def memory_line(left: int) -> str | None:
    """The countdown shown with every view: replies the model still gets, this one included, before the clear."""
    if left < 1:
        return None
    line = f"MEMORY: {left} more {'reply' if left == 1 else 'replies'} before your conversation is cleared (your notes survive)."
    return line + " Save what you need with update_notes now." if left <= 5 else line


CUTOFF_NOTE = ("Your last reply hit the output limit ({limit} tokens, thinking included) before it called any tool, so "
               "nothing happened and that reasoning is gone. Think less this time: decide, and call the tools now.")


@dataclass
class Reply:
    text: str
    calls: list
    refused: bool
    served_by: str | None
    raw: object                     # the provider's own response, for building the assistant message
    usage: dict = field(default_factory=dict)   # this call's tokens (and the provider's own cost, if it reports one)
    reasoning: str = ""             # the provider's reasoning summary; logged for the viewer, never sent back
    truncated: bool = False         # stopped by the output limit (max_tokens), thinking included


class AnthropicBackend:
    """Claude on the Messages API."""
    kind = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000,
                 client=None, allow_fallback: bool = False):
        import anthropic
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        # Off for benchmark runs: a server-side fallback would let a different model play part of the game.
        self.allow_fallback = allow_fallback
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "requests": 0}

    def describe(self):
        return {"name": "claude", "model": self.model, "effort": self.effort}

    def cost_usd(self):
        p = PRICES.get(self.model, PRICES["claude-opus-5-5"])
        u = self.usage
        return (u["input_tokens"] * p["in"] + u["cache_creation_input_tokens"] * p["in"] * 1.25
                + u["cache_read_input_tokens"] * p["cache_read"] + u["output_tokens"] * p["out"]) / 1e6

    def call(self, system: str, messages: list, tools: list, max_tokens: int | None = None,
             retries: int = API_RETRIES) -> Reply | None:
        kwargs = dict(model=self.model, max_tokens=max_tokens or self.max_tokens,
                      system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                      tools=tools, messages=messages, output_config={"effort": self.effort},
                      cache_control={"type": "ephemeral"})
        resp = None
        for attempt in range(retries):
            try:
                if self.allow_fallback and self.model in ("claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"):
                    resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                            fallbacks="default", **kwargs)
                else:
                    resp = self.client.messages.create(**kwargs)
                break
            except self.anthropic.APIError as e:
                if not transient(e) or attempt == retries - 1:
                    raise
                wait_before_retry(attempt)
        if resp is None:
            return None
        u = resp.usage
        self.usage["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            self.usage[k] += getattr(u, k, 0) or 0
        calls = [Call(b.id, b.name, dict(b.input or {})) for b in resp.content if b.type == "tool_use"]
        text = " ".join(b.text for b in resp.content if b.type == "text").strip()
        usage = {k: getattr(u, k, 0) or 0 for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                   "cache_creation_input_tokens")}
        thinking = " ".join((getattr(b, "thinking", "") or "") for b in resp.content if b.type == "thinking").strip()
        return Reply(text, calls, resp.stop_reason == "refusal", getattr(resp, "model", self.model), resp, usage, thinking,
                     truncated=resp.stop_reason == "max_tokens")

    def assistant(self, reply: Reply) -> list:
        return [{"role": "assistant", "content": reply.raw.content}]

    @staticmethod
    def _image(jpeg: bytes) -> dict:
        import base64
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(jpeg).decode()}}

    def user(self, text: str, image: bytes | None = None) -> list:
        if image is None:
            return [{"role": "user", "content": text}]
        return [{"role": "user", "content": [self._image(image), {"type": "text", "text": text}]}]

    def tool_results(self, results: list, extra_text: str | None = None, image: bytes | None = None) -> list:
        content = [{"type": "tool_result", "tool_use_id": i, "content": out} for i, out in results]
        if image is not None:
            content.append(self._image(image))
        if extra_text:
            content.append({"type": "text", "text": extra_text})
        return [{"role": "user", "content": content}]


def openai_tools(tools: list) -> list:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


class OpenAIBackend:
    """Any OpenAI-compatible chat-completions endpoint with tool calling: Prime Inference
    (https://api.pinference.ai/api/v1, key from `prime login` or PRIME_API_KEY), OpenRouter, vLLM, ..."""
    kind = "openai"

    def __init__(self, model: str, base_url: str = "https://api.pinference.ai/api/v1", api_key: str | None = None,
                 max_tokens: int = 16000, reasoning_effort: str | None = None, price_in: float | None = None,
                 price_out: float | None = None, price_cached: float | None = None, headers: dict | None = None,
                 client=None):
        import openai
        self.openai = openai
        self.model, self.max_tokens, self.reasoning_effort = model, max_tokens, reasoning_effort
        self.base_url = base_url
        self.prices = (price_in, price_out, price_cached if price_cached is not None else price_in)
        self.client = client or openai.OpenAI(base_url=base_url, api_key=api_key or "EMPTY",
                                              default_headers=headers or None)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "requests": 0,
                      "reported_cost_usd": 0.0, "requests_with_cost": 0}

    def describe(self):
        return {"name": "openai_compatible", "model": self.model, "base_url": self.base_url,
                "reasoning_effort": self.reasoning_effort}

    def cost_usd(self):
        u = self.usage
        if u["requests"] and u["requests_with_cost"] == u["requests"]:
            # The provider's own charge (Prime Inference reports usage.cost): exact, cache discounts included.
            return u["reported_cost_usd"]
        p_in, p_out, p_cached = self.prices
        if p_in is None or p_out is None:
            return 0.0      # unknown prices: the run is capped by decisions only (recorded in the summary)
        u = self.usage
        fresh = u["input_tokens"] - u["cache_read_input_tokens"]
        return (fresh * p_in + u["cache_read_input_tokens"] * p_cached + u["output_tokens"] * p_out) / 1e6

    def call(self, system: str, messages: list, tools: list, max_tokens: int | None = None,
             retries: int = API_RETRIES) -> Reply | None:
        kwargs = dict(model=self.model, max_tokens=max_tokens or self.max_tokens,
                      messages=[{"role": "system", "content": system}] + messages, tools=openai_tools(tools))
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        resp = None
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                if resp is not None and resp.choices:
                    break
                resp = None                 # an answer with no choices: as transient as a 5xx, so wait and retry
                if attempt < retries - 1:
                    wait_before_retry(attempt)
            except self.openai.APIError as e:
                if not transient(e) or attempt == retries - 1:
                    raise
                wait_before_retry(attempt)
        if resp is None or not resp.choices:
            return None
        u = resp.usage
        self.usage["requests"] += 1
        call_usage = {}
        if u is not None:
            details = getattr(u, "prompt_tokens_details", None)
            call_usage = {"input_tokens": u.prompt_tokens or 0, "output_tokens": u.completion_tokens or 0,
                          "cache_read_input_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0}
            for k, v in call_usage.items():
                self.usage[k] += v
            cost = (getattr(u, "model_extra", None) or {}).get("cost")
            if isinstance(cost, (int, float)):
                call_usage["cost_usd"] = float(cost)
                self.usage["reported_cost_usd"] += float(cost)
                self.usage["requests_with_cost"] += 1
        choice = resp.choices[0]
        msg = choice.message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                calls.append(Call(tc.id, tc.function.name, args if isinstance(args, dict) else {}))
            except json.JSONDecodeError:
                calls.append(Call(tc.id, tc.function.name, {}, error="the tool arguments were not valid JSON"))
        refused = choice.finish_reason == "content_filter" or bool(getattr(msg, "refusal", None))
        extra = getattr(msg, "model_extra", None) or {}
        reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
        return Reply((msg.content or "").strip(), calls, refused, getattr(resp, "model", self.model), resp,
                     call_usage, reasoning if isinstance(reasoning, str) else "", truncated=choice.finish_reason == "length")

    def assistant(self, reply: Reply) -> list:
        msg = reply.raw.choices[0].message
        out = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [{"id": tc.id, "type": "function",
                                  "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                                 for tc in msg.tool_calls]
        return [out]

    @staticmethod
    def _image(jpeg: bytes) -> dict:
        import base64
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}

    def user(self, text: str, image: bytes | None = None) -> list:
        if image is None:
            return [{"role": "user", "content": text}]
        return [{"role": "user", "content": [self._image(image), {"type": "text", "text": text}]}]

    def tool_results(self, results: list, extra_text: str | None = None, image: bytes | None = None) -> list:
        out = [{"role": "tool", "tool_call_id": i, "content": text} for i, text in results]
        if image is not None:      # tool messages carry text only, so the picture follows as a user message
            out.append({"role": "user", "content": [self._image(image)] + ([{"type": "text", "text": extra_text}] if extra_text else [])})
        elif extra_text:
            out.append({"role": "user", "content": extra_text})
        return out


class ModelPolicy:
    """The game loop for a model behind any backend. Every rule (memory resets, caps, debrief, choices)
    lives here, so models on different providers play under identical conditions."""

    def __init__(self, backend):
        self.backend = backend
        self.other_model_replies = 0
        self.messages: list[dict] = []
        self.notes = ""
        self.segment_start = 0
        self.segment_scenario = None
        self.seen = ""          # the latest observation handed to the model, for the spectator's "what it saw"
        self.unsent = []        # pictures in the conversation not yet sent to the model
        self.tools = TOOLS
        self.code = None        # code mode: the worker running the model's Python
        self.pending_results = None   # head-to-head: tool results held until this side's next turn

    @property
    def model(self):
        return self.backend.model

    @property
    def usage(self):
        return self.backend.usage

    def describe(self):
        return self.backend.describe()

    def cost_usd(self):
        return self.backend.cost_usd()

    def prepare(self, run: Run):
        self.system = SYSTEM_PROMPT.format(segment=run.cfg.segment,
                                           decision_rule=DECISION_RULE if harness_of(run) >= 4 else "")
        if run.cfg.vision in ("add", "swap"):
            self.system += VISION_NOTE + (VISION_SWAP_NOTE if run.cfg.vision == "swap" else "")
        if run.cfg.actions == "code":
            from .code_mode import CODE_NOTE, RUN_PYTHON_TOOL, CodeSession
            self.tools = [RUN_PYTHON_TOOL] + META_TOOLS
            self.system += CODE_NOTE
            self.code = CodeSession()

    def close(self):
        if self.code is not None:
            self.code.close()

    def begin(self, run: Run):
        if not hasattr(self, "system"):
            self.prepare(run)
        self._new_segment(run, first=True)

    def _call(self, run: Run, messages: list, tools: list, max_tokens: int | None = None) -> Reply | None:
        for pic in self.unsent:          # the trace records pictures the model was actually shown
            run.log(type="vision", **pic)
        self.unsent.clear()
        reply = self.backend.call(self.system, messages, tools, max_tokens=max_tokens)
        if reply is None:
            run.log(type="error", error="API unavailable after retries")
            return None
        if reply.served_by and not str(reply.served_by).startswith(self.model):
            self.other_model_replies += 1
        return reply

    def choose(self, run: Run, choice: dict) -> int:
        """An in-game choice. Asked in a short side conversation: the main one may be mid tool call."""
        opts = choice.get("options") or []
        text = ["The game is asking you to choose.", ""]
        if choice.get("recent"):
            text += ["WHAT HAPPENED", strip_markup(choice["recent"]), ""]
        text += [f"{choice.get('speaker') or 'Narrator'}: {strip_markup(choice.get('message') or '')}", ""]
        text += [f"{i}. {strip_markup(o)}" for i, o in enumerate(opts, start=1)]
        if run.msg is not None and run.msg.kind == "decision" and choice.get("side") in (None, run.msg.state.get("side")):
            # (head to head, a unit can level up defending on the other player's turn: that view is not its own)
            text += ["", "CURRENT STATE", self._obs(run, include_map=False, story=None)]
        text += ["", "YOUR NOTES", self.notes or "(none)", "",
                 "Call choose_option with the option number. You may also call update_notes."]
        messages = self.backend.user("\n".join(text))
        for _ in range(2):
            try:
                reply = self._call(run, messages, [CHOICE_TOOL] + META_TOOLS, max_tokens=4000)
            except Exception as e:      # an API failure must not stall the engine
                run.log(type="error", error=f"choice call failed: {e}")
                return 1
            if reply is None:
                return 1
            # The side conversation's replies are kept apart from the main one's "model" rows (which count decisions):
            # the trace then holds the reasoning, tokens and notes behind every pick, and a replay can reproduce it.
            run.log(type="choice_reply", text=reply.text, calls=[{"name": c.name, "input": c.input} for c in reply.calls],
                    served_by=reply.served_by, usage=reply.usage, reasoning=reply.reasoning[:6000])
            pick = None
            for c in reply.calls:
                if c.name == "update_notes" and not c.error:
                    self.notes = str(c.input.get("notes", ""))
                elif c.name == "choose_option" and pick is None:
                    try:
                        pick = int(c.input.get("option", 1))
                    except (TypeError, ValueError):
                        pick = 1
            if pick is not None:
                return pick if 1 <= pick <= len(opts) else 1
            messages = messages + self.backend.assistant(reply)
            if reply.calls:
                messages += self.backend.tool_results([(c.id, "notes saved") for c in reply.calls],
                                                      "Now call choose_option.")
            else:
                messages += self.backend.user("Call choose_option with the option number.")
        return 1

    def _obs(self, run: Run, include_map: bool, story: str | None = "take", upcoming: int | None = None) -> str:
        """The current observation. story="take" moves all text shown since the last look into it. upcoming: the
        decision number of the model's next reply, for the memory countdown (None shows no countdown)."""
        if story == "take":
            story = run.take_story()
        notes = []
        if run.forced_end_turn and story is not None:
            notes.append("NOTE: your previous turn was ended by the game because you used too many replies in it.")
            run.forced_end_turn = False
        if upcoming is not None and harness_of(run) >= 4:
            line = memory_line(self.segment_start + run.cfg.segment - upcoming)
            if line:
                notes.append(line)
        if run.cfg.vision == "swap":
            include_map = False             # the picture stands in for the map rows
        self.seen = render_observation(run.msg.state, run.map_info, story=story, include_map=include_map,
                                       notes=notes, own_villages=harness_of(run) >= 4)
        return self.seen

    def _run_code(self, run: Run, code: str, turn_before: int, scenario_before: str, side_before: int | None = None) -> str:
        """Code mode: run the model's Python; each game call it makes is checked, carried out and logged as an
        ordinary action, so replay and scoring see exactly what a tool call would have produced."""
        from .code_mode import MAX_ACTIONS, MAX_QUERIES, StopCode
        count = {"actions": 0, "queries": 0}

        def handle(name, args):
            if run.msg.kind != "decision":
                raise StopCode("the game has ended")
            if run.msg.state["scenario"] != scenario_before:
                raise StopCode("the scenario ended")
            if run.msg.state["turn"] != turn_before or run.msg.state.get("side") != side_before:
                raise StopCode("your turn ended")
            if name == "state":
                return {**{k: v for k, v in run.msg.state.items() if k not in ("story",)},
                        "map_rows": (run.map_info or {}).get("rows")}
            if name not in GAME_TOOL_NAMES and name not in QUERY_TOOL_NAMES:
                return {"ok": False, "error": f"unknown command {name}"}
            kind = "actions" if name in GAME_TOOL_NAMES else "queries"
            if count[kind] >= (MAX_ACTIONS if kind == "actions" else MAX_QUERIES):
                raise StopCode(f"too many {kind} in one run")
            count[kind] += 1
            if name == "end_turn":
                _log_end_turn(run)
            res = _strip_hidden(send(run, build_command(name, args)))
            result = res if res is not None else {"ok": True, "note": "the scenario or the game ended"}
            run.log(type="action", tool=name, input=args, result=json.dumps(result)[:500])
            return result

        stdout, error = self.code.run(code, handle)
        out = ("OUTPUT\n" + stdout.strip() if stdout.strip() else "(no output)") + (f"\n\nERROR\n{error}" if error else "")
        return out + f"\n\n({count['actions']} game commands, {count['queries']} queries)"

    def _picture(self, run: Run) -> bytes | None:
        """With vision on, a picture of the model's current view (sent whenever the text map is)."""
        if run.cfg.vision not in ("add", "swap") or not run.map_info:
            return None
        import hashlib
        from .vision import render_view
        jpeg = render_view(run.msg.state, run.map_info)
        self.unsent.append({"bytes": len(jpeg), "sha1": hashlib.sha1(jpeg).hexdigest()})   # logged once actually sent
        return jpeg

    def _new_segment(self, run: Run, first: bool = False):
        if self.code is not None:
            self.code.start()           # a memory reset clears what the model's code defined, too
        self.segment_start = run.decision
        self.segment_scenario = run.msg.state["scenario"]
        parts = []
        if not first:
            self.unsent.clear()          # the old conversation, and any picture in it, is dropped unseen
            parts.append("MEMORY RESET. Your earlier conversation is gone.")
            parts.append("YOUR NOTES\n" + (self.notes or "(you saved no notes)"))
            run.log(type="memory_reset", notes=self.notes)
        parts.append(self._obs(run, include_map=True, upcoming=run.decision))
        self.seen = "\n\n".join(parts)
        self.messages = self.backend.user(self.seen, image=self._picture(run))

    def _debrief(self, run: Run, results: list):
        """A scenario ended during this reply. Show how it ended and give one chance to save notes
        before the memory reset that comes with the next scenario."""
        lines = []
        for e in run.ended:
            lines += [f"SCENARIO OVER: {e['scenario']} ended in {e['result'].upper()} on turn {e['turn']}."]
        story = run.ended[-1].get("story") if run.ended else ""
        if story:
            lines += ["", "WHAT HAPPENED", strip_markup(story)]
        run.ended.clear()
        lines += ["", "YOUR NOTES", self.notes or "(none)", "",
                  "Your memory resets before the next scenario. Only update_notes works now; save anything "
                  "you want to keep, or reply without tools."]
        self.messages += self.backend.tool_results(results, "\n".join(lines))
        reply = self._call(run, self.messages, self.tools)
        if reply is None:
            return
        for c in reply.calls:
            if c.name == "update_notes" and not c.error:
                self.notes = str(c.input.get("notes", ""))
        run.log(type="debrief", text=reply.text, calls=[{"name": c.name, "input": c.input} for c in reply.calls],
                served_by=reply.served_by, reasoning=reply.reasoning[:6000])

    def step(self, run: Run) -> str:
        if (run.decision - self.segment_start >= run.cfg.segment
                or run.msg.state["scenario"] != self.segment_scenario):
            self._new_segment(run)
        elif self.pending_results:          # our last reply ended our turn in a two-model game: now our view
            self._send_results(run, self.pending_results, new_turn=True, upcoming=run.decision)
        self.pending_results = None
        run.ended.clear()       # ends already shown at a reset or before this reply
        if run.spectate_file is not None and not run.replaying:
            run.spectate({"ev": "decision", "d": run.decision, "turn": run.msg.state["turn"],
                          "scenario": run.msg.state["scenario"]})
            run.spectate({"ev": "obs", "d": run.decision, "text": self.seen})
        reply = self._call(run, self.messages, self.tools)
        if reply is None:
            return "stalled"
        if reply.refused:
            run.log(type="refusal", details=str(getattr(reply.raw, "stop_details", None)))
            return "refusal"
        self.messages += self.backend.assistant(reply)
        calls = reply.calls
        run.log(type="model", text=reply.text, calls=[{"name": c.name, "input": c.input} for c in calls],
                served_by=reply.served_by, usage=reply.usage, reasoning=reply.reasoning[:6000],
                **({"truncated": True} if reply.truncated else {}))
        if not calls:
            # A reply cut off by the output limit has no tool calls and its reasoning is not sent back, so without
            # this the model is never told why nothing happened and tends to think the same way again (Gemini 4
            # Neon did so up to 56 times in a match, December 2026; harness version 3).
            nudge = (CUTOFF_NOTE.format(limit=getattr(self.backend, "max_tokens", "the")) if reply.truncated
                     else "Use the tools to act, and end_turn when done.")
            self.messages += self.backend.user(nudge + "\n\n" + self._obs(run, include_map=False, upcoming=run.decision + 1))
            return "ok"

        results, actions, queries, failed = [], 0, 0, False
        turn_before, scenario_before = run.msg.state["turn"], run.msg.state["scenario"]
        side_before = run.msg.state.get("side")
        # A turn is a turn number and the side to move: with two models in one game (head-to-head) both sides play
        # turn 1, so the turn number alone does not show that this side's turn is over.
        my_turn_over = lambda: run.msg.state["turn"] != turn_before or run.msg.state.get("side") != side_before
        for c in calls:
            if c.error:
                out = f"Error: {c.error}."
                failed = True
            elif c.name == "update_notes":
                self.notes = str(c.input.get("notes", ""))
                out = "notes saved"
            elif run.msg.kind != "decision" or run.msg.state["scenario"] != scenario_before:
                out = "Skipped: the scenario ended."
            elif my_turn_over():
                out = "Skipped: your turn ended."
            elif failed:
                out = "Skipped: an earlier action in this reply failed."
            elif c.name == "run_python" and self.code is not None:
                out = self._run_code(run, str(c.input.get("code") or ""), turn_before, scenario_before, side_before)
            elif c.name in GAME_TOOL_NAMES or c.name in QUERY_TOOL_NAMES:
                if c.name in GAME_TOOL_NAMES:
                    actions += 1
                    over = actions > run.cfg.max_actions_per_reply and "Skipped: too many actions in one reply."
                else:
                    queries += 1
                    over = queries > MAX_QUERIES_PER_REPLY and "Skipped: too many queries in one reply."
                if over:
                    results.append((c.id, over))
                    continue
                if c.name == "end_turn":
                    _log_end_turn(run)
                res = _strip_hidden(send(run, build_command(c.name, c.input)))
                if run.msg.kind != "decision":
                    out = "The game has ended."
                elif run.msg.state["scenario"] != scenario_before:
                    out = "The scenario ended."
                elif res is None:
                    out = "ok"
                else:
                    out = json.dumps(res)
                    if res.get("ok") is False:
                        failed = True
                run.log(type="action", tool=c.name, input=c.input, result=out[:500])
            else:
                out = f"Unknown tool {c.name}."
            results.append((c.id, out))

        if run.msg.kind != "decision":
            return "ok"
        if run.msg.state["scenario"] != scenario_before:
            self._debrief(run, results)
            return "ok"
        if run.msg.state.get("side") != side_before:
            # Another side (an opponent model) is to move now: the state on hand is theirs, not ours. Hold the
            # results back and attach this side's own view at its next decision.
            self.pending_results = results
            return "ok"
        new_turn = run.msg.state["turn"] != turn_before
        self._send_results(run, results, new_turn, upcoming=run.decision + 1)
        return "ok"

    def _send_results(self, run: Run, results: list, new_turn: bool, upcoming: int):
        """Answer the reply's tool calls, with the current view attached to the last result. upcoming: the decision
        number of the model's next reply (this reply's + 1, or this one's when results were held back for its turn)."""
        obs = self._obs(run, include_map=new_turn, upcoming=upcoming)
        last_id, last_out = results[-1]
        results[-1] = (last_id, last_out + "\n\n" + obs)
        # No picture when the next decision starts with a memory reset: that conversation is dropped unseen.
        resetting = upcoming - self.segment_start >= run.cfg.segment
        self.messages += self.backend.tool_results(results, image=self._picture(run) if new_turn and not resetting else None)


class ClaudePolicy(ModelPolicy):
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000, client=None,
                 allow_fallback: bool = False):
        super().__init__(AnthropicBackend(model, effort, max_tokens, client, allow_fallback))


class OpenAICompatPolicy(ModelPolicy):
    def __init__(self, model: str, **backend_kwargs):
        super().__init__(OpenAIBackend(model, **backend_kwargs))


PRIME_INFERENCE_URL = "https://api.pinference.ai/api/v1"


def prime_credentials() -> tuple[str | None, dict]:
    """API key and headers for Prime Inference: $PRIME_API_KEY, else the `prime login` config."""
    import os
    key, team = os.environ.get("PRIME_API_KEY"), os.environ.get("PRIME_TEAM_ID")
    cfg_path = Path.home() / ".prime" / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
            key = key or cfg.get("api_key")
            team = team or cfg.get("team_id")
        except (OSError, json.JSONDecodeError):
            pass
    return key, ({"X-Prime-Team-ID": team} if team else {})


def endpoint_prices(base_url: str, api_key: str | None, model: str, headers: dict | None = None):
    """(input, output, cache read) USD per million tokens from the endpoint's /models listing, or Nones."""
    try:
        import httpx
        r = httpx.get(base_url.rstrip("/") + "/models", timeout=30,
                      headers={"Authorization": f"Bearer {api_key}", **(headers or {})})
        for m in r.json().get("data", []):
            if m.get("id") == model:
                pr = m.get("pricing") or {}
                return pr.get("input_usd_per_mtok"), pr.get("output_usd_per_mtok"), pr.get("cache_read_usd_per_mtok")
    except Exception:
        pass
    return None, None, None
