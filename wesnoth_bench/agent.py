"""Plays a Wesnoth campaign with a policy and writes a JSONL trace.

Policies
  * ClaudePolicy   a model on the Messages API with tool use and agent-managed notes
  * EndTurnPolicy  does nothing (harness self-test)
Baselines (the game's own AI) run through run_baseline().

Scoring is computed from engine messages only:
  * campaign progress: scenarios won, furthest scenario, turns used vs allowed
  * army stewardship: own units lost, veterans (level 2+) carried into each scenario, gold carried
  * attack quality: for each attack, its value against the best attack the same unit had from the
    same hex (engine combat simulation; the agent never sees this)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .env import Message, WesnothEnv
from .render import render_observation

# ---------------------------------------------------------------- tools

def _tool(name, description, props=None, required=None):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props or {}, "required": required or [],
                             "additionalProperties": False}}

UNIT = {"unit": {"type": "string", "description": "unit id, as listed under YOUR UNITS"}}
XY = {"x": {"type": "integer"}, "y": {"type": "integer"}}

GAME_TOOLS = [
    _tool("move", "Move one of your units toward a hex. It stops early if it runs into a hidden enemy.",
          {**UNIT, **XY}, ["unit", "x", "y"]),
    _tool("attack", "Attack an adjacent enemy with one of your units. weapon is the attack number (1 = first listed); "
          "omit it to let the game pick the best weapon.",
          {**UNIT, "target": {"type": "string", "description": "enemy unit id"}, "weapon": {"type": "integer"}},
          ["unit", "target"]),
    _tool("recruit", "Recruit a unit onto an empty castle hex connected to the keep your leader stands on.",
          {"type": {"type": "string"}, **XY}, ["type", "x", "y"]),
    _tool("recall", "Recall a unit from your recall list onto an empty castle hex connected to your leader's keep.",
          {**UNIT, **XY}, ["unit", "x", "y"]),
    _tool("end_turn", "End your turn."),
]
QUERY_TOOLS = [
    _tool("reach", "List the hexes one of your units can reach this turn (x, y, moves left).", UNIT, ["unit"]),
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
GAME_TOOL_NAMES = {t["name"] for t in GAME_TOOLS}
QUERY_TOOL_NAMES = {t["name"] for t in QUERY_TOOLS}

SYSTEM_PROMPT = """You are playing a campaign of The Battle for Wesnoth, a turn-based fantasy strategy game, as the player's side.

HOW TO PLAY
Each turn you receive the visible state: your units, enemies in sight, gold, villages, objectives and the map. Act with tools; you may call several in one reply and they run in order, stopping at the first one that fails. Call end_turn when you are done with the turn.
Read the OBJECTIVES: they say how to win and lose each scenario, and scenarios differ.
Coordinates are hex columns x and rows y. Hexes in even-numbered columns sit half a hex lower than odd ones, so the six neighbours of (x, y) are (x, y-1), (x, y+1), and, for odd x: (x-1, y-1), (x-1, y), (x+1, y-1), (x+1, y); for even x: (x-1, y), (x-1, y+1), (x+1, y), (x+1, y+1).
To attack, first move next to the enemy, then attack. Use reach to see where a unit can go and preview_attack for the game's own attack prediction.
Units in a campaign carry over: surviving units, their experience and part of your gold go into the next scenario, and units that gain enough experience level up. Losing veterans now makes later scenarios harder.

YOUR MEMORY
Your conversation is cleared every {segment} decisions and at the start of each new scenario. After a reset you see only the notes you saved with update_notes and the current state. Keep your notes current.
"""

PRICES = {
    "claude-opus-5-5": {"in": 4.0, "out": 20.0, "cache_read": 0.20},
    "claude-sonnet-5-5": {"in": 2.0, "out": 10.0, "cache_read": 0.10},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01},
    "claude-fable-5-2": {"in": 8.0, "out": 40.0, "cache_read": 0.20},
}

# ---------------------------------------------------------------- run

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

    def log(self, **record):
        record.setdefault("decision", self.decision)
        self.trace.append(record)
        if self.cfg.trace_path:
            with open(self.cfg.trace_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def current(self) -> dict | None:
        return self.scenarios[-1] if self.scenarios else None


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
               "own_deaths": 0, "kills": 0, "result": None, "end_turn": None}
        run.scenarios.append(rec)
        run.map_info = None
        run.log(type="scenario_start", **rec)
    elif m.kind == "unit_died":
        cur = run.current()
        if cur:
            cur["own_deaths" if r.get("own") else "kills"] += 1
        run.log(type="unit_died", **{k: r.get(k) for k in ("unit", "unit_type", "level", "own", "turn")})
    elif m.kind == "scenario_end":
        cur = run.current()
        if cur and cur["result"] is None:
            cur["result"], cur["end_turn"] = r["result"], r["turn"]
        run.log(type="scenario_end", scenario=r["scenario"], result=r["result"], turn=r["turn"])


def advance_events(run: Run):
    """Ack engine messages until the next decision or exit."""
    while run.msg.kind not in ("decision", "exit"):
        _handle_event(run, run.msg)
        run.msg = run.env.ack()
    if run.msg.kind == "decision":
        st = run.msg.state
        if st.get("map"):
            run.map_info = st["map"]
            run.map_info["legend"] = st.get("terrain_legend", {})
            st["fogged_set"] = st.get("fogged", [])
            run._fogged = st["fogged_set"]
        else:
            st["fogged_set"] = getattr(run, "_fogged", [])


def send(run: Run, cmd: dict) -> dict | None:
    run.msg = run.env.send(cmd)
    result = run.msg.last_result if run.msg.kind == "decision" else None
    if result and result.get("_eval") and cmd.get("cmd") == "attack":
        opts = result["_eval"]
        chosen = [o for o in opts if o.get("chosen")]
        best = max((o["value"] for o in opts), default=None)
        if chosen and best is not None:
            run.log(type="attack_eval", chosen=chosen[0], best_value=best,
                    regret=best - chosen[0]["value"], options=len(opts))
    advance_events(run)
    return result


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
        "wall_seconds": round(time.time() - t0, 1),
    }


def run_campaign(policy, cfg: RunConfig) -> dict:
    if cfg.trace_path:
        Path(cfg.trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.trace_path).write_text("")
    env = WesnothEnv(campaign=cfg.campaign, difficulty=cfg.difficulty, scenario=cfg.scenario, seed=cfg.seed)
    run = Run(cfg, env)
    t0 = time.time()
    stop = "exit"
    try:
        run.msg = env.start()
        advance_events(run)
        run.log(type="start", campaign=cfg.campaign, difficulty=cfg.difficulty, policy=policy.describe())
        policy.begin(run)
        while run.msg.kind == "decision":
            if run.decision >= cfg.max_decisions:
                stop = "max_decisions"
                break
            if policy.cost_usd() > cfg.max_cost_usd:
                stop = "cost_cap"
                break
            key = (run.msg.state["scenario"], run.msg.state["turn"])
            if key != run.turn_key:
                run.turn_key, run.replies_this_turn = key, 0
            if run.replies_this_turn >= cfg.max_replies_per_turn:
                run.log(type="forced_end_turn", scenario=key[0], turn=key[1])
                send(run, {"cmd": "end_turn"})
                continue
            run.replies_this_turn += 1
            status = policy.step(run)
            run.decision += 1
            if status in ("refusal", "stalled"):
                stop = status
                break
    finally:
        env.close()
    s = summarize(run, policy, stop, t0)
    run.log(**s)
    return s


def run_baseline(cfg: RunConfig, ai_config: str = "ai/ais/ai_default_rca.cfg") -> dict:
    """The game's own AI plays the campaign. No model, no cost."""
    if cfg.trace_path:
        Path(cfg.trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.trace_path).write_text("")
    env = WesnothEnv(campaign=cfg.campaign, difficulty=cfg.difficulty, scenario=cfg.scenario, seed=cfg.seed,
                     baseline_ai=ai_config)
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
            run.msg = env.ack()
    finally:
        env.close()
    s = summarize(run, _B(), "exit", t0)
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


class ClaudePolicy:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000, client=None):
        import anthropic
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.messages: list[dict] = []
        self.notes = ""
        self.segment_start = 0
        self.segment_scenario = None
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "requests": 0}

    def describe(self):
        return {"name": "claude", "model": self.model, "effort": self.effort}

    def cost_usd(self):
        p = PRICES.get(self.model, PRICES["claude-opus-5-5"])
        u = self.usage
        return (u["input_tokens"] * p["in"] + u["cache_creation_input_tokens"] * p["in"] * 1.25
                + u["cache_read_input_tokens"] * p["cache_read"] + u["output_tokens"] * p["out"]) / 1e6

    def begin(self, run: Run):
        self.system = [{"type": "text", "text": SYSTEM_PROMPT.format(segment=run.cfg.segment),
                        "cache_control": {"type": "ephemeral"}}]
        self._new_segment(run, first=True)

    def _obs(self, run: Run, include_map: bool) -> str:
        return render_observation(run.msg.state, run.map_info, include_map=include_map)

    def _new_segment(self, run: Run, first: bool = False):
        self.segment_start = run.decision
        self.segment_scenario = run.msg.state["scenario"]
        parts = []
        if not first:
            parts.append("MEMORY RESET. Your earlier conversation is gone.")
            parts.append("YOUR NOTES\n" + (self.notes or "(you saved no notes)"))
            run.log(type="memory_reset", notes=self.notes)
        parts.append(self._obs(run, include_map=True))
        self.messages = [{"role": "user", "content": "\n\n".join(parts)}]

    def _call(self):
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=self.system, tools=TOOLS,
                      messages=self.messages, output_config={"effort": self.effort},
                      cache_control={"type": "ephemeral"})
        if self.model in ("claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"):
            return self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                    fallbacks="default", **kwargs)
        return self.client.messages.create(**kwargs)

    def step(self, run: Run) -> str:
        if (run.decision - self.segment_start >= run.cfg.segment
                or run.msg.state["scenario"] != self.segment_scenario):
            self._new_segment(run)
        response = None
        for attempt in range(4):
            try:
                response = self._call()
                break
            except (self.anthropic.RateLimitError, self.anthropic.InternalServerError):
                time.sleep(15 * (attempt + 1))
            except self.anthropic.APIConnectionError:
                time.sleep(5 * (attempt + 1))
        if response is None:
            run.log(type="error", error="API unavailable after retries")
            return "stalled"
        u = response.usage
        self.usage["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            self.usage[k] += getattr(u, k, 0) or 0
        if response.stop_reason == "refusal":
            run.log(type="refusal", details=str(getattr(response, "stop_details", None)))
            return "refusal"
        self.messages.append({"role": "assistant", "content": response.content})
        calls = [b for b in response.content if b.type == "tool_use"]
        run.log(type="model", text=" ".join(b.text for b in response.content if b.type == "text").strip(),
                calls=[{"name": c.name, "input": c.input} for c in calls], served_by=response.model)
        if not calls:
            self.messages.append({"role": "user", "content": "Use the tools to act, and end_turn when done.\n\n"
                                  + self._obs(run, include_map=False)})
            return "ok"

        results, actions, failed, turn_before = [], 0, False, run.msg.state["turn"]
        scenario_before = run.msg.state["scenario"]
        for c in calls:
            if c.name == "update_notes":
                self.notes = c.input.get("notes", "")
                out = "notes saved"
            elif failed:
                out = "Skipped: an earlier action in this reply failed."
            elif run.msg.kind != "decision" or run.msg.state["scenario"] != scenario_before:
                out = "Skipped: the scenario ended."
            elif c.name in GAME_TOOL_NAMES or c.name in QUERY_TOOL_NAMES:
                if c.name in GAME_TOOL_NAMES:
                    actions += 1
                    if actions > run.cfg.max_actions_per_reply:
                        out = "Skipped: too many actions in one reply."
                        results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
                        continue
                cmd = {"cmd": c.name, **c.input}
                res = _strip_hidden(send(run, cmd))
                if run.msg.kind != "decision":
                    out = "The game has ended."
                elif res is None:
                    out = "ok"
                else:
                    out = json.dumps(res)
                    if res.get("ok") is False:
                        failed = True
                run.log(type="action", tool=c.name, input=c.input, result=out[:500])
            else:
                out = f"Unknown tool {c.name}."
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})

        if run.msg.kind != "decision":
            return "ok"
        new_turn = run.msg.state["turn"] != turn_before or run.msg.state["scenario"] != scenario_before
        obs = self._obs(run, include_map=new_turn)
        results[-1]["content"] = results[-1]["content"] + "\n\n" + obs
        self.messages.append({"role": "user", "content": results})
        return "ok"
