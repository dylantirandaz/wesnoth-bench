"""Plays a Wesnoth campaign with a policy and writes a JSONL trace.

Policies
  * ClaudePolicy   a model on the Messages API with tool use and agent-managed notes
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


def build_command(name: str, tool_input: dict) -> dict:
    allowed = ALLOWED_FIELDS[name]
    cmd = {k: v for k, v in (tool_input or {}).items() if k in allowed and isinstance(v, (str, int, float))}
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
Your conversation is cleared every {segment} decisions and at the start of each new scenario. After a reset you see only the notes you saved with update_notes and the current state. Keep your notes current.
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

    def take_story(self) -> str:
        text = "\n".join(self.story_buf).strip()
        self.story_buf.clear()
        if len(text) > STORY_CAP:
            text = "(earlier text cut)\n" + text[-STORY_CAP:]
        return text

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
        run.ended.append({"scenario": r["scenario"], "result": r["result"], "turn": r["turn"],
                          "story": r.get("story") or ""})
        run.log(type="scenario_end", scenario=r["scenario"], result=r["result"], turn=r["turn"])
    elif m.kind == "attack_eval":
        run.pending_eval = r.get("options") or []
    elif m.kind == "turn_cap":
        cur = run.current()
        if cur and cur["result"] is None:
            cur["result"], cur["end_turn"] = "turn_cap", r["turn"]
        run.capped = True
        run.log(type="turn_cap", scenario=r["scenario"], turn=r["turn"], cap=r.get("cap"))


def advance_events(run: Run):
    """Ack engine messages (answering any in-game choice) until the next decision or exit."""
    while run.msg.kind not in ("decision", "exit"):
        if run.msg.kind == "choice":
            r = run.msg.raw
            pick = 1
            if run.policy is not None and hasattr(run.policy, "choose"):
                pick = run.policy.choose(run, r)
            run.log(type="choice", speaker=r.get("speaker"), message=r.get("message"), options=r.get("options"),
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
            run.story_buf.append(st["story"])
            if sum(len(t) for t in run.story_buf) > 4 * STORY_CAP:     # policies that never read it
                run.story_buf[:] = [run.take_story()]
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
        "debug_commands_enabled": run.env.debug,
        "seed": run.cfg.seed,
        "wall_seconds": round(time.time() - t0, 1),
    }


def run_campaign(policy, cfg: RunConfig) -> dict:
    if cfg.trace_path:
        Path(cfg.trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.trace_path).write_text("")
    env = WesnothEnv(campaign=cfg.campaign, difficulty=cfg.difficulty, scenario=cfg.scenario, seed=cfg.seed,
                     addons_dir=cfg.addons_dir, debug=cfg.debug)
    run = Run(cfg, env)
    run.policy = policy
    t0 = time.time()
    stop = "exit"
    try:
        if hasattr(policy, "prepare"):
            policy.prepare(run)     # a choice can come before the first decision
        run.msg = env.start()
        advance_events(run)
        run.log(type="start", campaign=cfg.campaign, difficulty=cfg.difficulty, policy=policy.describe())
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
            key = (run.msg.state["scenario"], run.msg.state["turn"])
            if key != run.turn_key:
                run.turn_key, run.replies_this_turn = key, 0
            if run.replies_this_turn >= cfg.max_replies_per_turn:
                run.log(type="forced_end_turn", scenario=key[0], turn=key[1])
                run.forced_end_turn = True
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


class ClaudePolicy:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000, client=None,
                 allow_fallback: bool = False):
        import anthropic
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        # Off for benchmark runs: a server-side fallback would let a different model play part of the game.
        self.allow_fallback = allow_fallback
        self.other_model_replies = 0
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

    def prepare(self, run: Run):
        self.system = [{"type": "text", "text": SYSTEM_PROMPT.format(segment=run.cfg.segment),
                        "cache_control": {"type": "ephemeral"}}]

    def begin(self, run: Run):
        if not hasattr(self, "system"):
            self.prepare(run)
        self._new_segment(run, first=True)

    def _count(self, resp):
        u = resp.usage
        self.usage["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            self.usage[k] += getattr(u, k, 0) or 0
        served_by = getattr(resp, "model", self.model)
        if served_by and not str(served_by).startswith(self.model):
            self.other_model_replies += 1
        return served_by

    def choose(self, run: Run, choice: dict) -> int:
        """An in-game choice. Asked in a short side conversation: the main one may be mid tool call."""
        opts = choice.get("options") or []
        text = ["The game is asking you to choose.", ""]
        if choice.get("recent"):
            text += ["WHAT HAPPENED", strip_markup(choice["recent"]), ""]
        text += [f"{choice.get('speaker') or 'Narrator'}: {strip_markup(choice.get('message') or '')}", ""]
        text += [f"{i}. {strip_markup(o)}" for i, o in enumerate(opts, start=1)]
        if run.msg is not None and run.msg.kind == "decision":
            text += ["", "CURRENT STATE", self._obs(run, include_map=False, story=None)]
        text += ["", "YOUR NOTES", self.notes or "(none)", "",
                 "Call choose_option with the option number. You may also call update_notes."]
        messages = [{"role": "user", "content": "\n".join(text)}]
        for _ in range(2):
            try:
                resp = self.client.messages.create(model=self.model, max_tokens=4000, system=self.system,
                                                   tools=[CHOICE_TOOL] + META_TOOLS, messages=messages,
                                                   output_config={"effort": self.effort})
            except Exception as e:      # an API failure must not stall the engine
                run.log(type="error", error=f"choice call failed: {e}")
                return 1
            self._count(resp)
            pick = None
            for b in resp.content:
                if b.type == "tool_use" and b.name == "update_notes":
                    self.notes = str(b.input.get("notes", ""))
                elif b.type == "tool_use" and b.name == "choose_option" and pick is None:
                    try:
                        pick = int(b.input.get("option", 1))
                    except (TypeError, ValueError):
                        pick = 1
            if pick is not None:
                return pick if 1 <= pick <= len(opts) else 1
            messages += [{"role": "assistant", "content": resp.content},
                         {"role": "user", "content": [
                             {"type": "tool_result", "tool_use_id": b.id, "content": "notes saved"}
                             for b in resp.content if b.type == "tool_use"]
                          + [{"type": "text", "text": "Now call choose_option."}]}]
            if len(messages[-1]["content"]) == 1:      # no tool calls at all: plain text reply
                messages[-1]["content"] = "Call choose_option with the option number."
        return 1

    def _obs(self, run: Run, include_map: bool, story: str | None = "take") -> str:
        """The current observation. story="take" moves all text shown since the last look into it."""
        if story == "take":
            story = run.take_story()
        notes = []
        if run.forced_end_turn and story is not None:
            notes.append("NOTE: your previous turn was ended by the game because you used too many replies in it.")
            run.forced_end_turn = False
        return render_observation(run.msg.state, run.map_info, story=story, include_map=include_map,
                                  notes=notes)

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
        if self.allow_fallback and self.model in ("claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"):
            return self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                    fallbacks="default", **kwargs)
        return self.client.messages.create(**kwargs)

    def _call_with_retries(self, run: Run):
        for attempt in range(4):
            try:
                return self._call()
            except (self.anthropic.RateLimitError, self.anthropic.InternalServerError):
                time.sleep(15 * (attempt + 1))
            except self.anthropic.APIConnectionError:
                time.sleep(5 * (attempt + 1))
        run.log(type="error", error="API unavailable after retries")
        return None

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
        content = list(results) + [{"type": "text", "text": "\n".join(lines)}]
        self.messages.append({"role": "user", "content": content})
        response = self._call_with_retries(run)
        if response is None:
            return
        served_by = self._count(response)
        calls = [b for b in response.content if b.type == "tool_use"]
        for c in calls:
            if c.name == "update_notes":
                self.notes = str(c.input.get("notes", ""))
        run.log(type="debrief", text=" ".join(b.text for b in response.content if b.type == "text").strip(),
                calls=[{"name": c.name, "input": c.input} for c in calls], served_by=served_by)

    def step(self, run: Run) -> str:
        if (run.decision - self.segment_start >= run.cfg.segment
                or run.msg.state["scenario"] != self.segment_scenario):
            self._new_segment(run)
        run.ended.clear()       # ends already shown at a reset or before this reply
        response = self._call_with_retries(run)
        if response is None:
            return "stalled"
        served_by = self._count(response)
        if response.stop_reason == "refusal":
            run.log(type="refusal", details=str(getattr(response, "stop_details", None)))
            return "refusal"
        self.messages.append({"role": "assistant", "content": response.content})
        calls = [b for b in response.content if b.type == "tool_use"]
        run.log(type="model", text=" ".join(b.text for b in response.content if b.type == "text").strip(),
                calls=[{"name": c.name, "input": c.input} for c in calls], served_by=served_by)
        if not calls:
            self.messages.append({"role": "user", "content": "Use the tools to act, and end_turn when done.\n\n"
                                  + self._obs(run, include_map=False)})
            return "ok"

        results, actions, queries, failed = [], 0, 0, False
        turn_before, scenario_before = run.msg.state["turn"], run.msg.state["scenario"]
        for c in calls:
            if c.name == "update_notes":
                self.notes = str(c.input.get("notes", ""))
                out = "notes saved"
            elif run.msg.kind != "decision" or run.msg.state["scenario"] != scenario_before:
                out = "Skipped: the scenario ended."
            elif run.msg.state["turn"] != turn_before:
                out = "Skipped: your turn ended."
            elif failed:
                out = "Skipped: an earlier action in this reply failed."
            elif c.name in GAME_TOOL_NAMES or c.name in QUERY_TOOL_NAMES:
                if c.name in GAME_TOOL_NAMES:
                    actions += 1
                    over = actions > run.cfg.max_actions_per_reply and "Skipped: too many actions in one reply."
                else:
                    queries += 1
                    over = queries > MAX_QUERIES_PER_REPLY and "Skipped: too many queries in one reply."
                if over:
                    results.append({"type": "tool_result", "tool_use_id": c.id, "content": over})
                    continue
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
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})

        if run.msg.kind != "decision":
            return "ok"
        if run.msg.state["scenario"] != scenario_before:
            self._debrief(run, results)
            return "ok"
        new_turn = run.msg.state["turn"] != turn_before
        obs = self._obs(run, include_map=new_turn)
        results[-1]["content"] = results[-1]["content"] + "\n\n" + obs
        self.messages.append({"role": "user", "content": results})
        return "ok"
