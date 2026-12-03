"""Head-to-head: two models play one multiplayer game against each other, each seeing only its own side.

The engine's bridge already builds every observation for the side that is acting (its units, its fog, the
enemies it can see), so two agent-controlled sides need no engine change: decisions arrive over the same bridge
one side at a time, and the match routes each to that side's policy. Each policy keeps its own conversation,
notes and memory schedule, counted in its own decisions.

Fairness: the same seed gives the same map, leaders and keyed dice, so playing each pairing twice with the seats
swapped cancels any first-move or faction advantage. Ratings over many matches: scripts/ratings.py.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .agent import Run, RunConfig, advance_events, send
from .env import WesnothEnv

MATCH_NOTE = """

THIS GAME
This is a one-off multiplayer battle against another player, not a campaign: there is no next scenario and no
carryover. You win by defeating the enemy leader (or every enemy unit) before the turns run out; if both
leaders survive the last turn, the game is a draw."""

FACTIONS = ["Loyalists", "Rebels", "Northerners", "Undead", "Knalgans", "Drakes"]

# Version 2 (2026-12-02): before it, a side whose turn ended was shown the opponent's view (both sides play
# turn 1, and the end of a turn was detected by the turn number alone), and calls left in its reply ran on the
# opponent's turn. Matches from version 1 are kept as a record but never rated (scripts/ratings.py).
# Version 3 (2026-12-03): a reply cut off by the output limit before any tool call tells the model so
# (agent.CUTOFF_NOTE) instead of the plain "use the tools"; nothing else changed, and only a model that hits the
# limit sees a difference, so versions 2 and 3 are rated together.
HARNESS_VERSION = 3


@dataclass
class MatchConfig:
    map: str = "multiplayer_Hamlets"
    factions: tuple[str, str] = ("Loyalists", "Northerners")
    seed: int = 1
    turns: int = 30
    segment: int = 40
    max_decisions: int = 4000            # both sides together
    max_cost_usd: float = 60.0            # both sides together
    max_replies_per_turn: int = 40
    vision: str = "off"
    trace_path: Path | None = None
    debug: bool = False                  # harness self-tests only: enables the __debug_* commands


class SideView:
    """One side's view of the shared game: everything is the shared Run, except the decision counter (each
    model's memory schedule runs on its own decisions) and the rows it logs, which carry its side."""

    def __init__(self, run: Run, side: int):
        object.__setattr__(self, "_run", run)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "decision", 0)

    def __getattr__(self, name):
        return getattr(self._run, name)

    def __setattr__(self, name, value):
        if name in ("decision", "side"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._run, name, value)

    def log(self, **record):
        record.setdefault("decision", self.decision)
        self._run.log(side=self.side, **record)


def winner_of(rows: list[dict]) -> int | None:
    """The side that won, from who was still standing when the game ended; None for a draw or no result."""
    end = next((r for r in reversed(rows) if r.get("type") == "scenario_end"), None)
    if not end or not end.get("standing"):
        return None
    alive = [s["side"] for s in end["standing"] if s.get("agent") and s.get("leader")]
    return alive[0] if len(alive) == 1 else None


def play_match(policies: dict[int, object], mc: MatchConfig) -> dict:
    """Play one game: policies maps side number (1, 2) to a policy. Returns the match summary row."""
    args = ["--controller", "1:human", "--controller", "2:human", "--side", f"1:{mc.factions[0]}",
            "--side", f"2:{mc.factions[1]}", "--turns", str(mc.turns)]
    env = WesnothEnv(campaign=None, mp_scenario=mc.map, mp_args=args, seed=mc.seed, dice="keyed", debug=mc.debug)
    rcfg = RunConfig(campaign=f"mp:{mc.map}", seed=mc.seed, segment=mc.segment, max_decisions=mc.max_decisions,
                     max_replies_per_turn=mc.max_replies_per_turn, trace_path=mc.trace_path, dice="keyed",
                     vision=mc.vision, debug=mc.debug)
    if mc.trace_path:
        Path(mc.trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(mc.trace_path).write_text("")
    run = Run(rcfg, env)
    views = {side: SideView(run, side) for side in policies}
    replies = {side: {"key": None, "n": 0} for side in policies}
    for side, pol in policies.items():
        if hasattr(pol, "prepare"):
            pol.prepare(views[side])
            if hasattr(pol, "system"):
                pol.system += MATCH_NOTE
    t0, stop, begun, failed_side = time.time(), "exit", set(), None
    cost = lambda: sum(p.cost_usd() for p in policies.values())
    try:
        run.msg = env.start()
        advance_events(run)
        run.log(type="start", campaign=rcfg.campaign, map=mc.map, factions=list(mc.factions), seed=mc.seed, turns=mc.turns,
                harness=HARNESS_VERSION,
                dice="keyed", vision=mc.vision, match={str(s): p.describe() for s, p in policies.items()})
        while run.msg.kind == "decision":
            side = run.msg.state["side"]
            if side not in policies:
                send(run, {"cmd": "end_turn"})
                continue
            view, pol = views[side], policies[side]
            if sum(v.decision for v in views.values()) >= mc.max_decisions:
                stop = "max_decisions"; break
            if cost() > mc.max_cost_usd:
                stop = "cost_cap"; break
            rep = replies[side]
            key = (run.msg.state["scenario"], run.msg.state["turn"])
            if key != rep["key"]:
                rep["key"], rep["n"] = key, 0
            if rep["n"] >= mc.max_replies_per_turn:
                view.log(type="forced_end_turn", turn=key[1])
                run.forced_end_turn = True
                send(view, {"cmd": "end_turn"})
                continue
            rep["n"] += 1
            if side not in begun:
                if hasattr(pol, "begin"):
                    pol.begin(view)
                begun.add(side)
            try:
                status = pol.step(view)
            except Exception as e:      # an API or harness failure on one side: stop with a summary
                view.log(type="error", error=f"{type(e).__name__}: {e}"[:500])
                stop, failed_side = "crashed", side
                break
            view.decision += 1
            if status in ("refusal", "stalled"):
                stop, failed_side = status, side
                break
    finally:
        env.close()
        for pol in policies.values():
            if hasattr(pol, "close"):
                pol.close()             # e.g. code-mode worker processes
    winner = winner_of(run.trace)
    summary = {"type": "summary", "stop_reason": stop, "map": mc.map, "factions": list(mc.factions), "seed": mc.seed,
               "winner_side": winner, "draw": stop == "exit" and winner is None, "failed_side": failed_side,
               "sides": {str(s): {"policy": p.describe(), "decisions": views[s].decision, "cost_usd": round(p.cost_usd(), 4),
                                  "units_lost": sum(1 for r in run.trace if r.get("type") == "unit_died" and r.get("unit_side") == s)}
                         for s, p in policies.items()},
               "turns_played": max((r.get("turn") or 0) for r in run.trace) if run.trace else 0,
               "wall_seconds": round(time.time() - t0, 1)}
    run.log(**summary)
    return summary
