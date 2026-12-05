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

from .agent import HARNESS_VERSION, Run, RunConfig, advance_events, send
from .env import WesnothEnv

MATCH_NOTE = """

THIS GAME
This is a one-off multiplayer battle against another player, not a campaign: there is no next scenario and no
carryover. You win by defeating the enemy leader (or every enemy unit) before the turns run out; if both
leaders survive the last turn, the game is a draw."""

# The Default era's faction ids, exactly as the engine knows them. The engine meets an unknown id (such as
# "Knalgans") by logging an error and quietly giving that side a random faction, so play_match refuses one.
FACTIONS = ["Loyalists", "Rebels", "Northerners", "Undead", "Knalgan Alliance", "Drakes"]

# Harness versions (HARNESS_VERSION, in agent.py): before version 2 (2026-12-02), a side whose turn ended was shown
# the opponent's view (both sides play turn 1, and the end of a turn was detected by the turn number alone), and
# calls left in its reply ran on the opponent's turn. Matches from version 1 are kept as a record but never rated.
# Version 4 (2026-12-04) also fixed, for head to head: each side now gets the [enemy turn] report of attacks on
# its units (none were sent), its own text queue (one side's leftover text could reach the other), its own
# level-up choices (all took option 1), and its own forced-end-turn note (it went to whichever side looked next).
# Version 5 (2026-12-05), found by an audit of version 4:
#   * Unit names. Every unit's name ("Spearman#7") came from one sequence for the whole game, assigned when either side
#     first saw the unit, so the gap between a side's own new numbers counted the units the other side had been shown,
#     mostly its recruits out of sight. Each side now names units in its own sequence, with its own mark
#     ("Spearman#a7" for side 1, "Spearman#b7" for side 2), so a name never stands for two units, even in a mirror.
#     Keying one shared name per unit by its owner or by whoever saw it first would not do: the number on an enemy unit
#     would then count the enemy's own units. A game keeps the names of the version it was played under (replays).
#   * Losing on purpose to void a game. The cost cap was shared, and a game stopped by it or by a refusal was not
#     rated, so a side that was losing could spend its way to the cap, or refuse, and its loss disappeared. Each side
#     now has its own cap (max_cost_usd_per_side), and a side that passes it or refuses loses the game (forfeit_side).
#     A failure that is not the side's doing (the API unavailable, a harness error) still leaves the game unrated, to
#     be played again. None of the version 4 games (canon-v4) stopped early: all 126 ended in the game.
FORFEITS = ("cost_cap", "refusal")       # stop reasons that are the stopping side's own doing: it loses (version 5 on)
PER_SIDE = 5                             # the first harness version with per-side names, caps and forfeits


@dataclass
class MatchConfig:
    map: str = "multiplayer_Hamlets"
    factions: tuple[str, str] = ("Loyalists", "Northerners")
    seed: int = 1
    turns: int = 30
    segment: int = 40
    max_decisions: int = 4000            # both sides together
    max_cost_usd: float = 60.0            # both sides together; games played under harness versions before 5
    max_cost_usd_per_side: float = 30.0   # each side on its own, harness version 5 on: a side that passes it loses
    max_replies_per_turn: int = 40
    vision: str = "off"
    trace_path: Path | None = None
    spectate_path: Path | None = None    # the viewer's full-state stream (read by people, never by a model)
    debug: bool = False                  # harness self-tests only: enables the __debug_* commands


class SideView:
    """One side's view of the shared game: everything is the shared Run, except what belongs to one player:
    the decision counter (each model's memory schedule runs on its own decisions), the text the game showed
    that side, the note that the harness ended its last turn, and the rows it logs, which carry its side."""
    OWN = ("decision", "side", "forced_end_turn")

    def __init__(self, run: Run, side: int):
        object.__setattr__(self, "_run", run)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "decision", 0)
        object.__setattr__(self, "forced_end_turn", False)
        if run.side_story is None:
            run.side_story = {}

    def __getattr__(self, name):
        return getattr(self._run, name)

    def __setattr__(self, name, value):
        if name in self.OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._run, name, value)

    @property
    def story_buf(self) -> list[str]:
        return self._run.side_story.setdefault(self.side, [])

    def take_story(self) -> str:
        return Run.take_story(self)

    def log(self, **record):
        record.setdefault("decision", self.decision)
        self._run.log(side=self.side, **record)

    def spectate(self, record: dict):
        self._run.spectate({**record, "side": self.side})


def winner_of(rows: list[dict]) -> int | None:
    """The side that won, from who was still standing when the game ended; None for a draw or no result."""
    end = next((r for r in reversed(rows) if r.get("type") == "scenario_end"), None)
    if not end or not end.get("standing"):
        return None
    alive = [s["side"] for s in end["standing"] if s.get("agent") and s.get("leader")]
    return alive[0] if len(alive) == 1 else None


def play_match(policies: dict[int, object], mc: MatchConfig, harness: int | None = None) -> dict:
    """Play one game: policies maps side number (1, 2) to a policy. Returns the match summary row.

    harness: the version whose rules the game is played under; the current one for a new game. A replay passes the
    recorded game's (its start row's), since its commands name units as that version did."""
    bad = [f for f in mc.factions if f not in FACTIONS]
    if bad:
        raise ValueError(f"unknown faction {bad}: the engine would pick one at random; use one of {FACTIONS}")
    version = harness or HARNESS_VERSION
    per_side = version >= PER_SIDE
    args = ["--controller", "1:human", "--controller", "2:human", "--side", f"1:{mc.factions[0]}",
            "--side", f"2:{mc.factions[1]}", "--turns", str(mc.turns)]
    env = WesnothEnv(campaign=None, mp_scenario=mc.map, mp_args=args, seed=mc.seed, dice="keyed", debug=mc.debug,
                     spectate=mc.spectate_path is not None, aliases="per_side" if per_side else "shared")
    rcfg = RunConfig(campaign=f"mp:{mc.map}", seed=mc.seed, segment=mc.segment, max_decisions=mc.max_decisions,
                     max_replies_per_turn=mc.max_replies_per_turn, trace_path=mc.trace_path, dice="keyed",
                     vision=mc.vision, debug=mc.debug)
    if mc.trace_path:
        Path(mc.trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(mc.trace_path).write_text("")
    run = Run(rcfg, env)
    run.harness = version
    if mc.spectate_path:
        Path(mc.spectate_path).parent.mkdir(parents=True, exist_ok=True)
        run.spectate_file = open(mc.spectate_path, "w", buffering=1)
    views = {side: SideView(run, side) for side in policies}
    run.choosers = {side: (pol, views[side]) for side, pol in policies.items()}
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
        if per_side and run.aliases != "per_side":
            # An engine built from an older patch names units in one shared sequence: the game would carry the leak.
            raise RuntimeError(f"the engine does not give each side its own unit names (it reports {run.aliases!r}); "
                               "rebuild it from the current patches/ (scripts/setup.sh)")
        run.log(type="start", campaign=rcfg.campaign, map=mc.map, factions=list(mc.factions), seed=mc.seed, turns=mc.turns,
                harness=version,
                dice="keyed", vision=mc.vision, match={str(s): p.describe() for s, p in policies.items()},
                **({"max_cost_usd_per_side": mc.max_cost_usd_per_side} if per_side else {}))
        while run.msg.kind == "decision":
            side = run.msg.state["side"]
            if side not in policies:
                send(run, {"cmd": "end_turn"})
                continue
            view, pol = views[side], policies[side]
            if sum(v.decision for v in views.values()) >= mc.max_decisions:
                stop = "max_decisions"; break
            if per_side:
                # Checked for both sides before every decision, so a side is stopped at the first decision after its
                # spending passed its cap (an in-game choice it was asked on the other's turn costs too).
                over = [s for s, p in policies.items() if p.cost_usd() > mc.max_cost_usd_per_side]
                if over:
                    stop, failed_side = "cost_cap", (over[0] if len(over) == 1 else None)
                    break
            elif cost() > mc.max_cost_usd:
                stop = "cost_cap"; break
            rep = replies[side]
            key = (run.msg.state["scenario"], run.msg.state["turn"])
            if key != rep["key"]:
                rep["key"], rep["n"] = key, 0
            if rep["n"] >= mc.max_replies_per_turn:
                view.log(type="forced_end_turn", turn=key[1])
                view.forced_end_turn = True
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
        if run.spectate_file is not None:
            run.spectate_file.close()
    winner = winner_of(run.trace)
    # Version 5 on, a side that stopped the game by its own doing (FORFEITS) loses it. Both sides over the cap at
    # once (possible only through an in-game choice) is no one's forfeit, and the game is not rated.
    forfeit = failed_side if per_side and stop in FORFEITS and failed_side in policies else None
    if forfeit is not None:
        winner = next(s for s in policies if s != forfeit)
    summary = {"type": "summary", "stop_reason": stop, "map": mc.map, "factions": list(mc.factions), "seed": mc.seed,
               "winner_side": winner, "draw": stop == "exit" and winner is None, "failed_side": failed_side,
               **({"forfeit_side": forfeit} if per_side else {}),
               "sides": {str(s): {"policy": p.describe(), "decisions": views[s].decision, "cost_usd": round(p.cost_usd(), 4),
                                  "units_lost": sum(1 for r in run.trace if r.get("type") == "unit_died" and r.get("unit_side") == s)}
                         for s, p in policies.items()},
               "turns_played": max((r.get("turn") or 0) for r in run.trace) if run.trace else 0,
               "wall_seconds": round(time.time() - t0, 1)}
    run.log(**summary)
    return summary
