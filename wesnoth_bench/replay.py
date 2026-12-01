"""Replaying and resuming recorded runs.

Seeded games are deterministic: feeding the engine the same commands and choices in the same order replays
the same game. ReplayPolicy plays a trace back (for metrics, the spectator viewer, or checks). ResumePolicy
replays a run that stopped part way and then hands the game to a live model, which continues from exactly
where the run stopped, with its saved notes. The only difference from an unbroken run is one memory reset at
the resume point, and the trace records it.
"""
from __future__ import annotations

from collections import defaultdict

from .agent import GAME_TOOL_NAMES, QUERY_TOOL_NAMES, build_command, send
from .render import render_observation


def events(rows):
    """The game outcomes a replay must reproduce: every unit death and scenario result, in order."""
    return [(r["type"], r.get("scenario"), r.get("result"), r.get("unit"), r.get("turn")) for r in rows
            if r["type"] in ("unit_died", "scenario_end")]


def last_notes(rows) -> str:
    notes = ""
    for r in rows:
        if r["type"] in ("model", "debrief"):
            for c in r.get("calls") or []:
                if c.get("name") == "update_notes" and isinstance((c.get("input") or {}).get("notes"), str):
                    notes = c["input"]["notes"]
        elif r["type"] in ("memory_reset", "resume") and r.get("notes"):
            notes = r["notes"]
    return notes


def spent(rows) -> float:
    return sum((r.get("usage") or {}).get("cost_usd", 0.0) for r in rows if r["type"] == "model")


class ReplayPolicy:
    """Plays back a trace: each decision sends the commands the model's reply executed, in order."""
    notes = ""

    def __init__(self, rows):
        self.decisions = [r["decision"] for r in rows if r["type"] == "model"]
        self.actions = defaultdict(list)
        for r in rows:
            if r["type"] == "action":
                self.actions[r["decision"]].append(r)
        self.picks = [r["picked"] for r in rows if r["type"] == "choice"]
        self.reset_notes = [r.get("notes") or "" for r in rows if r["type"] in ("memory_reset", "resume")]
        self.i = 0
        self.seg_start, self.seg_scn, self.prev_turn = None, None, None
        start = next((r for r in rows if r["type"] == "start"), {})
        self.model = (start.get("policy") or {}).get("model", "replay")

    def describe(self): return {"name": "replay", "of": self.model}
    def cost_usd(self): return 0.0
    def begin(self, run): pass

    @property
    def done(self):
        return self.i >= len(self.decisions)

    def observation(self, run):
        """The text the model received before this decision, rebuilt with the same rules as ModelPolicy:
        a full view with the map at each memory reset, the map again whenever the turn changed."""
        st = run.msg.state
        parts = []
        new_segment = (self.seg_start is None or run.decision - self.seg_start >= run.cfg.segment
                       or st["scenario"] != self.seg_scn)
        if new_segment:
            if self.seg_start is not None:
                notes = self.reset_notes.pop(0) if self.reset_notes else ""
                parts += ["MEMORY RESET. Your earlier conversation is gone.", "YOUR NOTES\n" + (notes or "(you saved no notes)")]
            self.seg_start, self.seg_scn = run.decision, st["scenario"]
        notes = []
        if run.forced_end_turn:
            notes.append("NOTE: your previous turn was ended by the game because you used too many replies in it.")
            run.forced_end_turn = False
        include_map = new_segment or st["turn"] != self.prev_turn
        self.prev_turn = st["turn"]
        parts.append(render_observation(st, run.map_info, story=run.take_story(), include_map=include_map, notes=notes))
        return "\n\n".join(parts)

    def choose(self, run, choice):
        return self.picks.pop(0) if self.picks else 1

    def step(self, run):
        if self.done:
            return "stalled"
        d = self.decisions[self.i]
        self.i += 1
        run.spectate({"ev": "decision", "d": d, "turn": run.msg.state["turn"], "scenario": run.msg.state["scenario"]})
        if run.spectate_file is not None:
            run.spectate({"ev": "obs", "d": d, "text": self.observation(run)})
        for a in self.actions.get(d, []):
            if run.msg.kind != "decision":
                break
            if a["tool"] in GAME_TOOL_NAMES or a["tool"] in QUERY_TOOL_NAMES:
                send(run, build_command(a["tool"], a["input"]))
        return "ok"


class ResumePolicy:
    """Replays a stopped run to its last decision, checks the replay matches, then lets `live` play on."""

    def __init__(self, rows, live):
        self.replay = ReplayPolicy(rows)
        self.live = live
        self.original = events(rows)
        self.notes = last_notes(rows)
        self.prior_cost = spent(rows)
        self.live_started = False
        self.other_model_replies = 0

    @property
    def usage(self):
        return getattr(self.live, "usage", {})

    def describe(self):
        return {**self.live.describe(), "resumed": True}

    def cost_usd(self):
        return self.prior_cost + self.live.cost_usd()

    def prepare(self, run):
        if hasattr(self.live, "prepare"):
            self.live.prepare(run)

    def begin(self, run):
        pass

    def choose(self, run, choice):
        return self.live.choose(run, choice) if self.live_started else self.replay.choose(run, choice)

    def step(self, run):
        if not self.replay.done:
            return self.replay.step(run)
        if not self.live_started:
            replayed = events(run.trace)
            if self.original[:len(replayed)] != replayed or len(replayed) < len(self.original):
                run.replaying = False
                run.log(type="error", error="resume: the replay did not reproduce the recorded game")
                return "stalled"
            run.replaying = False
            run.story_buf.clear()           # already shown to the model before the run stopped
            run.ended.clear()
            run.forced_end_turn = False
            self.live.notes = self.notes
            run.log(type="resume", decision=run.decision, scenario=run.msg.state["scenario"],
                    turn=run.msg.state["turn"], notes=self.notes, prior_cost_usd=round(self.prior_cost, 4))
            self.live._new_segment(run, first=False)
            self.live_started = True
        status = self.live.step(run)
        self.other_model_replies = getattr(self.live, "other_model_replies", 0)
        return status
