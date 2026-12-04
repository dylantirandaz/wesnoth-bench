"""Replaying and resuming recorded runs.

Seeded games are deterministic: feeding the engine the same commands and choices in the same order replays
the same game. ReplayPolicy plays a trace back (for metrics, the spectator viewer, or checks).

ResumePolicy continues a run that stopped part way. It cuts the trace back to the run's last scheduled memory
reset, replays up to there, and hands the game to a live model at that reset, with the notes and story it had
then. The model's memory schedule is the one an unbroken run would have had: a job boundary adds no reset of
its own. The decisions after the cut are played again; the cut rows go to a side file and their cost still
counts against the run's cap.
"""
from __future__ import annotations

from collections import defaultdict

from .agent import GAME_TOOL_NAMES, QUERY_TOOL_NAMES, build_command, memory_line, send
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
    return sum((r.get("usage") or {}).get("cost_usd", 0.0) for r in rows if r["type"] in ("model", "debrief"))


def resume_point(rows):
    """Where to resume a stopped run: (prefix rows to replay, rows cut, the reset's decision, its notes or None).

    The cut is at the last memory reset the run had (old traces also mark one at each `resume`), so the live
    model starts exactly as it did there. With no reset yet, the run restarts from its first decision."""
    rows = [r for r in rows if r["type"] != "summary"]
    cut = max((i for i, r in enumerate(rows) if r["type"] == "memory_reset"), default=None)
    if cut is None:
        cut = next((i for i, r in enumerate(rows) if r["type"] in ("model", "refusal", "error")), len(rows))
        return rows[:cut], rows[cut:], 0, None
    return rows[:cut], rows[cut:], rows[cut]["decision"], rows[cut].get("notes") or ""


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
        self.harness = start.get("harness") or 1           # views are rebuilt with the rules the run was played under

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
        if self.harness >= 4:
            line = memory_line(self.seg_start + run.cfg.segment - run.decision)
            if line:
                notes.append(line)
        include_map = new_segment or st["turn"] != self.prev_turn
        self.prev_turn = st["turn"]
        parts.append(render_observation(st, run.map_info, story=run.take_story(), include_map=include_map, notes=notes,
                                        own_villages=self.harness >= 4))
        return "\n\n".join(parts)

    def choose(self, run, choice):
        return self.picks.pop(0) if self.picks else 1

    def step(self, run):
        if self.done:
            return "stalled"
        d = self.decisions[self.i]
        self.i += 1
        run.spectate({"ev": "decision", "d": d, "turn": run.msg.state["turn"], "scenario": run.msg.state["scenario"]})
        seen = self.observation(run)     # always: it consumes the story and notes exactly as the model's view did
        run.spectate({"ev": "obs", "d": d, "text": seen})
        for a in self.actions.get(d, []):
            if run.msg.kind != "decision":
                break
            if a["tool"] in GAME_TOOL_NAMES or a["tool"] in QUERY_TOOL_NAMES:
                send(run, build_command(a["tool"], a["input"]))
        return "ok"


class ResumePolicy:
    """Replays a stopped run to its last memory reset, checks the replay matches, then lets `live` play on.

    Pass the whole recorded trace; `prefix` is what gets replayed (and what the trace file should start with)."""

    def __init__(self, rows, live):
        self.prefix, self.cut, self.reset_at, self.reset_notes = resume_point(rows)
        self.replay = ReplayPolicy(self.prefix)
        self.live = live
        self.original = events(self.prefix)
        self.prior_cost = spent(rows)            # money spent on the cut decisions was spent all the same
        self.cut_cost = spent(self.cut)
        self.cut_decisions = sum(1 for r in self.cut if r["type"] == "model")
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

    def close(self):
        if hasattr(self.live, "close"):
            self.live.close()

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
            # The story, scenario ends and forced-turn note waiting now are what the model saw at this reset.
            self.live.notes = self.reset_notes or ""
            run.log(type="resume", decision=run.decision, scenario=run.msg.state["scenario"],
                    turn=run.msg.state["turn"], notes=self.live.notes, prior_cost_usd=round(self.prior_cost, 4),
                    replayed_from_reset=self.reset_at, decisions_cut=self.cut_decisions,
                    cut_cost_usd=round(self.cut_cost, 4))
            self.live._new_segment(run, first=self.reset_notes is None)
            self.live_started = True
        status = self.live.step(run)
        self.other_model_replies = getattr(self.live, "other_model_replies", 0)
        return status
