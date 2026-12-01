"""Replay a recorded model run through the engine and recompute its summary (new metrics included).

Seeded games are deterministic, so feeding the same commands and choices in the same order replays the
same game. The script checks that: every unit death and scenario result must match the original trace.

  python scripts/replay.py runs/pilot/Two_Brothers/<run>.jsonl
"""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import RunConfig, run_campaign, send, build_command, GAME_TOOL_NAMES, QUERY_TOOL_NAMES
from wesnoth_bench.render import render_observation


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
        self.reset_notes = [r.get("notes") or "" for r in rows if r["type"] == "memory_reset"]
        self.i = 0
        self.seg_start, self.seg_scn, self.prev_turn = None, None, None
        self.model = (rows[-1].get("policy") or {}).get("model", "replay")

    def describe(self): return {"name": "replay", "of": self.model}
    def cost_usd(self): return 0.0
    def begin(self, run): pass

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
        if self.i >= len(self.decisions):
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


def events(rows):
    return [(r["type"], r.get("scenario"), r.get("result"), r.get("unit"), r.get("turn")) for r in rows
            if r["type"] in ("unit_died", "scenario_end")]


def main(path, spectate=None, data_dir=None):
    rows = [json.loads(l) for l in open(path)]
    start = next(r for r in rows if r["type"] == "start")
    summary = rows[-1] if rows[-1]["type"] == "summary" else {}
    partial = not summary         # a run still in progress: replay what it has done so far
    out = Path(path).with_suffix(".replay.jsonl")
    cfg = RunConfig(campaign=start["campaign"], difficulty=start["difficulty"],
                    seed=start.get("seed") or summary.get("seed") or 1,
                    max_decisions=sum(1 for r in rows if r["type"] == "model"), trace_path=out,
                    max_cost_usd=float("inf"), spectate_path=spectate, data_dir=data_dir,
                    addons_dir=start.get("addons_dir"))
    s = run_campaign(ReplayPolicy(rows), cfg)
    replayed = [json.loads(l) for l in open(out)]
    a, b = events(rows), events(replayed)
    same = a[:len(b)] == b and (partial or len(a) == len(b))
    s["replay_matches_original"] = same
    s["original"] = {k: summary.get(k) for k in ("policy", "cost_usd", "stop_reason", "decisions", "usage")}
    with open(out, "a") as f:
        f.write(json.dumps({"type": "replay_check", "matches_original": same}) + "\n")
    print(json.dumps({"replay_matches_original": same, "scenarios_won": s["scenarios_won"], "metrics": s["metrics"]},
                     indent=1))
    if not same:
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print(f"first difference at event {i}: original {a[i:i+2]} replay {b[i:i+2]}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--spectate", help="also write the spectator viewer's full-state stream to this file")
    ap.add_argument("--data-dir", help="alternative game data folder")
    a = ap.parse_args()
    main(a.trace, a.spectate, a.data_dir)
