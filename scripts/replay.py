"""Replay a recorded model run through the engine and recompute its summary (new metrics included).

Seeded games are deterministic, so feeding the same commands and choices in the same order replays the
same game. The script checks that: every unit death and scenario result must match the original trace.

  python scripts/replay.py runs/pilot/Two_Brothers/<run>.jsonl
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import RunConfig, run_campaign
from wesnoth_bench.replay import ReplayPolicy, events


def main(path, spectate=None, data_dir=None):
    rows = [json.loads(l) for l in open(path)]
    start = next(r for r in rows if r["type"] == "start")
    summary = rows[-1] if rows[-1]["type"] == "summary" else {}
    partial = not summary         # a run still in progress: replay what it has done so far
    out = Path(path).with_suffix(".replay.jsonl")
    cfg = RunConfig(campaign=start["campaign"], difficulty=start["difficulty"],
                    seed=start.get("seed") or summary.get("seed") or 1, dice=start.get("dice", "stream"),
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
