"""Replay a recorded head-to-head game through the engine, for the spectator viewer.

Each side's recorded commands are fed back in order (keyed dice and the same seed make the game repeat), and the
viewer's full-state stream is written as the game is replayed. The replay must reproduce every unit death and
the result, or it fails.

  python scripts/replay_match.py runs/matches/<map>/<game>.jsonl --spectate OUT.jsonl
"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.h2h import MatchConfig, play_match
from wesnoth_bench.replay import ReplayPolicy, events


def side_rows(rows, side):
    """The rows a side's ReplayPolicy needs: its own decisions, actions, choices and memory resets."""
    start = next(r for r in rows if r["type"] == "start")
    model = (start.get("match") or {}).get(str(side), {}).get("model")
    own = [r for r in rows if r.get("side") == side]
    return [{**start, "policy": {"model": model}}] + own


def main(path, spectate):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    start = next(r for r in rows if r["type"] == "start")
    summary = rows[-1] if rows[-1]["type"] == "summary" else None
    if not summary:
        sys.exit(f"{path}: the game has no summary (unfinished); not replayed")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "replay.jsonl"
        mc = MatchConfig(map=start["map"], factions=tuple(start["factions"]), seed=start["seed"], turns=start["turns"],
                         vision=start.get("vision", "off"), trace_path=out, spectate_path=spectate,
                         max_cost_usd=float("inf"))
        # under the rules the game was played with: its commands name units as that harness version did
        play_match({1: ReplayPolicy(side_rows(rows, 1)), 2: ReplayPolicy(side_rows(rows, 2))}, mc,
                   harness=start.get("harness") or 1)
        replayed = [json.loads(l) for l in open(out) if l.strip()]
    a, b = events(rows), events(replayed)
    same = a == b
    print(json.dumps({"replay_matches_original": same, "events": len(a)}))
    if not same:
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print(f"first difference at event {i}: original {a[i:i+2]} replay {b[i:i+2]}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--spectate", required=True, help="write the spectator viewer's full-state stream here")
    a = ap.parse_args()
    main(a.trace, a.spectate)
