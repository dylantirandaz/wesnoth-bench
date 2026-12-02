"""Degradation curves: does a model's play get worse as a long run goes on?

  python scripts/degradation.py STORE_DIR [--glob '**/*.jsonl'] [--json OUT.json]

Each run is cut into its memory stretches (the stretch between two memory resets; a new battle always starts a
new one). Per stretch: the share of game commands that failed, repeated identical failing calls (the "debug
loop" seen in long-horizon benchmarks), forced end turns, how long the notes the model carried in were, attack
regret (expected value lost against the best attack available), and units left unused at end of turn (logged
from late 2026 on). Then the trend over stretches, and the first stretch where play collapses, if it does.
"""
import argparse, json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def stretches(rows: list[dict]) -> list[dict]:
    out, cur, battle = [], None, 0
    last_fail, streak = None, 0

    def new(notes):
        return {"battle": battle, "decisions": 0, "commands": 0, "failed": 0, "repeat_failures": 0, "forced_end_turns": 0,
                "notes_chars": len(notes or ""), "regrets": [], "idle": [], "own_losses": 0}
    cur = new("")
    for r in rows:
        t = r.get("type")
        if t == "scenario_start":
            battle += 1
            cur["battle"] = battle if cur["decisions"] == 0 else cur["battle"]
        elif t == "memory_reset":
            if cur["decisions"]:
                out.append(cur)
            cur = new(r.get("notes"))
            cur["battle"] = battle
            last_fail, streak = None, 0
        elif t == "model":
            cur["decisions"] += 1
        elif t == "action":
            cur["commands"] += 1
            if '"ok": false' in (r.get("result") or ""):
                cur["failed"] += 1
                sig = (r.get("tool"), json.dumps(r.get("input"), sort_keys=True))
                streak = streak + 1 if sig == last_fail else 1
                if streak >= 2:
                    cur["repeat_failures"] += 1
                last_fail = sig
            else:
                last_fail, streak = None, 0
        elif t == "forced_end_turn":
            cur["forced_end_turns"] += 1
        elif t == "attack_eval" and r.get("regret") is not None:
            cur["regrets"].append(r["regret"])
        elif t == "end_turn":
            cur["idle"].append(r["idle"] / max(1, r["units"]))
        elif t == "unit_died" and r.get("own"):
            cur["own_losses"] += 1
    if cur["decisions"]:
        out.append(cur)
    for i, s in enumerate(out):
        s["index"] = i
        s["fail_rate"] = s["failed"] / s["commands"] if s["commands"] else 0.0
        s["regret"] = st.fmean(s["regrets"]) if s["regrets"] else None
        s["idle_share"] = st.fmean(s["idle"]) if s["idle"] else None
        del s["regrets"], s["idle"]
    return out


def slope(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if len(pts) < 3:
        return None
    mx, my = st.fmean(p[0] for p in pts), st.fmean(p[1] for p in pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx else None


def collapse(segs: list[dict]) -> int | None:
    """The first stretch (after the first two) where failures jump: at least 20% of commands, three times the
    run's typical rate so far, or a debug loop of three or more repeated failing calls."""
    for i in range(2, len(segs)):
        base = st.median(s["fail_rate"] for s in segs[:i])
        s = segs[i]
        if s["commands"] >= 5 and (s["fail_rate"] >= max(0.2, 3 * base) or s["repeat_failures"] >= 3):
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--glob", default="**/*.jsonl")
    ap.add_argument("--json")
    a = ap.parse_args()
    report = []
    for f in sorted(Path(a.store).glob(a.glob)):
        if f.name.endswith((".replay.jsonl", ".trace.jsonl", ".cut.jsonl")):
            continue
        rows = [json.loads(l) for l in open(f) if l.strip()]
        start = next((r for r in rows if r.get("type") == "start"), None)
        if not start or start.get("match") or not any(r.get("type") == "model" for r in rows):
            continue                    # matches interleave two players' stretches; not measured here
        segs = stretches(rows)
        idx = [s["index"] for s in segs]
        trend = {k: slope(idx, [s[k] for s in segs]) for k in ("fail_rate", "regret", "idle_share", "notes_chars")}
        c = collapse(segs)
        model = (start.get("policy") or {}).get("model", "?").split("/")[-1]
        print(f"\n{f.relative_to(a.store)}  ({model}, {len(segs)} memory stretches)")
        print(f"  {'#':>3} {'battle':>6} {'orders':>6} {'commands':>8} {'failed':>7} {'loops':>5} {'forced':>6} {'notes':>6} {'regret':>7} {'idle':>5}")
        for s in segs:
            regret = "-" if s["regret"] is None else f"{s['regret']:.2f}"
            idle = "-" if s["idle_share"] is None else f"{s['idle_share']:.0%}"
            print(f"  {s['index']:>3} {s['battle']:>6} {s['decisions']:>6} {s['commands']:>8} {s['fail_rate']:>7.0%} "
                  f"{s['repeat_failures']:>5} {s['forced_end_turns']:>6} {s['notes_chars']:>6} {regret:>7} {idle:>5}")
        tr = ", ".join(f"{k.replace('_', ' ')} {v:+.3f}/stretch" for k, v in trend.items() if v is not None)
        print(f"  trend: {tr or 'too few stretches'}; collapse: {f'stretch {c}' if c is not None else 'none'}")
        report.append({"path": str(f.relative_to(a.store)), "model": model, "campaign": start.get("campaign"),
                       "difficulty": start.get("difficulty"), "seed": start.get("seed") or 1,   # run.py has always defaulted to 1
                       "stretches": segs, "trend": trend, "collapse": c})
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
