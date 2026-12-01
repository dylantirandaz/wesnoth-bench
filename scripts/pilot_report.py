"""Summarise a batch of short runs (e.g. ten seeds of one battle): outcomes, spread, and how much dice luck explains.

  python scripts/pilot_report.py STORE_DIR [--glob 'Northern_Rebirth/*-first1-*.jsonl']

Luck is the engine's own measure: damage dealt and taken relative to what the hit chances predicted
(luck_damage_dealt / luck_damage_taken in each run's metrics). Net luck = dealt - taken. The share of an
outcome's variance that net luck explains is the noise a luck adjustment would remove.
"""
import argparse, json, statistics as st
from math import sqrt
from pathlib import Path


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def r_squared(x, y):
    """Share of y's variance explained by a straight line in x (0 if either does not vary)."""
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    mx, my = st.mean(x), st.mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy * sxy / (sxx * syy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--glob", default="Northern_Rebirth/*-first1-*.jsonl")
    a = ap.parse_args()
    runs, pending = [], []
    for f in sorted(Path(a.store).glob(a.glob)):
        if f.name.endswith((".cut.jsonl", ".replay.jsonl")):
            continue
        rows = [json.loads(l) for l in open(f)]
        start = next((r for r in rows if r["type"] == "start"), {})
        s = rows[-1] if rows and rows[-1]["type"] == "summary" else None
        if not s or s.get("stop_reason") not in ("scenario_limit", "exit"):
            pending.append((start.get("seed"), (s or {}).get("stop_reason", "running"),
                            sum(1 for r in rows if r["type"] == "model")))
            continue
        m = s.get("metrics") or {}
        sc = (s.get("turn_use") or [[None, None]])[0]
        runs.append({"seed": start.get("seed"), "won": int(s.get("scenarios_won", 0) >= 1), "turn": sc[0], "limit": sc[1],
                     "decisions": s.get("decisions"), "cost": s.get("cost_usd") or 0.0, "lost": m.get("units_lost"),
                     "trade": m.get("trade_ratio"), "luck": (m.get("luck_damage_dealt") or 0) - (m.get("luck_damage_taken") or 0),
                     "dice": start.get("dice")})
    print(f"{'seed':>5} {'result':>7} {'turn':>9} {'orders':>6} {'cost':>7} {'lost':>5} {'trade':>6} {'net luck':>9}")
    for r in runs:
        print(f"{r['seed']!s:>5} {'won' if r['won'] else 'lost':>7} {str(r['turn']) + '/' + str(r['limit']):>9} {r['decisions']!s:>6} "
              f"{r['cost']:>7.2f} {r['lost']!s:>5} {r['trade']!s:>6} {r['luck']:>+9.3f}")
    for seed, why, n in pending:
        print(f"{seed!s:>5} {'(' + why + f', {n} orders so far)':>30}")
    if not runs:
        return
    n, k = len(runs), sum(r["won"] for r in runs)
    lo, hi = wilson(k, n)
    print(f"\nfirst battle won {k} of {n}: {k / n:.0%}, 95% interval {lo:.0%} to {hi:.0%}")
    print(f"cost per run: mean ${st.mean(r['cost'] for r in runs):.2f}, total ${sum(r['cost'] for r in runs):.2f}")
    luck = [r["luck"] for r in runs]
    for name, key in (("won (0/1)", "won"), ("units lost", "lost"), ("trade ratio", "trade")):
        ys = [r[key] for r in runs if r[key] is not None]
        xs = [r["luck"] for r in runs if r[key] is not None]
        if len(ys) < 2:
            continue
        r2 = r_squared(xs, ys)
        print(f"{name:>12}: mean {st.mean(ys):.2f}, sd {st.stdev(ys):.2f}"
              + (f"; net luck explains {r2:.0%} of its variance" if r2 is not None else ""))
    print(f"net luck: mean {st.mean(luck):+.3f}, sd {st.stdev(luck) if n > 1 else 0:.3f}"
          f" ({sum(1 for r in runs if r['dice'] == 'keyed')} of {n} runs on keyed dice)")


if __name__ == "__main__":
    main()
