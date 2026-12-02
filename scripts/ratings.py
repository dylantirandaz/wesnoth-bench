"""Ratings from head-to-head matches: Bradley-Terry strengths on an Elo-like scale, with bootstrap intervals.

  python scripts/ratings.py STORE_DIR [--json OUT.json]

Reads every finished match trace (scripts/h2h.py) under STORE_DIR. A win counts 1, a draw 1/2 to each side.
Each model also gets one virtual draw against an average opponent, so an unbeaten model has a finite rating.
Ratings are 400 * log10(strength), centred on 1500, so a 200-point gap means the stronger model is expected to
score about 76%. Intervals resample whole matches. Matches stopped by API trouble or caps are left out.
"""
import argparse, json, math, random, sys
from collections import defaultdict
from pathlib import Path


def arm(desc: dict) -> str:
    return " ".join(b for b in [(desc.get("model") or desc.get("name") or "?").split("/")[-1],
                                desc.get("reasoning_effort") or desc.get("effort")] if b)


def load_matches(store) -> list[dict]:
    out = []
    for f in sorted(Path(store).rglob("*.jsonl")):
        try:
            rows = [json.loads(l) for l in open(f) if l.strip()]
        except (OSError, json.JSONDecodeError):
            continue
        start = next((r for r in rows if r.get("type") == "start" and r.get("match")), None)
        s = rows[-1] if rows and rows[-1].get("type") == "summary" else None
        if not start or not s or s.get("stop_reason") != "exit":
            continue
        a, b = arm(start["match"]["1"]), arm(start["match"]["2"])
        w = s.get("winner_side")
        out.append({"path": str(f), "side1": a, "side2": b, "map": s.get("map"), "seed": s.get("seed"),
                    "score1": 1.0 if w == 1 else 0.0 if w == 2 else 0.5})
    return out


def fit(matches: list[dict], iters: int = 500) -> dict[str, float]:
    """Bradley-Terry by minorise-maximise (Hunter 2004), with a virtual draw against an average opponent."""
    players = sorted({m["side1"] for m in matches} | {m["side2"] for m in matches})
    wins, games = defaultdict(float), defaultdict(float)
    for m in matches:
        a, b = m["side1"], m["side2"]
        wins[a] += m["score1"]; wins[b] += 1 - m["score1"]
        games[(a, b)] += 1; games[(b, a)] += 1
    p = {x: 1.0 for x in players}
    for _ in range(iters):
        new = {}
        for i in players:
            denom = sum(games[(i, j)] / (p[i] + p[j]) for j in players if j != i) + 1.0 / (p[i] + 1.0)
            new[i] = (wins[i] + 0.5) / denom
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))     # keep the geometric mean at 1
        p = {k: v / g for k, v in new.items()}
    return {k: 1500 + 400 * math.log10(v) for k, v in p.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--json")
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    matches = load_matches(a.store)
    if not matches:
        print("no finished matches")
        return
    ratings = fit(matches)
    rng, boot = random.Random(0), defaultdict(list)
    for _ in range(a.reps):
        sample = [matches[rng.randrange(len(matches))] for _ in matches]
        for k, v in fit(sample, iters=200).items():
            boot[k].append(v)
    record = defaultdict(lambda: [0, 0, 0])
    for m in matches:
        for me, score in ((m["side1"], m["score1"]), (m["side2"], 1 - m["score1"])):
            record[me][0 if score == 1 else 1 if score == 0.5 else 2] += 1
    print(f"{len(matches)} finished matches\n")
    print(f"  {'model':<34} {'rating':>6} {'95% interval':>14}   won-drawn-lost")
    rows = []
    for k, v in sorted(ratings.items(), key=lambda t: -t[1]):
        b = sorted(boot[k])
        lo, hi = (b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]) if b else (v, v)
        w, d, l = record[k]
        print(f"  {k:<34} {v:>6.0f} {lo:>6.0f}-{hi:<6.0f}   {w}-{d}-{l}")
        rows.append({"model": k, "rating": v, "ci": [lo, hi], "won": w, "drawn": d, "lost": l})
    seat1 = sum(m["score1"] for m in matches) / len(matches)
    print(f"\n  first seat scored {seat1:.0%} of points (50% means no first-move advantage)")
    if a.json:
        Path(a.json).write_text(json.dumps({"matches": len(matches), "ratings": rows, "first_seat_score": seat1}, indent=1))


if __name__ == "__main__":
    main()
