"""Head-to-head standings: Bradley-Terry ratings on an Elo-like scale with bootstrap intervals, plus the plain
numbers game tournaments report.

  python scripts/ratings.py STORE_DIR [--json OUT.json]

Reads every finished match trace (scripts/h2h.py) under STORE_DIR. Reported, following other head-to-head game
benchmarks:
  score         points per game, a win 1 and a draw 1/2 (chess, microRTS and AIIDE StarCraft tournaments)
  rank range    the ranks a model holds in the middle 95% of bootstrap resamples; ranges that overlap are a tie.
                (LMArena's spread compares intervals instead, which is more conservative: a model that lost two
                games in three to every rival could still show 1-3.)
  rating        Bradley-Terry strength, 400 * log10, centred on 1500, with 95% bootstrap intervals (LMArena,
                Kaggle Game Arena); a 200-point gap means the stronger model is expected to score about 76%
  vs average    the score the rating predicts against an average opponent
  matrix        each pairing's score, games played, and what the ratings predict (round-robin crosstables)
  maps          each model's score per map (microRTS reports per map)
  game facts    first-seat score, share of decisive games, average length
  ahead         per pairing, the share of bootstrap resamples in which the first-named model is rated higher
  factions      each model's score with each faction, and each faction's score in games that are not mirrors
  protocol      with --suite, the frozen suite's settings and rules, copied into the JSON for the standings page
Each model also gets one virtual draw against an average opponent, so an unbeaten model has a finite rating.
Intervals resample whole matches. Matches stopped by API or harness trouble are left out (they are played again).
From harness version 5 a side that passes its own cost cap or refuses forfeits: the game counts as its loss
(the match summary's forfeit_side). Before version 5 the cap was shared, and a game it stopped was left out too.
"""
import argparse, json, math, random, sys
from collections import defaultdict
from pathlib import Path


def arm(desc: dict) -> str:
    return " ".join(b for b in [(desc.get("model") or desc.get("name") or "?").split("/")[-1],
                                desc.get("reasoning_effort") or desc.get("effort")] if b)


def versions(spec: str) -> set[int]:
    """"2-3" -> {2, 3}; "4" -> {4}."""
    lo, _, hi = spec.partition("-")
    return set(range(int(lo), int(hi or lo) + 1))


FORFEITS_FROM = 5          # the first harness version in which a side can forfeit (wesnoth_bench/h2h.py)


def load_matches(store, harness: set[int] | None = None, skipped: list | None = None) -> list[dict]:
    """Finished matches played with a harness version in `harness` (default: 2 and later). Version 1 had the
    view-leak bug and is never rated. Matches of other versions are counted into `skipped` if given.
    Finished: the game ended in the game, or (version 5 on) one side forfeited it and lost."""
    out = []
    for f in sorted(Path(store).rglob("*.jsonl")):
        try:
            rows = [json.loads(l) for l in open(f) if l.strip()]
        except (OSError, json.JSONDecodeError):
            continue
        start = next((r for r in rows if r.get("type") == "start" and r.get("match")), None)
        s = rows[-1] if rows and rows[-1].get("type") == "summary" else None
        if not start or not s:
            continue
        version = start.get("harness") or 1
        # (an older trace that somehow carried forfeit_side is still read by its own version's rules)
        forfeit = s.get("forfeit_side") if version >= FORFEITS_FROM else None
        if s.get("stop_reason") != "exit" and forfeit not in (1, 2):
            continue
        if version < 2:                         # played with the view-leak bug (wesnoth_bench/h2h.py): not rated
            continue
        if harness is not None and version not in harness:
            if skipped is not None:
                skipped.append(version)
            continue
        a, b = arm(start["match"]["1"]), arm(start["match"]["2"])
        w = 3 - forfeit if forfeit in (1, 2) else s.get("winner_side")
        sides = s.get("sides") or {}
        replies, cutoffs = {1: 0, 2: 0}, {1: 0, 2: 0}
        for r in rows:
            if r.get("type") == "model" and r.get("side") in (1, 2):
                replies[r["side"]] += 1
                # harness 3 logs "truncated"; before it, a reply that used the whole 16000-token budget was cut off
                out_tokens = (r.get("usage") or {}).get("output_tokens") or 0
                cutoffs[r["side"]] += bool(r.get("truncated") or out_tokens >= 16000)
        out.append({"path": str(f), "side1": a, "side2": b, "map": s.get("map"), "seed": s.get("seed"),
                    "score1": 1.0 if w == 1 else 0.0 if w == 2 else 0.5, "harness": start.get("harness"),
                    "forfeit": forfeit if forfeit in (1, 2) else None,
                    "factions": s.get("factions") or start.get("factions"),
                    "turns": s.get("turns_played"),
                    "cost1": (sides.get("1") or {}).get("cost_usd") or 0.0, "cost2": (sides.get("2") or {}).get("cost_usd") or 0.0,
                    "replies1": replies[1], "replies2": replies[2], "cutoffs1": cutoffs[1], "cutoffs2": cutoffs[2]})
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


def groups(matches: list[dict]) -> list[list[dict]]:
    """Split matches into groups of models connected by games played. Ratings mean something only within a
    group: two models that never met, directly or through common opponents, cannot be placed on one scale."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for m in matches:
        parent[find(m["side1"])] = find(m["side2"])
    out = {}
    for m in matches:
        out.setdefault(find(m["side1"]), []).append(m)
    return sorted(out.values(), key=lambda g: -len(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--json")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--harness", default="2-3", help="harness versions to rate together, e.g. 2-3 or 4 (agent.HARNESS_VERSION)")
    ap.add_argument("--suite", help="the frozen suite these matches were played under (suites/*.json), for the JSON")
    a = ap.parse_args()
    other = []
    matches = load_matches(a.store, versions(a.harness), other)
    if other:
        print(f"({len(other)} finished matches from harness versions {sorted(set(other))} are rated separately: --harness)")
    old = sum(1 for f in Path(a.store).rglob("*.jsonl") if '"match"' in f.read_text()[:4000] and '"harness"' not in f.read_text()[:4000])
    if old:
        print(f"({old} matches from before the view-leak fix are not rated)")
    if not matches:
        print("no finished matches")
        if a.json:
            Path(a.json).write_text(json.dumps({"matches": 0, "ratings": [], "first_seat_score": None, "not_rated_old": old,
                                                "harness_pool": a.harness, "other_versions": len(other)}, indent=1))
        return
    rows, pairs, maps, factions, rng = [], [], [], [], random.Random(0)
    print(f"{len(matches)} finished matches")
    forfeits = [m for m in matches if m.get("forfeit")]
    if forfeits:
        print(f"({len(forfeits)} of them forfeited: a side passed its cost cap or refused, and lost)")
    expected = lambda ra, rb: 1 / (1 + 10 ** ((rb - ra) / 400))
    for gi, group in enumerate(groups(matches), start=1):
        ratings, boot, ranks, above = fit(group), defaultdict(list), defaultdict(list), defaultdict(int)
        for _ in range(a.reps):
            sample = [group[rng.randrange(len(group))] for _ in group]
            fitted = fit(sample, iters=200)
            for x, vx in fitted.items():
                for y, vy in fitted.items():
                    above[(x, y)] += vx > vy
            for k, v in fitted.items():
                boot[k].append(v)
                ranks[k].append(1 + sum(1 for j, w in fitted.items() if j != k and w > v))
        ci = {}
        for k, v in ratings.items():
            b = sorted(boot[k])
            ci[k] = (b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]) if b else (v, v)
        per = defaultdict(lambda: {"w": 0, "d": 0, "l": 0, "cost": 0.0, "replies": 0, "cutoffs": 0, "forfeited": 0})
        for m in group:
            for side, me, score in ((1, m["side1"], m["score1"]), (2, m["side2"], 1 - m["score1"])):
                p = per[me]
                p["w" if score == 1 else "d" if score == 0.5 else "l"] += 1
                p["cost"] += m.get(f"cost{side}", 0.0)
                p["replies"] += m.get(f"replies{side}", 0)
                p["cutoffs"] += m.get(f"cutoffs{side}", 0)
                p["forfeited"] += m.get("forfeit") == side
        order = sorted(ratings, key=lambda k: -ratings[k])
        print(f"\n  group {gi}: {len(group)} matches (ratings compare only within a group)")
        print(f"  {'rank':>6}  {'model':<28} {'score':>6} {'W-D-L':>9} {'rating':>7} {'95% interval':>13} {'vs avg':>7} {'$/game':>7}")
        for i, k in enumerate(order, start=1):
            lo, hi = ci[k]
            rk = sorted(ranks[k]) or [i]                    # ranks across the resamples
            best, worst = rk[int(0.025 * len(rk))], rk[int(0.975 * len(rk)) - 1] if len(rk) > 1 else rk[0]
            p = per[k]; games = p["w"] + p["d"] + p["l"]
            score = (p["w"] + 0.5 * p["d"]) / games
            row = {"model": k, "rank": i, "rank_range": [best, worst], "games": games, "score": score,
                   "rating": ratings[k], "ci": [lo, hi], "vs_average": expected(ratings[k], 1500),
                   "won": p["w"], "drawn": p["d"], "lost": p["l"], "cost_per_game": p["cost"] / games,
                   "cutoff_share": p["cutoffs"] / p["replies"] if p["replies"] else 0.0, "forfeited": p["forfeited"],
                   "group": gi, "group_matches": len(group)}
            rows.append(row)
            rr = f"{best}" if best == worst else f"{best}-{worst}"
            print(f"  {i:>2} ({rr:>3})  {k:<28} {score:>6.0%} {p['w']:>3}-{p['d']}-{p['l']:<3} {ratings[k]:>7.0f} "
                  f"{lo:>6.0f}-{hi:<6.0f} {row['vs_average']:>7.0%} {row['cost_per_game']:>7.2f}")
        # the crosstable: every pairing, from the first-named model's side, with what the ratings predict
        for i, x in enumerate(order):
            for y in order[i + 1:]:
                ms = [m for m in group if {m["side1"], m["side2"]} == {x, y}]
                if not ms:
                    continue
                xs = [m["score1"] if m["side1"] == x else 1 - m["score1"] for m in ms]
                pairs.append({"a": x, "b": y, "games": len(ms), "a_won": sum(1 for v in xs if v == 1),
                              "drawn": sum(1 for v in xs if v == 0.5), "b_won": sum(1 for v in xs if v == 0),
                              "a_score": sum(xs) / len(xs), "predicted_a": expected(ratings[x], ratings[y]),
                              "a_ahead": above[(x, y)] / a.reps, "group": gi})
        for k in order:
            for mp in sorted({m["map"] for m in group}):
                xs = [m["score1"] if m["side1"] == k else 1 - m["score1"] for m in group if m["map"] == mp and k in (m["side1"], m["side2"])]
                if xs:
                    maps.append({"model": k, "map": mp, "games": len(xs), "score": sum(xs) / len(xs), "group": gi})
            # each model's score with each faction it played
            per = defaultdict(list)
            for m in group:
                for side, me, sc in ((1, m["side1"], m["score1"]), (2, m["side2"], 1 - m["score1"])):
                    if me == k and m.get("factions"):
                        per[m["factions"][side - 1]].append(sc)
            for fac, xs in sorted(per.items()):
                factions.append({"model": k, "faction": fac, "games": len(xs), "score": sum(xs) / len(xs), "group": gi})
    if pairs:
        print("\n  pairings (first-named model's score, and what the ratings predict)")
        for p in pairs:
            print(f"    {p['a']} vs {p['b']}: {p['a_won']}-{p['drawn']}-{p['b_won']} in {p['games']}, "
                  f"score {p['a_score']:.0%}, predicted {p['predicted_a']:.0%}")
    seat1 = sum(m["score1"] for m in matches) / len(matches)
    decisive = sum(1 for m in matches if m["score1"] != 0.5) / len(matches)
    turns = [m["turns"] for m in matches if m.get("turns")]
    # per map: its factions (when one matchup was played there) and the first seat's score
    map_facts = []
    for mp in sorted({m["map"] for m in matches}):
        ms = [m for m in matches if m["map"] == mp]
        fs = {tuple(m["factions"]) for m in ms if m.get("factions")}
        map_facts.append({"map": mp, "games": len(ms), "first_seat_score": sum(m["score1"] for m in ms) / len(ms),
                          "factions": list(fs.pop()) if len(fs) == 1 else None})
    # each faction's score in games between different factions (a mirror says nothing about the faction)
    fac_score = defaultdict(list)
    for m in matches:
        f = m.get("factions")
        if f and f[0] != f[1]:
            fac_score[f[0]].append(m["score1"]); fac_score[f[1]].append(1 - m["score1"])
    faction_facts = [{"faction": k, "games": len(v), "score": sum(v) / len(v)} for k, v in sorted(fac_score.items())]
    protocol = None
    if a.suite:
        suite = json.loads(Path(a.suite).read_text())
        protocol = {k: v for k, v in suite.items() if k != "games"}
        protocol["maps"] = len({g["map"] for g in suite.get("games", [])})
    harness = defaultdict(int)
    for m in matches:
        harness[str(m.get("harness"))] += 1
    print(f"\n  first seat scored {seat1:.0%} of points (50% means no first-move advantage); "
          f"{decisive:.0%} of games were decisive; {sum(turns) / max(1, len(turns)):.1f} turns on average")
    if a.json:
        Path(a.json).write_text(json.dumps({"matches": len(matches), "ratings": rows, "pairs": pairs, "maps": maps,
                                            "first_seat_score": seat1, "decisive_share": decisive,
                                            "average_turns": sum(turns) / max(1, len(turns)), "harness": dict(harness),
                                            "harness_pool": a.harness, "other_versions": len(other),
                                            "not_rated_old": old, "factions": factions, "map_facts": map_facts,
                                            "faction_facts": faction_facts,
                                            "total_cost": sum(m["cost1"] + m["cost2"] for m in matches),
                                            "forfeits": len(forfeits),
                                            "reps": a.reps, "protocol": protocol}, indent=1))

if __name__ == "__main__":
    main()
