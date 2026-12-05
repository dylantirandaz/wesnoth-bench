"""Head-to-head ratings: a known strength gap is recovered, an unbeaten model stays finite, and real scripted
matches from scripts/h2h.py are read. Mostly synthetic; the scripted matches cost nothing."""
import json, math, random, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from ratings import fit, load_matches

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

rng = random.Random(1)
ms = []
for i in range(2000):                    # A scores 76% against B: about 200 rating points
    s = 1.0 if rng.random() < 0.76 else 0.0
    ms.append({"side1": "A", "side2": "B", "score1": s} if i % 2 else {"side1": "B", "side2": "A", "score1": 1 - s})
r = fit(ms)
check(abs((r["A"] - r["B"]) - 200) < 25, f"a 76% scorer is rated about 200 points higher ({r['A'] - r['B']:.0f})")
r = fit([{"side1": "A", "side2": "B", "score1": 1.0}] * 5)
check(math.isfinite(r["A"]) and r["A"] > r["B"], f"an unbeaten model gets a finite rating ({r['A']:.0f} vs {r['B']:.0f})")
r = fit([{"side1": "A", "side2": "B", "score1": 0.5}] * 6)
check(abs(r["A"] - r["B"]) < 1, "draws only: equal ratings")

from ratings import groups
two = [{"side1": "A", "side2": "B", "score1": 1.0}, {"side1": "C", "side2": "D", "score1": 0.0}, {"side1": "B", "side2": "A", "score1": 0.5}]
g = groups(two)
check(len(g) == 2 and {m["side1"] for m in g[0]} | {m["side2"] for m in g[0]} == {"A", "B"},
      "models that never met, directly or through common opponents, are rated in separate groups")
store = Path(tempfile.mkdtemp())
for seat in (1, 2):
    subprocess.run([sys.executable, str(REPO / "scripts/h2h.py"), "--a", "greedy", "--b", "endturn", "--seed", "4",
                    "--seat", str(seat), "--turns", "5", "--out", str(store)], check=True, capture_output=True, cwd=REPO)
files = sorted(store.rglob("*.jsonl"))
check(len(files) == 2 and all("multiplayer_Hamlets" in str(f) for f in files), "scripts/h2h.py files both seatings under the map")
m = load_matches(store)
check(len(m) == 2 and {m[0]["side1"], m[1]["side1"]} == {"greedy_attack", "end_turn"}, "both seatings are read, with the players swapped")
sys.path.insert(0, str(REPO))
from wesnoth_bench.agent import HARNESS_VERSION
CUR = ["--harness", str(HARNESS_VERSION)]            # rate the matches just played, whatever the default pool is
out = subprocess.run([sys.executable, str(REPO / "scripts/ratings.py"), str(store), "--reps", "50"] + CUR, capture_output=True, text=True, cwd=REPO)
check("finished matches" in out.stdout and "first seat" in out.stdout, "scripts/ratings.py prints a table")
js = store / "r.json"
subprocess.run([sys.executable, str(REPO / "scripts/ratings.py"), str(store), "--reps", "50", "--json", str(js)] + CUR, check=True, capture_output=True, cwd=REPO)
d = json.loads(js.read_text())
r0 = d["ratings"][0]
check(all(k in r0 for k in ("rank", "rank_range", "score", "games", "vs_average", "cost_per_game", "cutoff_share")),
      "each model has a rank, rank range, score, games, expected score vs average, cost and cut-off share")
check(sum(r["games"] for r in d["ratings"]) == 2 * d["matches"] and abs(sum(r["score"] * r["games"] for r in d["ratings"]) - d["matches"]) < 1e-9,
      "scores add up: every game hands out one point")
check(len(d["pairs"]) == 1 and d["pairs"][0]["games"] == 2 and len(d["maps"]) == 2, "the crosstable and per-map scores are written")
check({"first_seat_score", "decisive_share", "average_turns", "harness", "not_rated_old"} <= set(d), "game facts are written")
d2 = json.loads(subprocess.run([sys.executable, str(REPO / "scripts/ratings.py"), str(store), "--reps", "20", "--harness", "2-3", "--json", str(js)],
                               check=True, capture_output=True, text=True, cwd=REPO) and js.read_text())
check(d2["matches"] == 0 and d2["other_versions"] == 2, "matches from another harness version are left out of a pool and counted as such")

# Harness version 5: a side that passes its own cost cap or refuses forfeits, and the game counts as its loss. A failure
# that is not the side's doing (API, harness) leaves the game out, to be played again. Version 4 and before: unchanged.
def write(folder, name, harness, a, b, stop, winner=None, failed=None, **extra):
    f = folder / f"{name}.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    start = {"type": "start", "campaign": "mp:m", "map": "m", "factions": ["Loyalists", "Drakes"], "seed": 1,
             "match": {"1": {"name": "x", "model": a}, "2": {"name": "x", "model": b}}}
    if harness is not None:
        start["harness"] = harness
    summary = {"type": "summary", "stop_reason": stop, "map": "m", "factions": ["Loyalists", "Drakes"], "seed": 1,
               "winner_side": winner, "draw": stop == "exit" and winner is None, "failed_side": failed,
               "sides": {"1": {"cost_usd": 31.0 if failed == 1 else 2.0}, "2": {"cost_usd": 2.0}}, "turns_played": 6, **extra}
    f.write_text(json.dumps(start) + "\n" + json.dumps(summary) + "\n")

v5 = Path(tempfile.mkdtemp())
write(v5, "cap", 5, "p/X", "p/Y", "cost_cap", winner=2, failed=1, forfeit_side=1)       # X passes its cap: Y wins
write(v5, "refuse", 5, "p/X", "p/Y", "refusal", winner=1, failed=2, forfeit_side=2)     # Y refuses: X wins
write(v5, "crash", 5, "p/X", "p/Y", "crashed", failed=1, forfeit_side=None)            # API error: played again
write(v5, "stall", 5, "p/Y", "p/X", "stalled", failed=2, forfeit_side=None)
write(v5, "both", 5, "p/Y", "p/X", "cost_cap", failed=None, forfeit_side=None)         # both over at once: no one's
write(v5, "won", 5, "p/Y", "p/X", "exit", winner=1, forfeit_side=None)
got = {Path(m["path"]).stem: m for m in load_matches(v5, {5})}
check(set(got) == {"cap", "refuse", "won"}, f"version 5: games ended in the game or forfeited are rated; failures are not ({sorted(got)})")
check(got["cap"]["score1"] == 0.0 and got["cap"]["forfeit"] == 1, "a side that passed its own cap lost")
check(got["refuse"]["score1"] == 1.0 and got["refuse"]["forfeit"] == 2, "a side that refused lost")
check(got["won"]["forfeit"] is None and got["won"]["score1"] == 1.0, "a game won in the game is no forfeit")
write(v5, "odd", 5, "p/X", "p/Y", "refusal", winner=None, failed=1, forfeit_side=1)      # the forfeit decides, not winner_side
check(load_matches(v5, {5}) and next(m for m in load_matches(v5, {5}) if Path(m["path"]).stem == "odd")["score1"] == 0.0,
      "the forfeit decides the score")

v4 = Path(tempfile.mkdtemp())
write(v4, "cap", 4, "p/X", "p/Y", "cost_cap", failed=None)                  # version 4: the cap was shared
write(v4, "refuse", 4, "p/X", "p/Y", "refusal", failed=2)
write(v4, "forged", 4, "p/X", "p/Y", "refusal", winner=1, failed=2, forfeit_side=2)    # a forfeit claimed by an old trace
write(v4, "won", 4, "p/X", "p/Y", "exit", winner=2)
write(v4, "old", None, "p/X", "p/Y", "exit", winner=1)                     # version 1: never rated
got4 = {Path(m["path"]).stem for m in load_matches(v4)}
check(got4 == {"won"}, f"version 4 and before: only games that ended in the game are rated, as before ({sorted(got4)})")
mixed = Path(tempfile.mkdtemp())
for src in (v4, v5):
    for f in src.glob("*.jsonl"):
        (mixed / f"{src.name}-{f.name}").write_text(f.read_text())
skipped = []
in4 = load_matches(mixed, {4}, skipped)
check([Path(m["path"]).name for m in in4] == [f"{v4.name}-won.jsonl"] and len(skipped) == 4,
      f"rating version 4 leaves version 5 forfeits out of the pool, counted as another version ({len(skipped)})")
js = mixed / "r.json"
out = subprocess.run([sys.executable, str(REPO / "scripts/ratings.py"), str(v5), "--reps", "50", "--harness", "5", "--json", str(js)],
                     capture_output=True, text=True, cwd=REPO)
d = json.loads(js.read_text())
by = {r["model"]: r for r in d["ratings"]}
check(d["matches"] == 4 and d["forfeits"] == 3 and "3 of them forfeited" in out.stdout,
      f"scripts/ratings.py rates forfeits, and says how many ({d['matches']} matches, {d.get('forfeits')} forfeited)")
check(by["X"]["forfeited"] == 2 and by["Y"]["forfeited"] == 1 and by["X"]["lost"] == 3 and by["Y"]["won"] == 3,
      f"each model's forfeits count as its losses (X {by['X']['won']}-{by['X']['drawn']}-{by['X']['lost']}, forfeited {by['X']['forfeited']})")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
