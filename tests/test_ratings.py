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
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
