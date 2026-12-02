"""The report's statistics: known values, synthetic data with a planted effect, and a fake trace store end to end."""
import json, random, statistics as st, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from wesnoth_bench.stats import (bootstrap, explained, luck_adjusted, paired, power_paired_binary, sign_test, summary,
                                 wilson)

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

lo, hi = wilson(5, 10)
check(abs(lo - 0.237) < 0.002 and abs(hi - 0.763) < 0.002, f"Wilson interval for 5 of 10 is 24%-76% ({lo:.3f}-{hi:.3f})")
check(wilson(0, 10)[0] == 0 and wilson(10, 10)[1] == 1, "Wilson stays inside [0, 1] at the edges")
check(abs(sign_test(0, 6) - 0.03125) < 1e-9 and sign_test(3, 3) == 1.0, "exact sign test: 6-0 gives p = 1/32")
check(power_paired_binary(0.30, 0.40) == 33, "power: a 30-point gap with 40% split outcomes needs 33 paired battles")
s = summary([1.0, 2.0, 3.0, 10.0])
check(s["worst"] == 1.0 and s["best"] == 10.0 and s["median"] == 2.5, "summary reports worst, best and median, not only the mean")

# A planted 15-point edge on 300 battles of varying difficulty: model A is better, both find hard battles hard.
rng = random.Random(7)
A, B = {}, {}
for i in range(300):
    hardness = rng.random()
    A[(i, 1, "keyed")] = int(rng.random() < 1.05 - hardness)
    B[(i, 1, "keyed")] = int(rng.random() < 0.90 - hardness)
res = paired(A, B)
true = st.fmean(A.values()) - st.fmean(B.values())
check(res["ci"][0] < true < res["ci"][1] and res["ci"][0] > 0, f"paired comparison finds the planted edge: {res['diff']:+.2f} ({res['ci'][0]:+.2f} to {res['ci'][1]:+.2f})")
check(res["p"] < 0.01 and res["a_only"] > res["b_only"], f"and the sign test agrees (p = {res['p']:.4f})")
diffs_unpaired = bootstrap(list(A.values()), seed=1), bootstrap(list(B.values()), seed=2)
width_unpaired = (diffs_unpaired[0][1] - diffs_unpaired[0][0]) + (diffs_unpaired[1][1] - diffs_unpaired[1][0])
check(res["ci"][1] - res["ci"][0] < width_unpaired, "pairing gives a tighter interval than comparing the two averages")

# Luck adjustment: outcomes partly driven by measured luck get much less noisy, with the same mean.
luck = [rng.gauss(0, 1) for _ in range(400)]
y = [0.5 + 0.3 * l + rng.gauss(0, 0.1) for l in luck]
adj = luck_adjusted(y, luck)
check(st.pstdev(adj) < 0.4 * st.pstdev(y) and abs(st.fmean(adj) - st.fmean(y)) < 1e-9,
      f"luck adjustment cuts the spread from {st.pstdev(y):.2f} to {st.pstdev(adj):.2f}, keeping the mean")
check(explained(y, luck) > 0.8, "and reports how much luck explained")

# The whole report on a fake store: two models, shared battles and seeds, one unfinished run left out.
store = Path(tempfile.mkdtemp())
def trace(model, scen, seed, won, lost, luck, cost, stop="scenario_limit"):
    f = store / "Two_Brothers" / scen / f"{model.replace('/', '_')}-high-first1-d1-s{seed}.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"type": "start", "campaign": "Two_Brothers", "difficulty": 1, "seed": seed, "dice": "keyed", "max_scenarios": 1,
             "start_scenario": scen, "policy": {"model": model, "reasoning_effort": "high"}},
            {"type": "scenario_start", "scenario": scen}]
    if stop:
        rows.append({"type": "summary", "stop_reason": stop, "scenarios_won": won, "scenarios_played": 1, "cost_usd": cost,
                     "turn_use": [[12, 20]], "metrics": {"units_lost": lost, "trade_ratio": 1.5, "luck_damage_dealt": luck,
                                                         "luck_damage_taken": 0.0, "gold_value_lost": lost * 15}})
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
for scen in ("01_Rooting_Out_a_Mage", "02_The_Chase", "03_Guarded_Castle"):
    for seed in (1, 2, 3):
        trace("x/alpha", scen, seed, 1, 3, 0.05, 2.0)
        trace("x/beta", scen, seed, int(seed == 1), 6, -0.05, 1.0)
trace("x/beta", "04_Return_to_the_Village", 1, 0, 0, 0, 0.5, stop="crashed")
out = store / "report.json"
p = subprocess.run([sys.executable, str(REPO / "scripts/bench_report.py"), str(store), "--json", str(out)],
                   capture_output=True, text=True, cwd=REPO)
rep = json.loads(out.read_text())
check(rep["finished"] == 18 and len(rep["unfinished"]) == 1, "the report counts 18 finished runs and leaves the crashed one out")
check(rep["battle"]["alpha high"]["win_rate"] == 1.0 and abs(rep["battle"]["beta high"]["win_rate"] - 1 / 3) < 1e-9,
      "per-model win rates")
c = rep["comparisons"][0]
check(c["pairs"] == 9 and c["a_only"] == 6 and c["b_only"] == 0, "the comparison pairs the 9 shared battle-and-seed runs")
check("alpha high" in p.stdout and "shared battles" in p.stdout, "and prints a readable report")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
