"""Battle track: a battle starts from its fixed default start, stops when that battle ends, is filed under its
scenario, and resumes exactly. No network, no cost."""
import json, subprocess, sys, tempfile, types
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from wesnoth_bench.agent import ClaudePolicy, RunConfig, run_campaign
from wesnoth_bench.replay import ResumePolicy, events

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)
B = types.SimpleNamespace

# 1. scripts/run.py files a battle under its scenario and stops when that battle is over.
out = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(REPO / "scripts/run.py"), "--policy", "greedy", "--campaign", "Two_Brothers",
                "--scenario", "02_The_Chase", "--max-scenarios", "1", "--seed", "4", "--out", str(out)],
               check=True, capture_output=True, cwd=REPO)
traces = list(out.rglob("*.jsonl"))
check(len(traces) == 1 and traces[0].parent.name == "02_The_Chase", f"the trace is filed under its scenario ({traces[0].relative_to(out) if traces else None})")
rows = [json.loads(l) for l in open(traces[0])]
start = next(r for r in rows if r["type"] == "start")
check(start.get("start_scenario") == "02_The_Chase" and start.get("max_scenarios") == 1 and start.get("dice") == "keyed",
      "the start row records the start scenario, the one-battle limit and keyed dice")
played = {r["scenario"] for r in rows if r["type"] == "scenario_start"}
check(played == {"02_The_Chase"} and rows[-1]["type"] == "summary", f"only that battle is played ({sorted(played)}, stop {rows[-1].get('stop_reason')})")

# 2. Two runs of the same battle and seed begin identically (the fixed start).
def opening(seed):
    o = Path(tempfile.mkdtemp())
    subprocess.run([sys.executable, str(REPO / "scripts/run.py"), "--policy", "endturn", "--campaign", "Two_Brothers",
                    "--scenario", "03_Guarded_Castle", "--max-scenarios", "1", "--seed", str(seed), "--out", str(o),
                    "--max-decisions", "1"], check=True, capture_output=True, cwd=REPO)
    r = [json.loads(l) for l in open(next(o.rglob("*.jsonl")))]
    return next(x for x in r if x["type"] == "scenario_start")
a, b = opening(1), opening(2)
check({k: a[k] for k in ("start_gold", "army_size")} == {k: b[k] for k in ("start_gold", "army_size")},
      f"every seed starts the battle with the same army and gold ({a['army_size']} units, {a['start_gold']} gold)")

# 3. A battle-track run that stops part way resumes exactly from its last memory reset.
def fake():
    n = [0]
    class Fake:
        def create(self, **kw):
            n[0] += 1
            usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            return B(content=[B(type="tool_use", id=f"t{n[0]}", name="end_turn", input={})], stop_reason="tool_use",
                     usage=usage, model=kw["model"])
    return ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake())))
base = dict(campaign="Two_Brothers", difficulty=1, seed=6, scenario="03_Guarded_Castle", max_scenarios=1, dice="keyed", segment=4)
t = Path(tempfile.mkdtemp()) / "t.jsonl"
run_campaign(fake(), RunConfig(**base, max_decisions=11, trace_path=t))
full = [json.loads(l) for l in open(t)]
partial = full[:next(i for i, r in enumerate(full) if r["type"] == "model" and r["decision"] == 6)]
pol = ResumePolicy(partial, fake())
t2 = Path(tempfile.mkdtemp()) / "t.jsonl"
st = next(r for r in partial if r["type"] == "start")
run_campaign(pol, RunConfig(campaign=st["campaign"], difficulty=st["difficulty"], seed=st["seed"], scenario=st["start_scenario"],
                            max_scenarios=st["max_scenarios"], dice=st["dice"], segment=4, max_decisions=9,
                            trace_path=t2, resume_rows=pol.prefix))
resumed = [json.loads(l) for l in open(t2)]
check(not any(r["type"] == "error" for r in resumed) and pol.reset_at == 4, f"a battle-track run resumes from its reset at decision {pol.reset_at}, replaying exactly")
check(events(resumed)[:len(events(pol.prefix))] == events(pol.prefix), "the replayed part matches the original")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
