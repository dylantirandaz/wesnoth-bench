"""Play a campaign and print the summary.

  python scripts/run.py --policy baseline --campaign Two_Brothers
  python scripts/run.py --policy greedy   --campaign Two_Brothers
  python scripts/run.py --policy claude   --campaign Two_Brothers --model claude-opus-5-5 --max-cost 30
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import (RunConfig, run_campaign, run_baseline, ClaudePolicy, GreedyAttackPolicy,
                                 EndTurnPolicy)

ap = argparse.ArgumentParser()
ap.add_argument("--policy", choices=["claude", "baseline", "greedy", "endturn"], default="baseline")
ap.add_argument("--campaign", default="Two_Brothers")
ap.add_argument("--difficulty", type=int, default=1)
ap.add_argument("--scenario", default=None, help="start from this scenario id")
ap.add_argument("--seed", type=int, default=1, help="engine RNG seed; use the same seeds for every model")
ap.add_argument("--model", default="claude-opus-5-5")
ap.add_argument("--effort", default="medium")
ap.add_argument("--segment", type=int, default=40, help="decisions between memory resets")
ap.add_argument("--max-decisions", type=int, default=3000)
ap.add_argument("--max-cost", type=float, default=30.0, help="USD cap for the whole run")
ap.add_argument("--out", default="runs")
ap.add_argument("--heldout", action="store_true", help="make the held-out add-on campaigns (heldout/campaigns) available")
ap.add_argument("--allow-fallback", action="store_true", help="let the API switch models on refusal (off for benchmark runs)")
a = ap.parse_args()

tag = a.policy if a.policy != "claude" else f"{a.model}-{a.effort}"
cfg = RunConfig(campaign=a.campaign, difficulty=a.difficulty, scenario=a.scenario, seed=a.seed,
                segment=a.segment, max_decisions=a.max_decisions, max_cost_usd=a.max_cost,
                trace_path=Path(a.out) / a.campaign / f"{tag}-d{a.difficulty}-s{a.seed}.jsonl",
                addons_dir=str(Path(__file__).resolve().parent.parent / "heldout" / "campaigns") if a.heldout else None)
if a.policy == "baseline":
    s = run_baseline(cfg)
else:
    policy = {"claude": lambda: ClaudePolicy(a.model, a.effort, allow_fallback=a.allow_fallback), "greedy": GreedyAttackPolicy,
              "endturn": EndTurnPolicy}[a.policy]()
    s = run_campaign(policy, cfg)
print(json.dumps(s, indent=1))
