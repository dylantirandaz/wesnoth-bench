"""Play a campaign and print the summary.

  python scripts/run.py --policy baseline --campaign Two_Brothers
  python scripts/run.py --policy greedy   --campaign Two_Brothers
  python scripts/run.py --policy claude   --campaign Two_Brothers --model claude-opus-5-5 --max-cost 30
  python scripts/run.py --policy openai   --campaign Two_Brothers --model qwen/qwen3.6-35b-a3b --max-cost 5

--policy openai talks to any OpenAI-compatible endpoint; the default is Prime Inference, using
$PRIME_API_KEY or the key `prime login` saved. Prices come from the endpoint's model listing.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import (RunConfig, run_campaign, run_baseline, ClaudePolicy, GreedyAttackPolicy,
                                 EndTurnPolicy, OpenAICompatPolicy, PRIME_INFERENCE_URL, prime_credentials,
                                 endpoint_prices)

ap = argparse.ArgumentParser()
ap.add_argument("--policy", choices=["claude", "openai", "baseline", "greedy", "endturn"], default="baseline")
ap.add_argument("--campaign", default="Two_Brothers")
ap.add_argument("--difficulty", type=int, default=1)
ap.add_argument("--scenario", default=None, help="start from this scenario id")
ap.add_argument("--seed", type=int, default=1, help="engine RNG seed; use the same seeds for every model")
ap.add_argument("--model", default="claude-opus-5-5")
ap.add_argument("--effort", default="medium", help="Claude effort, or reasoning_effort for --policy openai")
ap.add_argument("--base-url", default=PRIME_INFERENCE_URL, help="OpenAI-compatible endpoint for --policy openai")
ap.add_argument("--api-key-var", default="PRIME_API_KEY", help="env var holding the key for --base-url")
ap.add_argument("--segment", type=int, default=40, help="decisions between memory resets")
ap.add_argument("--max-decisions", type=int, default=3000)
ap.add_argument("--max-cost", type=float, default=30.0, help="USD cap for the whole run")
ap.add_argument("--out", default="runs")
ap.add_argument("--heldout", action="store_true", help="make the held-out add-on campaigns (heldout/campaigns) available")
ap.add_argument("--allow-fallback", action="store_true", help="let the API switch models on refusal (off for benchmark runs)")
a = ap.parse_args()

tag = a.policy if a.policy not in ("claude", "openai") else f"{a.model.replace('/', '_')}-{a.effort}"
cfg = RunConfig(campaign=a.campaign, difficulty=a.difficulty, scenario=a.scenario, seed=a.seed,
                segment=a.segment, max_decisions=a.max_decisions, max_cost_usd=a.max_cost,
                trace_path=Path(a.out) / a.campaign / f"{tag}-d{a.difficulty}-s{a.seed}.jsonl",
                addons_dir=str(Path(__file__).resolve().parent.parent / "heldout" / "campaigns") if a.heldout else None)
if a.policy == "baseline":
    s = run_baseline(cfg)
else:
    def openai_policy():
        import os
        if a.base_url.rstrip("/") == PRIME_INFERENCE_URL and a.api_key_var == "PRIME_API_KEY":
            key, headers = prime_credentials()
        else:
            key, headers = os.environ.get(a.api_key_var), {}
        if not key:
            sys.exit(f"no API key: set ${a.api_key_var} (or run `prime login` for Prime Inference)")
        p_in, p_out, p_cached = endpoint_prices(a.base_url, key, a.model, headers)
        if p_in is None:
            print(f"warning: no prices listed for {a.model}; --max-cost cannot apply, --max-decisions still does",
                  file=sys.stderr)
        return OpenAICompatPolicy(a.model, base_url=a.base_url, api_key=key, headers=headers,
                                  reasoning_effort=a.effort, price_in=p_in, price_out=p_out, price_cached=p_cached)
    policy = {"claude": lambda: ClaudePolicy(a.model, a.effort, allow_fallback=a.allow_fallback),
              "openai": openai_policy, "greedy": GreedyAttackPolicy, "endturn": EndTurnPolicy}[a.policy]()
    s = run_campaign(policy, cfg)
print(json.dumps(s, indent=1))
