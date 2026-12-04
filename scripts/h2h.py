"""Play one head-to-head match between two models (or scripted players) on a multiplayer map.

  python scripts/h2h.py --a anthropic/claude-opus-5.5 --b openai/gpt-6 [--map multiplayer_Hamlets] [--seed 1]
                        [--seat 1] [--factions Loyalists,Northerners] [--turns 30] [--effort high] [--out runs]

--seat 1 puts A on side 1; --seat 2 swaps them. Play each pairing with both seats on the same seed: same map,
leaders and dice, so seat and faction advantages cancel. Use "greedy" or "endturn" as a model name for a
scripted player (free, for testing). Writes runs/matches/<map>/<A>-vs-<B>-s<seed>-seat<seat>.jsonl.
"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import (EndTurnPolicy, GreedyAttackPolicy, OpenAICompatPolicy, PRIME_INFERENCE_URL,
                                 endpoint_prices, prime_credentials)
from wesnoth_bench.h2h import MatchConfig, play_match


def policy(name: str, effort: str):
    if name == "greedy":
        return GreedyAttackPolicy()
    if name == "endturn":
        return EndTurnPolicy()
    key, headers = prime_credentials()
    if not key:
        sys.exit("no API key: set $PRIME_API_KEY or run `prime login`")
    p_in, p_out, p_cached = endpoint_prices(PRIME_INFERENCE_URL, key, name, headers)
    return OpenAICompatPolicy(name, base_url=PRIME_INFERENCE_URL, api_key=key, headers=headers, reasoning_effort=effort,
                              price_in=p_in, price_out=p_out, price_cached=p_cached)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--map", default="multiplayer_Hamlets")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seat", type=int, choices=[1, 2], default=1)
    ap.add_argument("--factions", default="Loyalists,Northerners", help="side 1's faction, side 2's faction")
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-cost", type=float, default=60.0, help="USD cap for both sides together")
    ap.add_argument("--vision", choices=["off", "add", "swap"], default="off")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    first, second = (a.a, a.b) if a.seat == 1 else (a.b, a.a)
    tag = lambda m: m.replace("/", "_")
    trace = Path(a.out) / "matches" / a.map / f"{tag(a.a)}-vs-{tag(a.b)}-s{a.seed}-seat{a.seat}.jsonl"
    if trace.exists():          # re-running a map and seed plays both seats; keep a seat that already finished
        text = trace.read_text().rstrip()
        last = text.rsplit("\n", 1)[-1]
        fixed = '"harness": ' in text[:4000]      # played with the current harness (see HARNESS_VERSION in agent.py)
        if fixed and '"type": "summary"' in last and json.loads(last).get("stop_reason") == "exit":
            print(f"{trace} already finished; skipped")
            return
    mc = MatchConfig(map=a.map, factions=tuple(a.factions.split(",")), seed=a.seed, turns=a.turns,
                     max_cost_usd=a.max_cost, vision=a.vision, trace_path=trace)
    s = play_match({1: policy(first, a.effort), 2: policy(second, a.effort)}, mc)
    print(json.dumps({k: s[k] for k in ("stop_reason", "winner_side", "draw", "turns_played")}), "->", trace)


if __name__ == "__main__":
    main()
