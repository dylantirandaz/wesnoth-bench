"""Play one head-to-head match between two models (or scripted players) on a multiplayer map.

  python scripts/h2h.py --a anthropic/claude-opus-5.5 --b openai/gpt-6 [--map multiplayer_Hamlets] [--seed 1]
                        [--seat 1] [--factions Loyalists,Northerners|random] [--turns 30] [--effort high]
                        [--out runs] [--dir matches]

--seat 1 puts A on side 1; --seat 2 swaps them. Play each pairing with both seats on the same seed: same map,
leaders and dice, so seat and faction advantages cancel. Use "greedy" or "endturn" as a model name for a
scripted player (free, for testing). Writes runs/<dir>/<map>/<A>-vs-<B>-s<seed>-seat<seat>.jsonl; give each
set of games its own --dir (a pilot, a canonical run), since ratings.py rates everything under the folder it is given.

--factions random draws both factions from the map and seed alone (mirrors allowed), so every pairing that plays
a map and seed meets the same matchup. --factions schedule:FILE takes them from a fixed schedule such as
suites/h2h-canonical-v4.json (its entry for this map and seed).
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import (EndTurnPolicy, GreedyAttackPolicy, OpenAICompatPolicy, PRIME_INFERENCE_URL,
                                 endpoint_prices, prime_credentials)
from wesnoth_bench.agent import HARNESS_VERSION
from wesnoth_bench.h2h import FACTIONS, MatchConfig, play_match


def finished(summary: dict | None) -> bool:
    """A game with a result: it ended in the game, or a side forfeited it (harness 5 on). A game stopped by an API or
    harness failure is played again; a forfeited one never is, or the side that forfeited would get another try."""
    return bool(summary) and (summary.get("stop_reason") == "exit" or summary.get("forfeit_side") is not None)


def random_factions(map_id: str, seed: int) -> tuple[str, str]:
    h = hashlib.sha256(f"{map_id}:{seed}".encode()).digest()
    return FACTIONS[h[0] % len(FACTIONS)], FACTIONS[h[1] % len(FACTIONS)]


def scheduled_factions(path: str, map_id: str, seed: int) -> tuple[str, str]:
    games = json.loads(Path(path).read_text())["games"]
    hit = next((g for g in games if g["map"] == map_id and g["seed"] == seed), None)
    if hit is None:
        sys.exit(f"{path} has no game for {map_id} seed {seed}")
    return tuple(hit["factions"])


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
    ap.add_argument("--factions", default="Loyalists,Northerners", help="side 1's faction, side 2's faction, or random")
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-cost", type=float, default=30.0,
                    help="USD cap for each side on its own; a side that passes it loses the game")
    ap.add_argument("--vision", choices=["off", "add", "swap"], default="off")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--dir", default="matches", help="folder under --out for this set of games")
    a = ap.parse_args()
    first, second = (a.a, a.b) if a.seat == 1 else (a.b, a.a)
    tag = lambda m: m.replace("/", "_")
    trace = Path(a.out) / a.dir / a.map / f"{tag(a.a)}-vs-{tag(a.b)}-s{a.seed}-seat{a.seat}.jsonl"
    if trace.exists():          # re-running a map and seed plays both seats; keep a seat that already finished
        rows = [json.loads(l) for l in trace.read_text().splitlines() if l.strip()]
        start = next((r for r in rows if r.get("type") == "start"), {})
        if start.get("harness") != HARNESS_VERSION:
            sys.exit(f"{trace} holds a game from harness version {start.get('harness')}; "
                     f"not overwriting it (use another --dir or seed)")
        if rows and rows[-1].get("type") == "summary" and finished(rows[-1]):
            print(f"{trace} already finished; skipped")
            return
    if a.factions == "random":
        factions = random_factions(a.map, a.seed)
    elif a.factions.startswith("schedule:"):
        factions = scheduled_factions(a.factions.split(":", 1)[1], a.map, a.seed)
    else:
        factions = tuple(a.factions.split(","))
    mc = MatchConfig(map=a.map, factions=factions, seed=a.seed, turns=a.turns,
                     max_cost_usd_per_side=a.max_cost, vision=a.vision, trace_path=trace)
    s = play_match({1: policy(first, a.effort), 2: policy(second, a.effort)}, mc)
    print(json.dumps({k: s.get(k) for k in ("stop_reason", "winner_side", "draw", "forfeit_side", "turns_played")}), "->", trace)


if __name__ == "__main__":
    main()
