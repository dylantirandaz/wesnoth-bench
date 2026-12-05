"""Benchmark report from a trace store: per-model results with intervals and worst cases, paired model
comparisons on shared battles, luck adjustment, and how many battles a comparison needs.

  python scripts/bench_report.py STORE_DIR [--json OUT.json]

Battle track (one battle from its fixed start, many seeds) is the main table. Runs that have not finished
(stopped by the job clock or API trouble, still resumable) are counted but left out of the statistics.
"""
import argparse, itertools, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.results import load_store
from list_runs import difficulty_name
from wesnoth_bench.stats import (explained, luck_adjusted, paired, power_paired_binary, power_paired_mean, summary,
                                 wilson)


def pct(x):
    return f"{100 * x:.0f}%"


def battle_section(runs, out):
    by_arm = defaultdict(list)
    for r in runs:
        by_arm[r.arm].append(r)
    print("\nBATTLE TRACK (each battle from its fixed start)")
    print(f"  {'model':<34} {'battles':>7} {'won':>14} {'luck-adj.':>9} {'turns used':>10} {'lost':>5} {'$/battle':>8}  worst battle")
    arms = {}
    for arm, rs in sorted(by_arm.items()):
        wins = [r.won for r in rs]
        k, n = sum(wins), len(wins)
        lo, hi = wilson(k, n)
        adj = st.fmean(luck_adjusted(wins, [r.luck for r in rs]))
        turns = [r.turns_frac for r in rs if r.turns_frac is not None]
        lost = [r.units_lost for r in rs if r.units_lost is not None]
        per_item = defaultdict(list)
        for r in rs:
            per_item[r.item].append(r.won)
        worst_item, worst_rate = min(((i, st.fmean(w)) for i, w in per_item.items()), key=lambda t: t[1])
        cost = st.fmean(r.cost for r in rs)
        print(f"  {arm:<34} {n:>7} {pct(k / n):>4} ({pct(lo)}-{pct(hi)}) {pct(adj):>9} "
              f"{(pct(st.fmean(turns)) if turns else '-'):>10} {(f'{st.fmean(lost):.1f}' if lost else '-'):>5} {cost:>8.2f}  "
              f"{worst_item.split('/')[1]} {pct(worst_rate)}")
        arms[arm] = {"track": "battle", "battles": n, "won": k, "win_rate": k / n, "ci": [lo, hi], "luck_adjusted": adj,
                     "turns_used": st.fmean(turns) if turns else None, "units_lost": summary(lost),
                     "cost_per_battle": cost, "cost_total": sum(r.cost for r in rs),
                     "worst_battle": {"item": worst_item, "win_rate": worst_rate},
                     "per_battle": {i: {"won": sum(w), "played": len(w)} for i, w in sorted(per_item.items())}}
    out["battle"] = arms

    # Luck: how much of the outcome the dice explain, pooled over runs.
    luck = [r.luck for r in runs]
    r2w = explained([r.won for r in runs], luck)
    lost_pairs = [(r.units_lost, r.luck) for r in runs if r.units_lost is not None]
    r2l = explained([a for a, _ in lost_pairs], [b for _, b in lost_pairs]) if lost_pairs else None
    if r2w is not None or r2l is not None:
        print(f"  dice luck explains {pct(r2w) if r2w is not None else '-'} of the variance in wins, "
              f"{pct(r2l) if r2l is not None else '-'} in units lost")
    out["luck_explains"] = {"won": r2w, "units_lost": r2l}

    # Paired comparisons on battles both models played with the same seed and dice.
    comps = []
    for a, b in itertools.combinations(sorted(by_arm), 2):
        wa = {r.pair_key: r.won for r in by_arm[a]}
        wb = {r.pair_key: r.won for r in by_arm[b]}
        res = paired(wa, wb)
        if res["pairs"] < 3:
            continue
        la = dict(zip([r.pair_key for r in by_arm[a]], luck_adjusted([r.won for r in by_arm[a]], [r.luck for r in by_arm[a]])))
        lb = dict(zip([r.pair_key for r in by_arm[b]], luck_adjusted([r.won for r in by_arm[b]], [r.luck for r in by_arm[b]])))
        adj = paired(la, lb)
        disc = (res["a_only"] + res["b_only"]) / res["pairs"]
        need = power_paired_binary(0.10, max(disc, 0.12))
        print(f"\n  {a}  vs  {b}: {res['pairs']} shared battles")
        print(f"    win rate difference {res['diff']:+.0%} (95% interval {res['ci'][0]:+.0%} to {res['ci'][1]:+.0%}); "
              f"won only by the first {res['a_only']}, only by the second {res['b_only']}, sign test p = {res['p']:.3f}")
        print(f"    luck-adjusted difference {adj['diff']:+.0%} ({adj['ci'][0]:+.0%} to {adj['ci'][1]:+.0%})"
              + (f"; paired correlation {res['correlation']:.2f}" if "correlation" in res else ""))
        print(f"    to detect a 10-point gap at this rate of split outcomes ({pct(disc)}): about {need} shared battles")
        comps.append({"a": a, "b": b, **res, "luck_adjusted": adj, "battles_for_10pt": need})
    out["comparisons"] = comps


def campaign_section(runs, out):
    groups = defaultdict(list)          # results are only comparable within one campaign and difficulty
    for r in runs:
        groups[(r.campaign, r.difficulty, r.arm)].append(r)
    print("\nCAMPAIGN TRACK (whole campaigns)")
    arms = defaultdict(list)
    for (camp, diff, arm), rs in sorted(groups.items()):
        won = [r.scenarios_won for r in rs]
        print(f"  {camp.replace('_', ' ')} d{diff}, {arm}: {len(rs)} run(s), battles won mean {st.fmean(won):.1f} "
              f"(worst {min(won)}, best {max(won)}), completed {sum(r.won for r in rs)}, ${st.fmean(r.cost for r in rs):.2f} per run")
        arms[arm] += [{"campaign": r.campaign, "difficulty": r.difficulty,
                       "difficulty_name": difficulty_name(r.campaign, r.difficulty), "seed": r.seed, "battles_won": r.scenarios_won,
                       "battles_played": r.scenarios_played, "completed": bool(r.won), "cost": r.cost} for r in rs]
    out["campaign"] = {arm: {"track": "campaign", "runs": rs} for arm, rs in arms.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--json")
    a = ap.parse_args()
    recs = load_store(a.store)
    done = [r for r in recs if r.finished]
    pending = [r for r in recs if not r.finished]
    print(f"{len(done)} finished runs, {len(pending)} unfinished (left out: {', '.join(sorted({r.stop or 'running' for r in pending})) or 'none'})")
    out = {"finished": len(done), "unfinished": [{"path": r.path, "stop": r.stop} for r in pending]}
    battles = [r for r in done if r.track == "battle"]
    campaigns = [r for r in done if r.track == "campaign"]
    if battles:
        battle_section(battles, out)
    if campaigns:
        campaign_section(campaigns, out)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
