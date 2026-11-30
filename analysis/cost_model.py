"""Cost of a winning campaign run, built from engine-measured scenario structure.

Measured per scenario (scenario_stats.py): turn limit, map + observation size.
Assumed (ranges, to be replaced by pilot measurements):
  turn_use     fraction of the turn limit a winning run uses
  army         average own units on the map during play
  batch        game actions per model reply
  out_tokens   output tokens per reply (thinking + tool calls)
"""
import json, sys
from pathlib import Path

PRICES = {  # $/M tokens: input, cache write (1.25x input), cache read, output
    "claude-opus-5-5":   (4.0, 5.0, 0.20, 20.0),
    "claude-sonnet-5-5": (2.0, 2.5, 0.10, 10.0),
    "claude-haiku-5-5":  (0.10, 0.125, 0.01, 0.50),
}
CHARS_PER_TOKEN = 3.3
SYSTEM_TOKENS = 900
SEGMENT = 40                   # decisions between memory resets
UNIT_LINE_CHARS = 230          # one unit in YOUR UNITS
TOOL_RESULT_TOKENS = 60        # per executed action

SCENARIOS = {
    "low":  dict(turn_use=0.6, army=6,  batch=6.0, out_tokens=400),
    "mid":  dict(turn_use=0.75, army=10, batch=4.0, out_tokens=800),
    "high": dict(turn_use=0.9, army=14, batch=2.5, out_tokens=1500),
}

def campaign_cost(stats, path, a, model):
    p_in, p_write, p_read, p_out = PRICES[model]
    total = dict(turns=0, replies=0, cost=0.0, in_tokens=0, out_tokens=0)
    for row in stats:
        if row["scenario"] not in path or "max_turns" not in row:
            continue
        turns = max(1, round(row["max_turns"] * a["turn_use"]))
        extra_units = max(0, a["army"] - row["units"])
        full_obs = (row["obs_chars_full"] + extra_units * UNIT_LINE_CHARS) / CHARS_PER_TOKEN
        light_obs = (row["obs_chars_no_map"] + extra_units * UNIT_LINE_CHARS) / CHARS_PER_TOKEN
        actions = 1.3 * a["army"] + 1                         # moves, attacks, a recruit or recall
        replies_per_turn = actions / a["batch"] + 1           # plus queries / end_turn
        replies = turns * replies_per_turn
        new_per_reply = (full_obs + (replies_per_turn - 1) * light_obs) / replies_per_turn \
            + a["batch"] * TOOL_RESULT_TOKENS
        chunk = new_per_reply + a["out_tokens"]               # what each reply adds to history
        mean_history = chunk * min(SEGMENT, replies) / 2      # average cached history within a segment
        cost_reply = (new_per_reply * p_write + (mean_history + SYSTEM_TOKENS) * p_read
                      + a["out_tokens"] * p_out) / 1e6
        total["turns"] += turns
        total["replies"] += replies
        total["cost"] += replies * cost_reply
        total["in_tokens"] += replies * (new_per_reply + mean_history + SYSTEM_TOKENS)
        total["out_tokens"] += replies * a["out_tokens"]
    return total

def upper_bound(stats, path, model, replies_per_turn=40, tokens_in=60000, tokens_out=2000):
    p_in, p_write, p_read, p_out = PRICES[model]
    turns = sum(r["max_turns"] for r in stats if r["scenario"] in path and "max_turns" in r)
    replies = turns * replies_per_turn
    return turns, replies * (tokens_in * p_read + 2500 * p_write + tokens_out * p_out) / 1e6

PATHS = {
    "Two_Brothers": ["01_Rooting_Out_a_Mage", "02_The_Chase", "03_Guarded_Castle", "04_Return_to_the_Village"],
    "Heir_To_The_Throne": ["01_The_Elves_Besieged", "02_Blackwater_Port", "03_The_Isle_of_Alduin",
        "04_The_Bay_of_Pearls", "05a_Muff_Malals_Peninsula", "06_The_Siege_of_Elensefar", "07_Crossroads",
        "08_The_Princess_of_Wesnoth", "09_The_Valley_of_Death", "10_Gryphon_Mountain", "11_The_Ford_of_Abez",
        "12_Northern_Winter", "13_The_Dwarven_Doors", "15_The_Lost_General", "16_Hasty_Alliance",
        "17_Sceptre_of_Fire", "18_A_Choice_Must_Be_Made", "19a_Snow_Plains", "20a_North_Elves",
        "21_Elven_Council", "22_Return_to_Wesnoth", "23_Test_of_the_Clans", "24_Battle_for_Wesnoth"],
}

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for camp, path in PATHS.items():
        stats = json.loads((here / f"stats_{camp}_d1.json").read_text())
        limit = sum(r["max_turns"] for r in stats if r["scenario"] in path and "max_turns" in r)
        print(f"\n{camp}: {len(path)} scenarios on one path, {limit} turns allowed in total")
        print(f"  {'case':<5} {'turns':>6} {'replies':>8} {'Opus 5.5':>10} {'Sonnet 5.5':>11} {'Haiku 5.5':>10}")
        for name, a in SCENARIOS.items():
            r = {m: campaign_cost(stats, path, a, m) for m in PRICES}
            o = r["claude-opus-5-5"]
            print(f"  {name:<5} {o['turns']:>6} {o['replies']:>8.0f} {o['cost']:>9.0f}$ "
                  f"{r['claude-sonnet-5-5']['cost']:>10.0f}$ {r['claude-haiku-5-5']['cost']:>9.1f}$")
        t, ub = upper_bound(stats, path, "claude-opus-5-5")
        print(f"  hard cap (40 replies every turn, every turn used, Opus 5.5): ~${ub:,.0f}")
