"""Perception probe: can a model read the map picture? Scores its answers against the game's own state.

  python scripts/vision_check.py [--campaign Northern_Rebirth] [--difficulty 1] [--seed 1] [--turns 0]
                                 [--model anthropic/claude-opus-5.5]

Starts a game, optionally ends a few turns so units spread out, draws the model's view, and asks the model
(Prime Inference) to list every unit with its hex and every owned village with its owner's colour. Run this
before reading anything into a vision ablation: a null result means little if the model cannot read the
picture. One request, about 2.5k image tokens.
"""
import argparse, base64, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import httpx
from wesnoth_bench.agent import PRIME_INFERENCE_URL, Run, RunConfig, advance_events, prime_credentials, send
from wesnoth_bench.env import WesnothEnv
from wesnoth_bench.vision import render_view, short_id, side_colour

COLOUR_NAMES = {"#e63b3b": "red", "#3f5bd6": "blue", "#62b664": "green", "#a24ac2": "purple", "#5a5a5a": "black",
                "#945027": "brown", "#ff7e00": "orange", "#e1e1e1": "white", "#30cbc0": "teal"}

ap = argparse.ArgumentParser()
ap.add_argument("--campaign", default="Northern_Rebirth")
ap.add_argument("--difficulty", type=int, default=1)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--turns", type=int, default=0, help="end this many turns first, so the armies move")
ap.add_argument("--model", default="anthropic/claude-opus-5.5")
ap.add_argument("--save", help="also save the picture here")
a = ap.parse_args()

env = WesnothEnv(campaign=a.campaign, difficulty=a.difficulty, seed=a.seed, dice="keyed")
run = Run(RunConfig(campaign=a.campaign, difficulty=a.difficulty, seed=a.seed, dice="keyed"), env)
try:
    run.msg = env.start(); advance_events(run)
    for _ in range(a.turns):
        send(run, {"cmd": "end_turn"})
    st, info = run.msg.state, run.map_info
    jpeg = render_view(st, info)
finally:
    env.close()
if a.save:
    Path(a.save).write_bytes(jpeg)

truth_units = {u["id"]: (u["x"], u["y"]) for u in st["units"] + st.get("allies", []) + st["enemies"]}
truth_villages = {(v["x"], v["y"]): COLOUR_NAMES[side_colour(v["owner"])] for v in st.get("villages", []) if v.get("owner", 0) > 0}
question = ("This is a Wesnoth hex map. List every labelled unit with its label (e.g. \"#22\" or a name) and its x,y hex, then every village that has a coloured "
            "border or flag, with its x,y and colour. Answer only with JSON: "
            '{"units":[{"id":"..","x":0,"y":0}],"villages":[{"x":0,"y":0,"colour":".."}]}')
key, headers = prime_credentials()
r = httpx.post(PRIME_INFERENCE_URL + "/chat/completions", timeout=240, headers={"Authorization": f"Bearer {key}", **headers},
               json={"model": a.model, "max_tokens": 2000, "messages": [{"role": "user", "content": [
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
                   {"type": "text", "text": question}]}]})
r.raise_for_status()
j = r.json()
ans = json.loads(re.search(r"\{.*\}", j["choices"][0]["message"]["content"], re.S).group(0))
read_units = {str(u["id"]).strip(): (u["x"], u["y"]) for u in ans.get("units", [])}
truth_units = {short_id(i): xy for i, xy in truth_units.items()}      # units are labelled by number or name
read_villages = {(v["x"], v["y"]): str(v.get("colour", "")).lower() for v in ans.get("villages", [])}
unit_hits = sum(read_units.get(i) == xy for i, xy in truth_units.items())
village_hits = sum(c in read_villages.get(xy, "") for xy, c in truth_villages.items())
invented = len(set(read_units) - set(truth_units)) + len(set(read_villages) - set(truth_villages))
print(f"{a.model} on {a.campaign} seed {a.seed}, turn {st['turn']}:")
print(f"  units at the right hex: {unit_hits}/{len(truth_units)}")
print(f"  owned villages with the right colour: {village_hits}/{len(truth_villages)}")
print(f"  invented (not on the map): {invented}")
for i, xy in truth_units.items():
    if read_units.get(i) != xy:
        print(f"    {i}: at {xy}, read as {read_units.get(i)}")
print(f"  cost ${(j.get('usage') or {}).get('cost', 0):.3f}")
