# Wesnoth Bench

Frontier models can now solve olympiad problems and still lose a war to a scripted AI that has never read a word of English. I wanted a benchmark that lives in that gap. It should be long, partially observed and graded by a game engine, with no model judging anything. A single decision should not be able to rescue a run.

Wesnoth Bench has models play full campaigns of [The Battle for Wesnoth](https://www.wesnoth.org/), a turn-based fantasy tactics game. A campaign is a chain of 4 to 25 battles. Whatever army survives one battle, with its experience and part of its gold, is the army you start the next one with. So a careless trade on turn 6 of battle 2 shows up as a missing veteran in battle 9. The model also forgets: its conversation is wiped every 40 decisions and at every new battle, and only the notes it writes to itself survive.

The capabilities I care about here are long-horizon planning, learning a new situation from little data, and updating on evidence. Most game benchmarks grade a single episode with a win flag. A campaign grades a sequence of episodes that share state, and that's closer to the shape of real agentic work.

The built-in game AI makes a useful foil. It fights well and never reads the objectives. In Two Brothers scenario 3 it killed the orc leader and everything nearby by turn 10. Then nothing died for 21 turns, because the win condition was "kill the sorcerer, take his key, walk your leader to the cell", and it never noticed. Reading and acting on stated goals is exactly where language models should beat it. If they don't, that's worth knowing.

## How it works

A small patch to Wesnoth 1.18.8 (`patches/`) adds a Lua function that talks to Python over two named pipes. The agent's side runs a one-stage AI that sends the visible state, waits for a command and executes it through the game's own action functions, so every rule is the engine's. Fog is respected. A hidden unit answers every query exactly like a unit that doesn't exist, and `tests/test_fairness.py` checks that against debug-only ground truth along with about fifty other things.

Each turn the model gets a text view: units, visible enemies, gold, villages, objectives, the story so far and a terrain map. It acts with tools (`move`, `attack`, `recruit`, `recall`, `end_turn`, plus queries for movement range, attack previews and unit details). Story choices and level-ups are put to the model as choices.

Scoring comes only from engine events, and it tracks what Wesnoth players judge a run by: whether the campaign was finished and at what difficulty, how far it got, turns used against the limit, losses weighted by level (veterans and named or loyal units counted separately), gold and unit levels carried into each battle, the gold value killed against the gold value lost, and villages held. Luck is reported next to all of it, as damage dealt and taken against what the hit chances predicted, read from the engine's own Statistics screen numbers. Two diagnostics explain wins and losses: how often the model attacked at a bad time of day, and the terrain defense its units had when attacking and when attacked. Attack quality is the expected value of each attack against the best attack the same unit had from the same hex, which the model never sees. `scripts/replay.py` replays a recorded run through the engine and recomputes all of this, checking that every death and result matches.

## Contamination

Mainline campaigns have walkthroughs online. So the scored set is five community campaigns from the official add-on server whose whole public history starts after mid-2026: no earlier upload, no older forum thread, no remake credits. That's 38 scenarios by 4 authors. `heldout/select_heldout.py` reproduces the selection from saved server listings, and `heldout/fetch.py` downloads the exact versions pinned by checksum. The content itself isn't committed.

## Running it

```bash
bash scripts/setup.sh                      # build the patched engine (Ubuntu)
python heldout/fetch.py                    # held-out campaigns
python scripts/run.py --policy baseline --campaign Two_Brothers
python scripts/run.py --policy claude --model claude-opus-5-5 --campaign Two_Brothers --max-cost 30
python scripts/run.py --policy openai --model qwen/qwen3.6-35b-a3b --heldout --campaign Not_Born_to_Die
```

`--policy openai` works with any OpenAI-compatible endpoint. The default is [Prime Inference](https://docs.primeintellect.ai/), using `prime login` or `$PRIME_API_KEY`, with prices read from the endpoint so the dollar cap works.

`environments/wesnoth_bench_env` packages the same game as a [verifiers](https://github.com/PrimeIntellect-ai/verifiers) taskset. Its harness runs the exact loop above against verifiers' interception endpoint, so the rules match and every model call lands in the trace:

```bash
pip install -e . -e environments/wesnoth_bench_env
vf-run wesnoth-bench-env -m qwen/qwen3.6-35b-a3b --env.agent.harness.id wesnoth-bench-env --env.agent.runtime.type subprocess
```

## Results so far

The built-in AI on the easiest level, seed 1:

| Campaign | Built-in AI |
|---|---|
| Two Brothers | wins 2 of 4, then loses on time |
| The South Guard | loses scenario 1 on time |
| Heir to the Throne | loses scenario 1 when Delfador dies |
| Where The Waters Fell (held-out) | wins all 4 |
| Echoes of Parthyn (held-out) | wins 3 of 4 |
| Father and Sons (held-out) | loses scenario 1 on time |
| Not Born to Die (held-out) | loses scenario 1 |
| Blossom & Autumn Moon (held-out) | wanders an escape maze until the 100-turn cap |

Model pilot: see `runs/pilot/` (results below once the runs finish).

The engine patch is a derivative of Wesnoth and carries its license, GPL-2.0-or-later.
