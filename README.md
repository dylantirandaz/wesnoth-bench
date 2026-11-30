# Wesnoth Bench

*Epistemic status: the harness works and is heavily tested. Real-model results are a pilot of one campaign on one seed, so treat them as anecdotes until there are more seeds.*

Frontier models can now solve olympiad problems and still lose a war to a scripted AI that has never read a word of English. I wanted a benchmark that lives in that gap. It should be long, partially observed and graded by a game engine, with no model judging anything. A single decision should not be able to rescue a run.

Wesnoth Bench has models play full campaigns of [The Battle for Wesnoth](https://www.wesnoth.org/), a turn-based fantasy tactics game. A campaign is a chain of 4 to 25 battles. Whatever army survives one battle, with its experience and part of its gold, is the army you start the next one with. So a careless trade on turn 6 of battle 2 shows up as a missing veteran in battle 9. The model also forgets: its conversation is wiped every 40 decisions and at every new battle, and only the notes it writes to itself survive.

## Why I think this measures something

The capabilities I care about here are long-horizon planning, learning a new situation from little data, and updating on evidence. Most game benchmarks grade a single episode with a win flag. A campaign grades a sequence of episodes that share state, and that's closer to the shape of real agentic work.

The built-in game AI makes a useful foil. It fights well and never reads the objectives. In Two Brothers scenario 3 it killed the orc leader and everything nearby by turn 10. Then nothing died for 21 turns, because the win condition was "kill the sorcerer, take his key, walk your leader to the cell", and it never noticed. Reading and acting on stated goals is exactly where language models should beat it. If they don't, that's worth knowing.

## Things that would have silently ruined the results

Building the harness was mostly a hunt for ways a benchmark can lie to you. Each of these got through the obvious tests, and I only found them by playing the game:

- **The difficulty flag did nothing.** Upstream ignores `--campaign-difficulty` on the headless path, so every early run was on the default level.
- **Wins were scored as losses.** The engine's victory check only counts human sides as the player, and the agent's side is technically AI-controlled. Killing the last enemy leader counted as a defeat. Verified both ways on Dead Water scenario 12.
- **Seeds weren't seeds.** `--rng-seed` only calls `srand`. The enemy AI draws from a generator seeded by the OS, so the same seed gave a different game every run. Now the same seed replays the same trace.
- **The model attacked with a different weapon than it previewed.** Previews used one weapon-choice rule, attacks used the AI's aggression rule, and the human attack dialog uses a third.
- **Level-ups were random.** For AI sides the engine picks advancements by coin flip, so the model never chose its own.
- **Unit ids leaked enemy production.** The engine names units `Spearman-57` with one counter shared by every side, which tells you how many units the enemy built out of sight. Units now get per-side aliases.
- **The bridge invented enemies.** When a move fell short of its target, we said "an enemy came into view" even when the target was simply out of range. The first real model took it at its word and spent the game worrying about ambushes that weren't there.

There's a broader lesson in that list. Two of the bugs only showed up when I ran content I hadn't written, and one only when a real model played. Self-tests check the bugs you thought of.

## How it works

A small patch to Wesnoth 1.18.8 (`patches/`) adds a Lua function that talks to Python over two named pipes. The agent's side runs a one-stage AI that sends the visible state, waits for a command and executes it through the game's own action functions, so every rule is the engine's. Fog is respected. A hidden unit answers every query exactly like a unit that doesn't exist, and `tests/test_fairness.py` checks that against debug-only ground truth along with about fifty other things.

Each turn the model gets a text view: units, visible enemies, gold, villages, objectives, the story so far and a terrain map. It acts with tools (`move`, `attack`, `recruit`, `recall`, `end_turn`, plus queries for movement range, attack previews and unit details). Story choices and level-ups are put to the model as choices.

Scoring comes only from engine events: scenarios won, how far it got, turns used against the limit, units lost, veterans carried forward, and attack quality. That last one is the expected value of each attack the model made against the best attack the same unit had from the same hex, which the model never sees.

## Contamination

Mainline campaigns have walkthroughs online. So the scored set is five community campaigns from the official add-on server whose whole public history starts after mid-2026: no earlier upload, no older forum thread, no remake credits. That's 38 scenarios by 4 authors. `heldout/select_heldout.py` reproduces the selection from saved server listings, and `heldout/fetch.py` downloads the exact versions pinned by checksum. The content itself isn't committed.

One caveat I can't fully close: sending held-out text through any inference API means trusting that provider not to train on it.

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

## What I'm unsure about

- **Five held-out campaigns is thin.** The built-in AI clears one of them on the easiest level, which suggests scoring on normal or hard.
- **Text is not a screen.** Every model gets the same text map, but a human sees a picture, and spatial reasoning over ASCII hexes may be its own skill.
- **Some mainline campaigns open custom dialogs** (item pickups, special recruits) that the engine answers as it would for an AI. None of the held-out campaigns do.
- **Choices are answered in a side conversation** that sees recent story, the current state and the model's notes, but not its in-progress turn.

The engine patch is a derivative of Wesnoth and carries its license, GPL-2.0-or-later.
