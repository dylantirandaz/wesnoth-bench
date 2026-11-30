# Wesnoth Bench (prototype)

An agent benchmark on The Battle for Wesnoth (GPL-2+). The agent plays full campaigns as the player's side. Surviving units, their experience, and part of the gold carry from scenario to scenario, so choices made early decide whether later scenarios can be won.

## Layout

```
patches/wesnoth-1.18.8-bench.patch   engine patch (C++ plus Lua and config); applies to tag 1.18.8
scripts/setup.sh                     installs build dependencies, clones 1.18.8, applies the patch, builds
scripts/run.py                       plays a campaign with a policy and prints the summary
wesnoth_bench/env.py                 starts headless Wesnoth and talks to it over two fifos
wesnoth_bench/render.py              the text view an agent reads
wesnoth_bench/agent.py               game loop, scoring, Claude policy, scripted policies, baseline runner
tests/test_fake_claude.py            drives the Claude policy against a fake API (no network, no cost)
```

## Build and run

```bash
scripts/setup.sh
python scripts/run.py --policy baseline --campaign Two_Brothers
python scripts/run.py --policy claude --campaign Two_Brothers --model claude-opus-5-5 --max-cost 30
python tests/test_fake_claude.py
```

## The engine patch

About 635 lines over 8 files:

- **`wesnoth.agent_exchange(json)`**, a new Lua function. It writes one line to the fifo named in `WESNOTH_AGENT_OUT` and blocks until one line arrives on `WESNOTH_AGENT_IN`. Without those variables it does nothing, so the patched game plays normally.
- **Headless campaigns.** `--nogui` now works with `--campaign` and `--load`. Story screens are skipped, and the process exits when the campaign or loaded game ends instead of sitting at a menu nobody can see.
- **`data/lua/wesnoth_bench.lua`**, loaded for every scenario. At scenario start it hands every human side to the agent and reports scenario starts (army and gold), unit deaths, and results to the harness.
- **`data/ai/lua/wesnoth_bench_stage.lua`**, the agent side's only AI stage. Each turn it sends the visible state, runs one command, and repeats until `end_turn`. It uses the game's own action functions, so every move, attack, recruit and recall follows the normal rules.

Fog and shroud are respected: the agent sees what a human player of that side would see.

## What the agent gets

**Each turn, a text view:**
- scenario, turn and turn limit, time of day
- gold, villages
- objectives, taken from the scenario's own text
- its units with stats, attacks, traits and terrain defense
- enemies and allies in sight
- recruit options with costs, and the recall list
- a terrain map with unit markers

The full view is about 6,600 characters with the map. The map is sent once per turn.

**Tools:**
- `move`, `attack`, `recruit`, `recall`, `end_turn`
- `reach`: hexes a unit can reach, with terrain defense
- `enemy_reach`: where a visible enemy could move
- `preview_attack`: the game's own attack prediction, the same one a human sees
- `unit_info`: full unit details
- `update_notes`

When a scenario asks the player to choose, the model gets a `choose_option` call.

Several actions can go in one reply. They run in order and stop at the first failure.

**Memory:** the conversation resets every 40 decisions and at every new scenario. Only the agent's own notes carry over.

**Safety valves:**
- at most 15 actions per reply
- at most 40 replies per turn, after which the harness ends the turn
- a dollar cap per run

## Sandboxing and fairness

**What the model can touch.** The model has no code execution, no files and no network. It can only call the tools listed above. The harness builds every engine command from the tool's own fields, takes only plain values, and always sets the command name itself. A model cannot reach anything else by adding fields such as `cmd`; this is tested. The engine runs game logic in Wesnoth's own Lua sandbox, which has no file or OS access. Test-only commands work only when the operator sets `WESNOTH_BENCH_DEBUG`, and scored runs never set it.

**What the model can see.** The same as a human player of its side, and no more:
- Units under fog, or hidden by abilities such as ambush or nightstalk, are left out of the state.
- Attacks, attack previews, `unit_info` and `enemy_reach` only accept visible units. Asking about a hidden unit gives exactly the same answer as asking about one that does not exist (tested).
- Enemy ownership of fogged villages shows as unknown, because the game does not draw those flags for humans either (`display.cpp`).
- Refused actions return coarse messages, so error text cannot be used to probe for hidden units.

**What the model gets that a human gets.**
- the scenario intro story and in-game dialogue, under WHAT HAPPENED
- the scenario's objectives text
- the game's choices: when a scenario asks the player to choose, the model picks, rather than the harness picking a default
- income and upkeep, the current and next time of day
- reachable hexes with terrain defense, and enemy movement ranges
- the game's own attack prediction
- full unit details: abilities and weapon specials with the game's descriptions, resistances, defense and movement cost per terrain

**Same conditions for every model.**
- same system prompt, observation format, tools and caps
- same engine seeds (`--seed`, default 1)
- effort is set explicitly and recorded
- the API's server-side model fallback is off, so a refusal cannot hand part of the game to a different model; `--allow-fallback` turns it on for non-benchmark use
- the summary records `replies_by_other_model`, `forced_end_turns` and `choices`
- no saving or reloading, for every model, ironman style

**Tests.** `tests/test_fairness.py` checks all of the above against ground truth from debug-only commands. It covers hidden units in a fogged scenario, fogged villages, command injection, story and dialogue delivery, and choices taking effect. It passes.

**Known gaps.**
- *Pretraining contamination.* Mainline campaigns have walkthroughs online, so a model may know a scenario's tricks. Unseen add-on campaigns would address this; not done yet.
- *Move edge case.* "Interrupted by a revealed enemy" is reported differently from other refusals, as the game shows humans. I have not verified that the engine's move action plans routes with only the side's own knowledge.
- *Choices are answered in a short side conversation.* The model sees recent story text, the current state and its notes, but not its in-progress conversation for that turn.
- *Intro story conditions.* `[show_if]` conditions on intro story pages are not evaluated, so a conditional page can appear.
- *Text instead of a picture.* The view is a text map, not the game screen. It is identical for every model, but only approximately what a human sees.
- *Missing human views.* The enemy gold/status table is not shown.
- *Future coding track.* An agent writing Lua AIs would execute model code, which would need a real sandbox such as a locked-down container. Not built.

## Scoring

All of it comes from engine messages, so no model judges anything.

- **Campaign progress:** scenarios won, furthest scenario reached, turns used against the turn limit.
- **Army stewardship:** own units lost, veterans (level 2 and up) brought into each scenario, gold carried into each scenario.
- **Attack quality:** for every attack the engine simulates the unit's other options from the same hex. It records the expected gold-value swing (enemy value destroyed minus own value lost) of the chosen attack against the best one. The agent never sees these numbers.

## Baselines

`--policy baseline` gives the agent's side to Wesnoth's own default AI (RCA). That gives a zero-cost reference with no human players, and a full campaign runs in seconds. Results at difficulty 1:

| Campaign | Built-in AI result |
|---|---|
| Two Brothers | wins scenario 1 (losing 11 to 13 units), then loses scenario 2 on turn 1 to 3 |
| The South Guard | loses scenario 1 on turn 11 of 20 |
| Heir to the Throne | loses scenario 1 on turn 6 of 14 |

The built-in AI is built for open multiplayer battles. Campaign scenarios have specific goals: escape, hold out, protect a unit, or kill one named enemy. The generic AI ignores those, so it sets a low floor. Reading and acting on the objectives is part of what the benchmark measures.

## Status

Working and tested:
- headless campaigns
- the agent bridge
- carryover between scenarios (checked with a test-only shortcut, enabled by `WESNOTH_BENCH_DEBUG`)
- the baseline runner
- attack scoring
- the Claude policy against a fake API

Not done:
- no real model has played yet
- branch experiments from save files
- unseen add-on campaigns for testing how fast an agent learns new scenarios
