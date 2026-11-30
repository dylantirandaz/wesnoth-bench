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

About 1,370 added lines over 15 files:

- **`wesnoth.agent_exchange(json)`**, a new Lua function. It writes one line to the fifo named in `WESNOTH_AGENT_OUT` and blocks until one line arrives on `WESNOTH_AGENT_IN`. Without those variables it does nothing, so the patched game plays normally.
- **Headless campaigns.** `--nogui` now works with `--campaign` and `--load`. Story screens are skipped, and the process exits when the campaign or loaded game ends instead of sitting at a menu nobody can see.
- **`data/lua/wesnoth_bench.lua`**, loaded for every scenario. At scenario start it hands every human side to the agent and reports scenario starts (army and gold), unit deaths, and results to the harness.
- **`data/ai/lua/wesnoth_bench_stage.lua`**, the agent side's only AI stage. Each turn it sends the visible state, runs one command, and repeats until `end_turn`. It uses the game's own action functions, so every move, attack, recruit and recall follows the normal rules.
- **Fixes so the run is the one asked for.** `--campaign-difficulty` is honored on the headless path (upstream ignored it there, so every earlier run played on the default level), and a level the campaign lacks is an error. `WESNOTH_BENCH_SEED` seeds the engine's other random sources, so a seed replays the same game. Upstream `--rng-seed` only calls `srand`. The engine's default generator seeded itself from the OS (`random.cpp`), and the built-in AI plans its turns with that generator, so before this fix the enemy AI played differently every run whatever the seed (tested: identical traces on repeat, different with another seed).
- **Run isolation.** Each run gets its own preferences and cache folders. Shared ones let concurrent runs with different add-on sets read each other's cached game data.
- **Human-equivalent behavior.** The agent's moves stop when an enemy comes into view, as a human's do (the AI move action normally keeps going). `wesnoth.agent_dialog_weapon` returns the weapon the attack dialog preselects for a human, using the same rule as `mouse_events.cpp`. Story screens and map labels are captured in C++ for the harness to show.
- **The agent's side counts as the player.** The engine hands the agent's side to its AI controller, and its victory check only treats *human* sides as the player. Without the fix, killing the last enemy leader in an ordinary scenario scored as a defeat, and a scenario with `victory_when_enemies_defeated=no` was lost the moment no enemy leader was left. Checked both ways on Dead Water scenario 12: defeat without the fix, victory with it.
- **Level-up choices go to the agent.** For AI sides the engine picks advancements at random. The hook asks the agent first (with each option's stats) and leaves the unit only the chosen advancement.
- **Turn cap for scenarios with no turn limit.** After turn 100 the run stops and is recorded as `turn_cap`. It is not set as the game's own turn limit, because that would pay early-finish bonus gold the campaign never pays. The model sees the cap in its view and in the system prompt.

Fog and shroud are respected: the agent sees what a human player of that side would see.

## What the agent gets

**Each turn, a text view:**
- scenario, turn and turn limit, time of day
- gold, villages
- objectives, taken from the scenario's own text
- its units with names, stats, attacks, traits, alignment, terrain defense and the local time-of-day bonus
- enemies and allies in sight
- recruit options with costs, and the recall list
- everything the game showed since the last look: story pages, dialogue, choices made, and one line per attack on other sides' turns
- the status table (SIDES) with what the game shows a human, map labels, items on the map, and the scenario's menu items
- the difficulty level
- a terrain map with unit markers

The full view averages about 8,400 characters (Two Brothers) to 9,700 (Heir to the Throne) with the map, and about 4,200 to 4,600 without it. The map is sent once per turn.

**Tools:**
- `move`, `attack`, `recruit`, `recall`, `use_menu_item`, `end_turn`
- `reach`: hexes a unit can reach, with terrain defense
- `enemy_reach`: where a visible enemy could move
- `preview_attack`: the game's own attack prediction, the same one a human sees
- `unit_info`: full unit details
- `update_notes`

When a scenario asks the player to choose, the model gets a `choose_option` call.

Several actions can go in one reply. They run in order and stop at the first failure, or when the turn or scenario ends.

**Memory:** the conversation resets every 40 decisions and at every new scenario. Only the agent's own notes carry over. When a scenario ends in a reply, the model sees how it ended and the closing text, and gets one call to save notes before the reset.

**Safety valves:**
- at most 15 actions and 25 queries per reply
- at most 40 replies per turn, after which the harness ends the turn and says so in the next view
- a dollar cap per run

## Held-out campaigns (contamination)

Mainline campaigns have walkthroughs online, so a model may already know them. The held-out set is community add-on campaigns from the official add-on server with **no public trace before the models' training cutoff**. I didn't design them, so the designer-bias concern doesn't apply.

**Selection** (`heldout/select_heldout.py`, reproducible from the saved server listings in `heldout/addons_*.json`), for cutoff 2026-07-01:
1. the campaign was last uploaded to the 1.18 server after the cutoff;
2. no add-on with the same name or title exists on any older server (1.8 through 1.17);
3. if it has a forum thread, the thread clearly started after the cutoff. Forum topic ids grow over time, and single-upload add-ons date their own threads, which bounds the ids on both sides of the cutoff. A thread in the uncertain gap counts as old;
4. it is not credited as a remake, port or "classic" version, and it is playable in English. The six hand exclusions are listed in the script with reasons. Two of them, *The Fellowship of the Clay* (2013) and *The Cost of Living* (Wesnoth 1.8), looked new but were caught on the older servers.

| Campaign | id | Author | Version | Scenarios (files) |
|---|---|---|---|---|
| Father and Sons | `Afatsumun_Yolu` | mcanliman | 1.0.8 | 13 |
| Where The Waters Fell | `Where_the_Waters_Fell` | Densau | 1.1.0 | 4 |
| Not Born to Die | `Not_Born_to_Die` | Zhexuan | 1.2.3 | 3 |
| Blossom & Autumn Moon | `Blossom_Autumn_Moon` | Zhexuan | 1.0.0 | 6 |
| Echoes of Parthyn | `The_Forgotten_Frontier` | Kapsulz | 0.0.2 (early version) | 12 |

About 38 scenarios from 4 authors. The cutoff fits models trained through mid-2026. For a model with later training data, rerun the script with its cutoff; the set will shrink or change.

**Fetching.** `python heldout/fetch.py` downloads the exact versions pinned by SHA-256 in `heldout/manifest.json` and unpacks them into `heldout/campaigns/` with path checks. The content isn't committed. To play: `python scripts/run.py --policy claude --heldout --campaign Afatsumun_Yolu`.

**Code review.** Three campaigns embed Lua: terrain flooding in Where The Waters Fell, recall ordering in Echoes of Parthyn, image settings in Blossom & Autumn Moon. A static scan found no file, OS or loader calls and nothing that touches the harness bridge. The code runs inside Wesnoth's Lua sandbox.

**Status.** All five load headless, reach the agent's first decision with units and objectives, and play to a result (tested). Built-in AI at difficulty 1, seed 1:

| Campaign | Built-in AI result |
|---|---|
| Where The Waters Fell | wins all 4 scenarios (137 units lost) |
| Echoes of Parthyn | wins scenarios 1 to 3, loses 4 on turn 15 of 22 |
| Father and Sons | loses scenario 1 on time (turn 11 of 10) |
| Not Born to Die | loses scenario 1 on turn 11 (no turn limit; 16 units lost) |
| Blossom & Autumn Moon | wanders scenario 1, an escape maze with no turn limit, until the turn cap |

The built-in AI finishing Where The Waters Fell on the easiest level suggests scoring the held-out set on a harder level.

Running them is what exposed the victory-check and level-up bugs above. Before those fixes, Father and Sons and Blossom & Autumn Moon ended in a false defeat on turn 1.

## Sandboxing and fairness

**What the model can touch.** The model has no code execution, no files and no network. It can only call the tools listed above. The harness builds every engine command from the tool's own fields, takes only plain values, and always sets the command name itself. A model cannot reach anything else by adding fields such as `cmd`; this is tested. The engine runs game logic in Wesnoth's own Lua sandbox, which has no file or OS access. Test-only commands exist only when the harness is created with `debug=True`. The harness drops any `WESNOTH_BENCH_*` variables from the shell, so a stray environment variable cannot turn them on. The run summary records `debug_commands_enabled`.

**What the model can see.** The same as a human player of its side, and no more:
- Units under fog, or hidden by abilities such as ambush or nightstalk, are left out of the state.
- Attacks, attack previews, `unit_info` and `enemy_reach` only accept visible units. Asking about a hidden unit gives exactly the same answer as asking about one that does not exist (tested).
- Fogged villages that aren't the agent's or an ally's show as owner unknown, because the game draws no flag there for humans either (`display.cpp`). Unowned and enemy-owned look the same.
- Units show under per-side aliases (`Spearman#3`). The engine's own ids (`Spearman-57`) use one counter for every side, so they would leak how many units the enemy made out of sight. Named heroes keep their names.
- `enemy_reach` shows the full move range, as hovering an enemy does for a human.
- `preview_attack` from another hex works only from a hex next to the target that the unit can reach.
- Dialogue reaches the model only when the game would show it: `side_for` is respected, and a message whose speaker is not on the map is dropped, as the game drops it.
- Refused actions return coarse messages, so error text cannot be used to probe for hidden units.

**What the model gets that a human gets.**
- the scenario intro story (with its `[show_if]` and `[if]` conditions evaluated) and in-game dialogue with the right speaker names, under WHAT HAPPENED. Text shown in the middle of a reply is kept for the next view.
- the scenario's objectives text
- the game's choices: when a scenario asks the player to choose, the model picks, rather than the harness picking a default
- income and upkeep, the current and next time of day
- reachable hexes with terrain defense, and enemy movement ranges
- the game's own attack prediction: damage, strikes, chance to hit, expected HP and the HP odds. With no weapon named, preview and attack both use the weapon the dialog preselects for a human. Before this fix an attack with no weapon used the AI's own choice rule, so it could differ from the preview.
- full unit details: abilities and weapon specials with the game's descriptions, resistances, defense and movement cost per terrain

**Same conditions for every model.**
- same system prompt, observation format, tools and caps
- same engine seeds (`--seed`, default 1)
- effort is set explicitly and recorded
- the API's server-side model fallback is off, so a refusal cannot hand part of the game to a different model; `--allow-fallback` turns it on for non-benchmark use
- the summary records `replies_by_other_model`, `forced_end_turns` and `choices`
- no saving or reloading, for every model, ironman style

**Tests.** `tests/test_fairness.py` checks the above against ground truth from debug-only commands. It has 50 checks, and they all pass:
- debug commands refused in a normal run, command injection
- hidden units by engine id and alias, fogged villages, no engine counters in the state
- difficulty and seed, missing difficulty levels, the same seed replaying the same game (enemy AI included)
- speaker names, dialogue from the middle of a reply, dialogue with no speaker, choices and their record
- recruit aliases, enemy move range, preview rules, and the default weapon re-derived independently from the engine's rule
- attack scoring: a killing attack is scored, a refused one is not, and a blow that ends the scenario is scored
- level-up choices forwarded and applied; the victory check with and without `victory_when_enemies_defeated`
- each held-out campaign reaches the first decision with units and objectives

`tests/test_fake_claude.py` runs the Claude policy against a fake API.

**Known gaps.**
- *Pretraining contamination.* Addressed for mainline campaigns by the held-out set above. That set is small (5 campaigns) and its cutoff fits models trained through mid-2026.
- *Move edge case.* "Interrupted by a revealed enemy" is reported differently from other refusals, as the game shows humans. Moves now stop when an enemy comes into view, but there is no test for it yet.
- *Scripted pop-up dialogs.* Some mainline campaigns open their own Lua dialogs (item pickups in Eastern Invasion, a recruit dialog in Secrets of the Ancients, several in World Conquest). On the agent's side the engine answers these as it would for an AI. None of the held-out campaigns use them.
- *Choices are answered in a short side conversation.* The model sees recent story text, the current state and its notes, but not its in-progress conversation for that turn.
- *Text instead of a picture.* The view is a text map, not the game screen. It is identical for every model, but only approximately what a human sees.
- *Missing human views.* Unit portraits, animations and sounds carry no game information. The hover tooltips for terrain are covered by `unit_info`.
- *Future coding track.* An agent writing Lua AIs would execute model code, which would need a real sandbox such as a locked-down container. Not built.

## Scoring

All of it comes from engine messages, so no model judges anything.

- **Campaign progress:** scenarios won, furthest scenario reached, turns used against the turn limit.
- **Army stewardship:** own units lost, veterans (level 2 and up) brought into each scenario, gold carried into each scenario.
- **Attack quality:** for every attack that goes ahead, the engine simulates the unit's other options from the same hex. It records the expected gold-value swing (enemy value destroyed minus own value lost) of the chosen attack against the best one. The engine sends these numbers just before the attack, so a blow that ends the scenario still counts, and they are dropped if the attack is refused. The agent never sees them.

## Baselines

`--policy baseline` gives the agent's side to Wesnoth's own default AI (RCA). That gives a zero-cost reference with no human players, and a full campaign runs in seconds. Results at difficulty 1 (the easiest level), seed 1, reproducible:

| Campaign | Built-in AI result |
|---|---|
| Two Brothers | wins scenarios 1 and 2, then loses scenario 3 on time (turn 31 of 30) |
| The South Guard | loses scenario 1 on time (turn 25 of 24) |
| Heir to the Throne | loses scenario 1 on turn 4 when Delfador dies |

Earlier numbers in this file were played on the default level, because the engine ignored `--campaign-difficulty`, and some were false defeats from the victory-check bug. Both are fixed.

**Why it runs out the clock.** The built-in AI scores fights and villages; it never reads the objectives. In Two Brothers 3 it killed the orc leader and everything near by turn 10, then nothing died for 21 turns: it never killed the dark sorcerer who carries the cell key, and Arvith never walked to the cell. In The South Guard 1 it killed three bandits by turn 6 and then held position for 19 turns without going to the river fort or after Urza Mathin.

The built-in AI is built for open multiplayer battles. Campaign scenarios have specific goals: escape, hold out, protect a unit, or kill one named enemy. The generic AI ignores those, so it sets a low floor. Reading and acting on the objectives is part of what the benchmark measures.

## Status

Working and tested:
- headless campaigns
- the agent bridge
- carryover between scenarios (checked with a test-only shortcut)
- the fairness suite (50 checks)
- all five held-out campaigns
- the baseline runner
- attack scoring
- the Claude policy against a fake API

Not done:
- no real model has played yet
- branch experiments from save files
