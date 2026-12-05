"""Code-as-action mode: the model's Python drives the game through the harness, with the same checks, logs and
replays as tool calls; what it defines lasts until a memory reset; it cannot reach files, network or programs.
A fake model writes the code; no network, no cost."""
import json, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import ClaudePolicy, RunConfig, run_campaign
from wesnoth_bench.replay import ReplayPolicy, events
from wesnoth_bench import code_mode

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)
B = types.SimpleNamespace

# Code mode is off for real runs: starting a session is refused.
try:
    code_mode.CodeSession(); refused = False
except RuntimeError as e:
    refused = "turned off" in str(e)
check(refused, "code mode is turned off for real runs")
code_mode.ENABLED = True        # the rest checks the mechanics only; the containment is known not to hold

PROGRAMS = [
    # decision 0: define a helper, use it, end the turn
    "def mine():\n    return [u['id'] for u in game.state()['units']]\n"
    "units = mine()\nprint('units:', len(units))\n"
    "r = game.move(units[-1], 1, 1)\nprint('silly move ok:', r.get('ok'))\n"
    "game.end_turn()\ngame.move(units[0], 2, 2)\nprint('never printed')",
    # decision 1: the helper is still there
    "print('still have mine:', 'mine' in globals(), len(mine()))\ngame.end_turn()",
    # decision 2: try to escape
    "import socket",
    # decision 3: end the turn (its result is dropped by the memory reset that follows)
    "game.end_turn()",
    # decision 4 (after a memory reset at 4): the helper is gone
    "print('mine after reset:', 'mine' in globals())\ngame.end_turn()",
    "while True:\n    game.reach(game.state()['units'][0]['id'])",
]
replies = []
class Fake:
    def create(self, **kw):
        replies.append(json.loads(json.dumps(kw, default=str)))     # a copy: the conversation keeps growing
        i = len(replies) - 1
        code = PROGRAMS[min(i, len(PROGRAMS) - 1)] if i < len(PROGRAMS) else "game.end_turn()"
        usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return B(content=[B(type="tool_use", id=f"t{i}", name="run_python", input={"code": code})], stop_reason="tool_use",
                 usage=usage, model=kw["model"])

pol = ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake())))
t = Path(tempfile.mkdtemp()) / "t.jsonl"
cfg = dict(campaign="Two_Brothers", difficulty=1, seed=4, segment=4, dice="keyed")
run_campaign(pol, RunConfig(**cfg, max_decisions=18, trace_path=t, actions="code"))
rows = [json.loads(l) for l in open(t)]
tool_names = [x["name"] for x in replies[0]["tools"]]
check(tool_names == ["run_python", "update_notes"] and "ACTING WITH CODE" in replies[0]["system"][0]["text"],
      "code mode offers run_python (and update_notes) and explains the game API")
def result_after(i):
    """The tool result the model got back for its i-th program (it arrives with the next request)."""
    c = replies[i + 1]["messages"][-1]["content"] if i + 1 < len(replies) else []
    return next((str(b["content"]) for b in (c if isinstance(c, list) else []) if b.get("type") == "tool_result"), "")
r0, r1, r2, _, r3, r4 = (result_after(i) for i in range(6))
check("units: 10" in r0 and "never printed" not in r0 and "stopped: your turn ended" in r0 and "(2 game commands" in r0,
      "the code ran: its output came back, and the command after end_turn stopped it")
check("still have mine: True" in r1, "a helper defined in one run is still there in the next")
check("module socket is not allowed" in r2, "the code cannot import socket")
check("mine after reset: False" in r3, "a memory reset clears what the code defined")
check("too many queries in one run" in r4 and "(0 game commands, 200 queries)" in r4, "a runaway loop of queries is cut off at the per-run limit")
acts = [r for r in rows if r["type"] == "action"]
check(any(a["tool"] == "end_turn" for a in acts) and any(a["tool"] == "move" for a in acts),
      "every game command the code issued is logged as an ordinary action row")
check(sum(1 for r in rows if r["type"] == "end_turn") >= 1, "ending the turn from code logs the idle-units row too")
start = next(r for r in rows if r["type"] == "start")
check(start.get("actions") == "code", "the start row records code mode")

# The trace replays exactly with the ordinary replayer: code mode leaves nothing replay needs to know about.
t2 = Path(tempfile.mkdtemp()) / "r.jsonl"
run_campaign(ReplayPolicy(rows), RunConfig(**cfg, max_decisions=18, trace_path=t2))
replayed = [json.loads(l) for l in open(t2)]
check(events(replayed) == events(rows) and len(events(rows)) > 0, f"...reproducing every death and result ({len(events(rows))} events)")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
