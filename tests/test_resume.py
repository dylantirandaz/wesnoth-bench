"""Resume: cut a recorded run short, resume it with a fake model, and check the handover. No network, no cost."""
import json, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import ClaudePolicy, RunConfig, run_campaign
from wesnoth_bench.replay import ResumePolicy, events, last_notes

SRC = Path("runs/pilot/Two_Brothers/qwen_qwen3.6-35b-a3b-medium-d1-s1.jsonl")
CUT = 40
B = types.SimpleNamespace
fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

rows = [json.loads(l) for l in open(SRC)]
# keep everything up to the actions of decision CUT-1, as if the run had died there
cut = next(i for i, r in enumerate(rows) if r["type"] == "model" and r["decision"] == CUT)
partial = rows[:cut]
trace = Path("runs/test_resume.jsonl")
trace.write_text("".join(json.dumps(r) + "\n" for r in partial))

prompts = []
class Fake:
    def create(self, **kw):
        prompts.append(kw["messages"])
        usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        call = B(type="tool_use", id=f"t{len(prompts)}", name="end_turn", input={})
        return B(content=[call], stop_reason="tool_use", usage=usage, model=kw["model"])
live = ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake())))
start = next(r for r in partial if r["type"] == "start")
cfg = RunConfig(campaign=start["campaign"], difficulty=start["difficulty"], seed=start.get("seed") or 1,
                max_decisions=CUT + 6, trace_path=trace, resume_rows=partial)
s = run_campaign(ResumePolicy(partial, live), cfg)
out = [json.loads(l) for l in open(trace)]

check(out[:len(partial)] == partial, "the trace file keeps the recorded run unchanged at its start")
res = [r for r in out if r["type"] == "resume"]
check(len(res) == 1 and res[0]["decision"] == CUT, f"one resume marker, at decision {CUT}")
check(not any(r["type"] == "error" for r in out), "the replay reproduced the recorded game (no divergence error)")
check(sum(1 for r in out[len(partial):] if r["type"] == "unit_died") == sum(1 for r in out[len(partial):] if r["type"] == "unit_died" and r["decision"] >= CUT),
      "no recorded event is written twice")
first = prompts[0][0]["content"] if prompts else ""
first = first if isinstance(first, str) else str(first)
check(first.startswith("MEMORY RESET"), "the live model starts with a memory reset")
notes = last_notes(partial)
check(bool(notes) and notes[:60] in first, "it gets the notes it had saved")
check(first.count("\n") < 400 and len(first) < 30000, "it is not handed the whole replayed story")
live_rows = [r for r in out[len(partial):] if r["type"] == "model"]
check(live_rows and live_rows[0]["decision"] == CUT and s["decisions"] > CUT, "decision numbering continues from the recorded run")
check(events(out)[:len(events(partial))] == events(partial), "outcomes up to the cut match the original")
trace.unlink()
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
