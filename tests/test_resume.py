"""Resume: cut a recorded run short, resume it with a fake model, and check the handover. No network, no cost.

A resume rewinds to the run's last memory reset and hands over there, so the live model must see exactly
what the original model saw at that reset, and its later resets must fall where an unbroken run's would.
"""
import json, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import ClaudePolicy, RunConfig, run_campaign
from wesnoth_bench.replay import ReplayPolicy, ResumePolicy, events, resume_point, spent

SRC = Path("runs/pilot/Two_Brothers/qwen_qwen3.6-35b-a3b-medium-d1-s1.jsonl")
B = types.SimpleNamespace
fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

rows = [json.loads(l) for l in open(SRC)]
start = next(r for r in rows if r["type"] == "start")
base = dict(campaign=start["campaign"], difficulty=start["difficulty"], seed=start.get("seed") or 1,
            dice=start.get("dice", "stream"))


def original_views(upto):
    """What the original model saw before each decision, rebuilt by replaying the full trace."""
    out = Path("runs/test_resume_views.jsonl")
    run_campaign(ReplayPolicy(rows), RunConfig(**base, max_decisions=upto + 1, spectate_path=out))
    views = {e["d"]: e["text"] for e in map(json.loads, open(out)) if e["ev"] == "obs"}
    out.unlink()
    return views


def resume_at(cut_decision, extra):
    """Pretend the run died just before `cut_decision`, then resume it with a fake model."""
    cut = next(i for i, r in enumerate(rows) if r["type"] == "model" and r["decision"] == cut_decision)
    partial = rows[:cut]
    prompts = []
    class Fake:
        def create(self, **kw):
            prompts.append(kw["messages"])
            usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            call = B(type="tool_use", id=f"t{len(prompts)}", name="end_turn", input={})
            return B(content=[call], stop_reason="tool_use", usage=usage, model=kw["model"])
    live = ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake())))
    policy = ResumePolicy(partial, live)
    trace = Path("runs/test_resume.jsonl")
    s = run_campaign(policy, RunConfig(**base, max_decisions=cut_decision + extra, trace_path=trace,
                                       resume_rows=policy.prefix))
    out = [json.loads(l) for l in open(trace)]
    trace.unlink()
    first = prompts[0][0]["content"] if prompts else ""
    return partial, policy, out, s, first if isinstance(first, str) else str(first)


views = original_views(45)

# 1. Died after the reset at decision 40: rewind to 40 and hand over there.
partial, pol, out, s, first = resume_at(55, extra=40)
prefix, cut, at, notes = resume_point(partial)
check(at == 40 and pol.cut_decisions == 15, "a run that died at decision 55 resumes from its last reset, at 40")
check(out[:len(prefix)] == prefix, "the trace file starts with the recorded run up to that reset")
res = [r for r in out if r["type"] == "resume"]
check(len(res) == 1 and res[0]["decision"] == 40 and res[0]["decisions_cut"] == 15,
      "one resume marker, at the reset, saying how many decisions were cut")
check(not any(r["type"] == "error" for r in out), "the replay reproduced the recorded game (no divergence error)")
check(first == views[40], "the live model's first view is exactly what the original model saw at that reset")
check(first.startswith("MEMORY RESET") and bool(notes) and notes[:60] in first, "it starts from the reset with its notes")
resets = [r["decision"] for r in out if r["type"] == "memory_reset"]
check(resets == [40] and pol.live.segment_start == 40,
      f"the job boundary adds no reset of its own: the next is due at 80, as in an unbroken run (resets at {resets})")
check(pol.prior_cost == spent(partial) and pol.cut_cost == spent(partial[len(prefix):]),
      "the cut decisions' cost still counts against the run")
live_rows = [r for r in out[len(prefix):] if r["type"] == "model"]
check(live_rows and live_rows[0]["decision"] == 40 and s["decisions"] > 40, "decision numbering continues from the reset")
check(events(out)[:len(events(prefix))] == events(prefix), "outcomes up to the reset match the original")

# 2. Died before any reset: start the run again from its first decision, as a fresh run would.
partial, pol, out, s, first = resume_at(20, extra=5)
check(pol.reset_at == 0 and pol.cut_decisions == 20, "a run that died before its first reset restarts from decision 0")
check(first == views[0], "the live model's first view is the run's opening view")
check(not first.startswith("MEMORY RESET"), "with no reset to return to, there is no memory-reset notice")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
