"""Drives ClaudePolicy against a fake Messages client: no network, no cost.
Exercises multi-action replies, queries, a failing action, notes, and turn flow."""
import itertools, json, re, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import ClaudePolicy, RunConfig, run_campaign

ids = itertools.count()
B = types.SimpleNamespace

def tool(name, **inp):
    return B(type="tool_use", id=f"tu{next(ids)}", name=name, input=inp)

def last_text(messages):
    c = messages[-1]["content"]
    if isinstance(c, str):
        return c
    return "\n".join(r["content"] for r in c if r.get("type") == "tool_result")

class FakeMessages:
    def __init__(self, log): self.log = log
    def create(self, **kw):
        self.log.append(kw)
        text = last_text(kw["messages"])
        units = re.findall(r"^  (\S+) \((\w[\w ]*), L\d.*? at (\d+),(\d+)", text, re.M)
        calls = []
        n = len(self.log)
        if units:
            uid = units[0][0]
            calls.append(tool("reach", unit=uid))
            if n % 3 == 0:
                calls.append(tool("attack", unit=uid, target="Mordak"))     # not adjacent: must fail cleanly
                calls.append(tool("move", unit=uid, x=1, y=1))              # must be skipped after the failure
            else:
                calls.append(tool("move", unit=units[1][0] if len(units) > 1 else uid, x=int(units[0][2]) - 1, y=int(units[0][3])))
            if n % 4 == 0:
                calls.append(tool("update_notes", notes=f"note {n}"))
        calls.append(tool("end_turn"))
        usage = B(input_tokens=500, output_tokens=200, cache_read_input_tokens=5000, cache_creation_input_tokens=0)
        return B(content=[B(type="text", text="ok")] + calls, stop_reason="tool_use", usage=usage, model=kw["model"])

def fake_client(log):
    m = FakeMessages(log)
    return B(messages=m, beta=B(messages=m))

log = []
pol = ClaudePolicy(client=fake_client(log))
s = run_campaign(pol, RunConfig(campaign="Two_Brothers", difficulty=1, segment=4, trace_path=Path("runs/test_fake.jsonl"),
                                spectate_path=Path("runs/test_fake.spect.jsonl")))
rows = [json.loads(l) for l in open("runs/test_fake.jsonl")]
acts = [r for r in rows if r["type"] == "action"]
skipped = [m for k in log for msg in k["messages"] if msg["role"] == "user" and isinstance(msg["content"], list)
           for m in msg["content"] if "Skipped: an earlier action" in m.get("content", "")]
resets = [r for r in rows if r["type"] == "memory_reset"]
assert "fallbacks" not in log[0] and "betas" not in log[0], "model fallback must be off for benchmark runs"
assert any('"ok": false' in a["result"] for a in acts if a["tool"] == "attack"), "failed attack not reported"
assert skipped, "action after a failure was not skipped"
assert resets and resets[-1]["notes"].startswith("note"), "notes did not survive a reset"
assert "_eval" not in json.dumps([m for k in log for m in k["messages"] if m["role"] == "user"], default=str)
stream = [json.loads(l) for l in open("runs/test_fake.spect.jsonl")]
seen = {e["d"]: e["text"] for e in stream if e["ev"] == "obs"}
models = [r for r in rows if r["type"] == "model"]
assert sorted(e["d"] for e in stream if e["ev"] == "decision") == [r["decision"] for r in models], "live stream misses decisions"
assert seen[0] == log[0]["messages"][0]["content"], "live 'what it saw' differs from what the model was sent"
assert any(s.startswith("MEMORY RESET") for s in seen.values()), "a reset's view is missing from the live stream"
print(f"summary: {s}")
print(f"requests {len(log)}, actions {len(acts)}, resets {len(resets)}, skipped-after-failure {len(skipped)}")
print("all fake-API checks passed")
Path("runs/sample_observation.txt").write_text(log[0]["messages"][0]["content"])
