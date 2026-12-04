"""API trouble: transient errors are waited out, and a failure that will not clear ends the run with a summary
(stop_reason "crashed") that CI resumes from, instead of killing the process. No network, no cost."""
import json, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import httpx, openai
import wesnoth_bench.agent as agent
from wesnoth_bench.agent import OpenAICompatPolicy, RunConfig, run_campaign

agent.wait_before_retry = lambda attempt: None          # no real waiting in the test
fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

def status_error(cls, code):
    return cls("gateway says no", response=httpx.Response(code, request=httpx.Request("POST", "http://x")), body=None)

B = types.SimpleNamespace
def reply():
    msg = B(content="", tool_calls=[B(id="c1", type="function", function=B(name="end_turn", arguments="{}"))],
            model_extra={})
    return B(choices=[B(message=msg, finish_reason="tool_calls")], model="m",
             usage=B(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None, model_extra={}))

class Flaky:
    """Fails `bad` times with the given error, then answers; counts calls."""
    def __init__(self, err, bad): self.err, self.bad, self.calls = err, bad, 0
    def create(self, **kw):
        self.calls += 1
        if self.calls <= self.bad:
            raise self.err
        return reply()

def play(err, bad, decisions=3):
    pol = OpenAICompatPolicy("m", base_url="http://x", api_key="k")
    fake = Flaky(err, bad)
    pol.backend.client = B(chat=B(completions=fake))
    d = Path(tempfile.mkdtemp())
    s = run_campaign(pol, RunConfig(campaign="Two_Brothers", difficulty=1, seed=1, max_decisions=decisions,
                                    trace_path=d / "t.jsonl"))
    return s, fake, [json.loads(l) for l in open(d / "t.jsonl")]

s, fake, rows = play(status_error(openai.NotFoundError, 404), bad=3)
check(s["stop_reason"] == "max_decisions" and fake.calls == 3 + 3, "a few 404s from the gateway are retried and the run goes on")
s, fake, rows = play(status_error(openai.InternalServerError, 502), bad=2)
check(s["stop_reason"] == "max_decisions", "a 502 is retried too")
s, fake, rows = play(status_error(openai.BadRequestError, 400), bad=99)
check(fake.calls == 1, "a 400 (our request is wrong) is not retried")
check(s["stop_reason"] == "crashed" and rows[-1]["type"] == "summary", "a failure that will not clear ends the run with a summary")
check(any(r["type"] == "error" and "BadRequestError" in r["error"] for r in rows), "the trace says what failed")
s, fake, rows = play(status_error(openai.NotFoundError, 404), bad=99)
check(s["stop_reason"] == "crashed" and fake.calls == agent.API_RETRIES, "a 404 that never clears gives up after the retries, with a summary")
class Empty:
    """Answers with no choices `bad` times, then answers properly."""
    def __init__(self, bad): self.bad, self.calls = bad, 0
    def create(self, **kw):
        self.calls += 1
        return B(choices=[], model="m", usage=None) if self.calls <= self.bad else reply()
pol = OpenAICompatPolicy("m", base_url="http://x", api_key="k")
fake = Empty(2); pol.backend.client = B(chat=B(completions=fake))
d = Path(tempfile.mkdtemp())
s = run_campaign(pol, RunConfig(campaign="Two_Brothers", difficulty=1, seed=1, max_decisions=2, trace_path=d / "t.jsonl"))
check(s["stop_reason"] == "max_decisions" and fake.calls == 2 + 2, "an answer with no choices is retried, not taken as the end")

# ---- a reply cut off by the output limit: logged, and the model is told why nothing happened
class Cutoff:
    """The first answer stops at the output limit with no tool call; then it ends the turn. Keeps what it was sent."""
    def __init__(self): self.calls, self.sent = 0, []
    def create(self, **kw):
        self.calls += 1
        self.sent.append(kw["messages"])
        if self.calls == 1:
            msg = B(content="", tool_calls=None, model_extra={"reasoning": "thinking at length " * 50})
            return B(choices=[B(message=msg, finish_reason="length")], model="m",
                     usage=B(prompt_tokens=10, completion_tokens=16000, prompt_tokens_details=None, model_extra={}))
        return reply()
pol = OpenAICompatPolicy("m", base_url="http://x", api_key="k")
fake = Cutoff()
pol.backend.client = B(chat=B(completions=fake))
d = Path(tempfile.mkdtemp())
s = run_campaign(pol, RunConfig(campaign="Two_Brothers", difficulty=1, seed=1, max_decisions=2, trace_path=d / "t.jsonl"))
rows = [json.loads(l) for l in open(d / "t.jsonl")]
models = [r for r in rows if r["type"] == "model"]
check(models[0].get("truncated") is True and not models[1].get("truncated"), "a cut-off reply is logged as truncated, a normal one is not")
last_user = fake.sent[1][-1]["content"]
last_user = last_user if isinstance(last_user, str) else " ".join(p.get("text", "") for p in last_user)
check("hit the output limit (16000 tokens" in last_user, "the next message tells the model it was cut off, and at what limit")
check("thinking at length" not in json.dumps(fake.sent[1]), "the cut-off reasoning is still never sent back")


# ---- the memory countdown (harness 4): every view says how many replies are left before the clear
class Recorder:
    """Always ends the turn; keeps every request it was sent."""
    def __init__(self): self.sent = []
    def create(self, **kw):
        self.sent.append(kw["messages"]); return reply()
def text_of(m):
    c = m.get("content") or ""
    return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
pol = OpenAICompatPolicy("m", base_url="http://x", api_key="k")
fake = Recorder(); pol.backend.client = B(chat=B(completions=fake))
d = Path(tempfile.mkdtemp())
run_campaign(pol, RunConfig(campaign="Two_Brothers", difficulty=1, seed=1, segment=3, max_decisions=5, trace_path=d / "t.jsonl"))
import re as _re
seen = []
for req in fake.sent:                    # the countdown in the newest message of each request
    m = _re.search(r"MEMORY: (\d+) more repl", text_of(req[-1]))
    seen.append(int(m.group(1)) if m else None)
check(seen[:5] == [3, 2, 1, 3, 2], f"the countdown counts this reply in, says nothing on the last one, and restarts after the reset ({seen[:5]})")
check("Save what you need with update_notes now." in text_of(fake.sent[2][-1]), "five or fewer replies left: the view says to save notes now")
check("A decision is one reply from you" in fake.sent[0][0]["content"], "the prompt says a decision is one reply, however many tools it calls")
rows = [json.loads(l) for l in open(d / "t.jsonl")]
check(next(r for r in rows if r["type"] == "start").get("harness") == agent.HARNESS_VERSION, "campaign start rows record the harness version")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
