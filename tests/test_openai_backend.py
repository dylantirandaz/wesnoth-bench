"""OpenAIBackend against a fake chat-completions client: tool-call parsing, bad JSON, cost accounting."""
import json, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.agent import OpenAIBackend, TOOLS

B = types.SimpleNamespace

def response(tool_calls, cost=None, cached=0):
    extra = {"cost": cost} if cost is not None else {}
    usage = B(prompt_tokens=1000, completion_tokens=50, prompt_tokens_details=B(cached_tokens=cached), model_extra=extra)
    msg = B(content="thinking", tool_calls=tool_calls, refusal=None)
    return B(choices=[B(message=msg, finish_reason="tool_calls")], usage=usage, model="m")

class Fake:
    def __init__(self, replies): self.replies = list(replies); self.sent = []
    def create(self, **kw): self.sent.append(kw); return self.replies.pop(0)

def call(id_, name, args): return B(id=id_, function=B(name=name, arguments=args))

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

fake = Fake([response([call("a", "move", '{"unit": "Arvith", "x": 3, "y": 4}'), call("b", "attack", "{not json")], cost=0.01, cached=900),
             response([], cost=0.002)])
be = OpenAIBackend("m", client=B(chat=B(completions=fake)), price_in=4.0, price_out=20.0)
r = be.call("sys", [{"role": "user", "content": "hi"}], TOOLS)
check(fake.sent[0]["messages"][0] == {"role": "system", "content": "sys"}, "system prompt goes first")
check(fake.sent[0]["tools"][0]["type"] == "function", "tools are sent in OpenAI function format")
check(r.calls[0].name == "move" and r.calls[0].input == {"unit": "Arvith", "x": 3, "y": 4}, "tool calls are parsed")
check(r.calls[1].error is not None, "invalid JSON arguments are flagged, not dropped")
msgs = be.assistant(r) + be.tool_results([("a", "ok"), ("b", "err")], "next")
check(msgs[0]["tool_calls"][1]["function"]["arguments"] == "{not json" and msgs[1]["role"] == "tool" and msgs[-1]["role"] == "user",
      "assistant and tool messages are rebuilt in API form")
be.call("sys", [], TOOLS)
check(abs(be.cost_usd() - 0.012) < 1e-9, f"the provider's reported cost is used when every call has one ({be.cost_usd()})")
be2 = OpenAIBackend("m", client=B(chat=B(completions=Fake([response([], cost=None, cached=900)]))), price_in=4.0, price_out=20.0,
                    price_cached=0.4)
be2.call("sys", [], TOOLS)
check(abs(be2.cost_usd() - (100 * 4 + 900 * 0.4 + 50 * 20) / 1e6) < 1e-12, "without a reported cost, cached tokens use the cache price")
resp = response([call("c", "end_turn", "{}")], cost=0.001)
resp.choices[0].message.model_extra = {"reasoning": "Night is coming; pull back to the village."}
be3 = OpenAIBackend("m", client=B(chat=B(completions=Fake([resp]))))
r3 = be3.call("sys", [], TOOLS)
check(r3.reasoning.startswith("Night is coming"), "the provider's reasoning summary is captured")
check("Night is coming" not in json.dumps(be3.assistant(r3)), "the reasoning summary is never sent back to the model")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
