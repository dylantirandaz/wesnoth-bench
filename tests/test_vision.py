"""The optional picture of the map: when it is sent, what it holds, and that it changes nothing else.

Fake model clients, so no network and no cost. Needs Pillow.
"""
import io, json, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from wesnoth_bench.agent import ClaudePolicy, OpenAIBackend, RunConfig, run_campaign
from wesnoth_bench.vision import render_view

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

B = types.SimpleNamespace


def play(vision, decisions=14):
    """A fake Claude that ends its turn every time; returns every request's messages and the trace."""
    requests = []
    class Fake:
        def create(self, **kw):
            requests.append(json.loads(json.dumps(kw["messages"], default=str)))
            usage = B(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            return B(content=[B(type="tool_use", id=f"t{len(requests)}", name="end_turn", input={})],
                     stop_reason="tool_use", usage=usage, model=kw["model"])
    pol = ClaudePolicy(client=B(messages=Fake(), beta=B(messages=Fake())))
    trace = Path(tempfile.mkdtemp()) / "t.jsonl"
    run_campaign(pol, RunConfig(campaign="Two_Brothers", difficulty=1, seed=2, segment=4, max_decisions=decisions,
                                trace_path=trace, vision=vision))
    return requests, [json.loads(l) for l in open(trace)], pol.system


def blocks(requests):
    """Each request's newest user turn: (number of image blocks, the text in it)."""
    out = []
    for msgs in requests:
        last = [m for m in msgs if m["role"] == "user"][-1]["content"]
        if isinstance(last, str):
            out.append((0, last))
            continue
        imgs = sum(1 for b in last if b.get("type") == "image")
        text = "\n".join(b.get("text") or str(b.get("content") or "") for b in last if b.get("type") in ("text", "tool_result"))
        out.append((imgs, text))
    return out


off, off_rows, off_system = play("off")
add, add_rows, add_system = play("add")
swap, swap_rows, swap_system = play("swap")
b_off, b_add, b_swap = blocks(off), blocks(add), blocks(swap)

check(all(n == 0 for n, _ in b_off) and "PICTURE OF THE MAP" not in off_system, "vision off: no pictures, no mention of them")
check([t for _, t in b_add] == [t for _, t in b_off], "vision add: the text the model gets is exactly the text-only run's")
maps = [("MAP (x across" in t) for _, t in b_off]
check([n == 1 for n, _ in b_add] == maps and any(maps), f"vision add: a picture comes exactly with each text map ({sum(maps)} of {len(maps)} turns)")
check(sum(r["type"] == "vision" for r in add_rows) == sum(maps), "each picture sent is recorded in the trace (size and hash, not the image)")
check([n == 1 for n, _ in b_swap] == maps and not any("MAP (x across" in t for _, t in b_swap),
      "vision swap: the picture replaces the map rows, at the same moments")
check(all(("YOUR UNITS" in t) == ("YOUR UNITS" in u) for (_, t), (_, u) in zip(b_swap, b_off)),
      "vision swap: everything but the map rows is still given as text")
strip = lambda rows: [{k: v for k, v in r.items() if k not in ("wall_seconds", "vision")} for r in rows if r["type"] not in ("vision", "start")]
check(strip(off_rows) == strip(add_rows) == strip(swap_rows), "the game itself is the same in all three modes")
check("PICTURE OF THE MAP" in add_system and "only as the picture" in swap_system and "only as the picture" not in add_system,
      "the system prompt explains the picture, and says when it replaces the map")

# The picture: a JPEG within what vision models take, the same every time for the same state.
first = next(m for m in add[0] if m["role"] == "user")["content"]
img_block = next(b for b in first if b.get("type") == "image")
import base64
jpeg = base64.b64decode(img_block["source"]["data"])
im = Image.open(io.BytesIO(jpeg))
check(im.format == "JPEG" and max(im.size) <= 1568 and len(jpeg) < 3_500_000, f"the picture is a JPEG of {im.size[0]}x{im.size[1]}, {len(jpeg) // 1024} KB")

# OpenAI-format messages carry it as a data URL.
o = OpenAIBackend.__new__(OpenAIBackend)
msg = o.user("hello", image=jpeg)[0]
check(msg["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,") and msg["content"][1]["text"] == "hello",
      "OpenAI-format messages carry the picture as a data URL before the text")
tr = o.tool_results([("c1", "ok")], image=jpeg)
check(tr[0]["role"] == "tool" and tr[1]["role"] == "user" and tr[1]["content"][0]["type"] == "image_url",
      "after tool results, the picture follows as a user message (tool messages carry text only)")

# Only what the model may see: drawing from the observation, a unit added outside it changes nothing.
state = json.loads(json.dumps({"units": [], "enemies": [], "allies": [], "villages": [], "fogged_set": []}))
tiny_map = {"width": 3, "rows": ["Gg Gg Gg", "Gg Gg Gg"]}
a = render_view(state, tiny_map)
state["hidden_ground_truth"] = [{"id": "Spy", "type": "Thief", "side": 2, "x": 2, "y": 1, "hp": 1, "max_hp": 1}]
check(render_view(state, tiny_map) == a, "anything outside the model's observation never reaches the picture")
state["enemies"] = state.pop("hidden_ground_truth")
check(render_view(state, tiny_map) != a, "...while an enemy in sight does")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
