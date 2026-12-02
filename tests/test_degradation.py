"""Degradation curves on a synthetic trace: stretches split at memory resets, debug loops and a collapse found."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from degradation import collapse, stretches

fails = []
def check(c, label):
    print(("PASS " if c else "FAIL ") + label)
    if not c: fails.append(label)

ok = {"type": "action", "tool": "move", "input": {"unit": "a"}, "result": '{"ok": true}'}
bad = {"type": "action", "tool": "attack", "input": {"unit": "a", "target": "b"}, "result": '{"ok": false, "error": "x"}'}
rows = [{"type": "start"}, {"type": "scenario_start"}]
for seg in range(5):
    if seg:
        rows.append({"type": "memory_reset", "notes": "n" * (100 * seg)})
    for d in range(10):
        rows.append({"type": "model"})
        rows += [ok, ok] if seg < 4 else [bad, bad, bad, bad]        # stretch 4: the same failing call, over and over
    rows.append({"type": "end_turn", "idle": seg, "units": 10})
segs = stretches(rows)
check(len(segs) == 5 and [s["decisions"] for s in segs] == [10] * 5, "a run is cut into its memory stretches")
check([s["notes_chars"] for s in segs] == [0, 100, 200, 300, 400], "each stretch records the notes it started with")
check(segs[4]["fail_rate"] == 1.0 and segs[4]["repeat_failures"] >= 30, "repeated identical failing calls are counted as a loop")
check(segs[2]["idle_share"] == 0.2, "idle units at end of turn are measured")
check(collapse(segs) == 4, "the collapse is found at the stretch where play breaks down")
check(collapse(segs[:4]) is None, "and no collapse is reported for steady play")
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
