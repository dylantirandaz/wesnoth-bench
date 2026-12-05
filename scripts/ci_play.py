"""One CI job's worth of play: start a run, resume a stopped one, or do nothing if it already finished.

  python scripts/ci_play.py --store STORE --campaign C --difficulty D --seed S --model M --effort E
                            --max-cost USD --hours H [--heldout] [--no-resume]

Writes `continue=true` to $GITHUB_OUTPUT when the run stopped only for the job's time limit and made progress,
so the workflow can start the next job.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("store", "campaign", "difficulty", "seed", "model", "effort", "max-cost", "hours"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--heldout", action="store_true")
ap.add_argument("--no-resume", action="store_true")
ap.add_argument("--scenarios", type=int, default=0, help="stop after this many scenarios (0: the whole campaign)")
ap.add_argument("--vision", choices=["off", "add", "swap"], default="off")
ap.add_argument("--start-scenario", default=None, help="battle track: start at this scenario from its default start")
ap.add_argument("--actions", choices=["tools"], default="tools")     # code mode is turned off (wesnoth_bench/code_mode.py)
a = ap.parse_args()

tag = f"{a.model.replace('/', '_')}-{a.effort}" + (f"-first{a.scenarios}" if a.scenarios else "") + \
    (f"-vision{a.vision}" if a.vision != "off" else "") + ("-code" if a.actions == "code" else "")
trace = Path(a.store) / a.campaign / (a.start_scenario or "") / f"{tag}-d{a.difficulty}-s{a.seed}.jsonl"


def rows(path):
    return [json.loads(l) for l in open(path)] if path.exists() and path.stat().st_size else []


def decisions(rs):
    return sum(1 for r in rs if r["type"] == "model")


before = rows(trace)
summary = before[-1] if before and before[-1]["type"] == "summary" else None
RESUMABLE = ("time_limit", "stalled", "crashed")       # stopped by the job clock or by API trouble, not by the game
# A run stopped by its cost cap is not chained automatically, but dispatching it again with a higher cap extends it.
if summary and summary.get("stop_reason") not in RESUMABLE + ("cost_cap",):
    print(f"{trace} already finished ({summary.get('stop_reason')}); nothing to do")
    sys.exit(0)

# The spectator stream goes beside the checkout (not in the store, which is committed) for ci_sync to publish.
live = Path("runs/live") / a.campaign / (a.start_scenario or "") / trace.name
cmd = [sys.executable, "scripts/run.py", "--policy", "openai", "--model", a.model, "--effort", a.effort,
       "--max-cost", a.max_cost, "--max-hours", a.hours, "--out", a.store, "--spectate", str(live)]
if before and not a.no_resume:
    cmd += ["--resume", str(trace)]
    print(f"resuming {trace} at decision {decisions(before)}")
else:
    cmd += ["--campaign", a.campaign, "--difficulty", a.difficulty, "--seed", a.seed]
    if a.scenarios:
        cmd += ["--max-scenarios", str(a.scenarios)]
    if a.vision != "off":
        cmd += ["--vision", a.vision]
    if a.start_scenario:
        cmd += ["--scenario", a.start_scenario]
    if a.actions == "code":
        cmd += ["--actions", "code"]
    if a.heldout:
        cmd.append("--heldout")
    print(f"starting {trace}")
subprocess.run(cmd, check=False)

after = rows(trace)
s = after[-1] if after and after[-1]["type"] == "summary" else {}
# A resume cuts the trace back to its last memory reset, so count from there.
resumes = [r for r in after if r["type"] == "resume"]
cut = resumes[-1].get("decisions_cut", 0) if resumes and len(resumes) > sum(1 for r in before if r["type"] == "resume") else 0
progressed = decisions(after) > decisions(before) - cut
# Chain the next job after the clock or API trouble stopped the run, as long as this job moved it forward.
# A run that died without any summary (the process itself crashed) is resumed too.
again = (s.get("stop_reason") in RESUMABLE or not s) and progressed
print(f"stopped: {s.get('stop_reason')}; decisions {decisions(before)} -> {decisions(after)}; continue: {again}")
if os.environ.get("GITHUB_OUTPUT"):
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"continue={'true' if again else 'false'}\n")
