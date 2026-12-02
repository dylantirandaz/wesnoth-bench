"""The battle-track job matrix: suite items x seeds, filtered, as JSON for a GitHub Actions matrix.

  python scripts/track_matrix.py SUITE.json REGEX SEEDS      (SEEDS like "1-5" or "1,4,9")

Prints `matrix=[...]` for $GITHUB_OUTPUT. GitHub allows at most 256 jobs in one matrix.
"""
import json, re, sys


def seeds(spec: str) -> list[int]:
    out = []
    for part in spec.replace(" ", "").split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out += range(lo, hi + 1)
        elif part:
            out.append(int(part))
    return out


suite, pattern, spec = sys.argv[1:4]
items = json.load(open(suite))["items"]
jobs = [{"campaign": it["campaign"], "scenario": it["scenario"], "difficulty": it["difficulty"], "seed": s}
        for it in items if re.search(pattern, f"{it['campaign']}/{it['scenario']}") for s in seeds(spec)]
if not jobs:
    sys.exit("no battles match")
if len(jobs) > 256:
    sys.exit(f"{len(jobs)} battles: GitHub runs at most 256 jobs in one matrix; narrow the selection or the seeds")
print("matrix=" + json.dumps(jobs, separators=(",", ":")))
print(f"{len(jobs)} battles", file=sys.stderr)
