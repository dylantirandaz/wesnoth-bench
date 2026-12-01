"""Exit 0 if a live spectator stream covers every decision in its trace, so it can be published as is.

  python scripts/stream_caught_up.py STREAM.jsonl TRACE.jsonl
"""
import json, sys


def last_decision(path, kind_key, kind, field):
    last = -1
    with open(path) as f:
        for line in f:
            if f'"{kind}"' not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:      # a line still being written
                continue
            if r.get(kind_key) == kind:
                last = max(last, r.get(field, -1))
    return last


stream, trace = sys.argv[1:3]
sys.exit(0 if last_decision(stream, "ev", "decision", "d") >= last_decision(trace, "type", "model", "decision") else 1)
