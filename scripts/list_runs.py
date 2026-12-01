"""List the run traces under a folder as `label|path` lines for scripts/publish_spectator.sh.

  python scripts/list_runs.py STORE_DIR
"""
import json, sys
from pathlib import Path

import re

REPO = Path(__file__).resolve().parent.parent


def difficulty_name(campaign: str, level: int) -> str:
    """The campaign's own name for a difficulty level, e.g. "Nightmare", from its CAMPAIGN_DIFFICULTY lines."""
    for cfg in [REPO / "wesnoth" / "data" / "campaigns" / campaign / "_main.cfg",
                *(REPO / "heldout" / "campaigns").glob("*/_main.cfg")]:
        try:
            txt = cfg.read_text(errors="replace")
        except OSError:
            continue
        if campaign not in txt and cfg.parent.name != campaign:
            continue
        names = re.findall(r'\{CAMPAIGN_DIFFICULTY[^\n]*\(\s*_\s*"([^"]+)"\s*\)\s*\}', txt)
        if 0 < level <= len(names):
            return names[level - 1]
    return f"difficulty {level}"


def pretty_model(m: str) -> str:
    name = (m or "model").split("/")[-1].replace("-", " ")
    return " ".join(w[:1].upper() + w[1:] for w in name.split())


def main(store):
    # Runs listed in STORE/.spectator-hidden (one path per line, relative to STORE) stay off the viewer.
    hidden_file = Path(store) / ".spectator-hidden"
    hidden = {l.strip() for l in hidden_file.read_text().splitlines() if l.strip()} if hidden_file.exists() else set()
    lines = []
    for f in sorted(Path(store).rglob("*.jsonl")):
        if f.name.endswith((".replay.jsonl", ".trace.jsonl", ".cut.jsonl")) or f.suffix != ".jsonl":
            continue
        if str(f.relative_to(store)) in hidden:
            continue
        try:
            with open(f) as fh:
                start = next(json.loads(l) for l in fh if '"type": "start"' in l)
        except (StopIteration, json.JSONDecodeError, OSError):
            continue
        pol = start.get("policy") or {}
        label = f"{pretty_model(pol.get('model'))} on {start['campaign'].replace('_', ' ')}, {difficulty_name(start['campaign'], start['difficulty'])}"
        live = '"type": "summary"' not in f.read_text().rstrip().rsplit("\n", 1)[-1]
        lines.append((live, f.stat().st_mtime, f"{label}|{f}"))
    for *_, line in sorted(lines, reverse=True):     # runs in progress first, then most recently updated
        print(line)


if __name__ == "__main__":
    main(sys.argv[1])
