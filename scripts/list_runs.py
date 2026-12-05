"""List the run traces under a folder as `label|path` lines for scripts/publish_spectator.sh.

  python scripts/list_runs.py STORE_DIR
"""
import json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from wesnoth_bench.results import archived
CANONICAL = "canon-v4"          # the folder of the canonical head-to-head run on the runs branch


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
    """openai/gpt-6.2-astra -> GPT-6.2 Astra, z-ai/glm-5.4 -> GLM-5.4, deepseek/deepseek-v4.1-flash-1017 -> DeepSeek V4.1 Flash."""
    name = re.sub(r"-\d{4}$", "", (m or "model").split("/")[-1])      # drop a release-date suffix (deepseek-...-1017)
    cap = lambda ws: [w[:1].upper() + w[1:] for w in ws if w]
    for prefix, brand in (("gpt-", "GPT"), ("glm-", "GLM")):
        if name.startswith(prefix):
            version, _, rest = name[len(prefix):].partition("-")
            return " ".join([f"{brand}-{version}"] + cap(rest.split("-")))
    words = cap(name.split("-"))
    return " ".join(["DeepSeek" if w == "Deepseek" else w for w in words])


def main(store):
    # Runs listed in STORE/.spectator-hidden (one path per line, relative to STORE) stay off the viewer.
    hidden_file = Path(store) / ".spectator-hidden"
    hidden = {l.strip() for l in hidden_file.read_text().splitlines() if l.strip()} if hidden_file.exists() else set()
    lines, matches = [], []
    for f in sorted(Path(store).rglob("*.jsonl")):
        if f.name.endswith((".replay.jsonl", ".trace.jsonl", ".cut.jsonl")) or f.suffix != ".jsonl":
            continue
        if str(f.relative_to(store)) in hidden or archived(f, store):
            continue
        try:
            with open(f) as fh:
                start = next(json.loads(l) for l in fh if '"type": "start"' in l)
        except (StopIteration, json.JSONDecodeError, OSError):
            continue
        if start.get("max_scenarios"):                           # battle-track runs stay off the viewer
            continue
        if start.get("match"):
            # Head-to-head games: only the canonical run's finished ones (suites/h2h-canonical-v4.json).
            if f.relative_to(store).parts[0] != CANONICAL or '"type": "summary"' not in f.read_text().rstrip().rsplit("\n", 1)[-1]:
                continue
            m = start["match"]
            label = f"{pretty_model(m['1']['model'])} v {pretty_model(m['2']['model'])} on {' '.join(w[:1].upper() + w[1:] for w in start['map'].replace('multiplayer_', '').split('_'))}"
            matches.append((label, f))
            continue
        pol = start.get("policy") or {}
        label = f"{pretty_model(pol.get('model'))} on {start['campaign'].replace('_', ' ')}, {difficulty_name(start['campaign'], start['difficulty'])}"
        if start.get("vision") in ("add", "swap"):
            label += ", with pictures" if start["vision"] == "add" else ", pictures only"
        live = '"type": "summary"' not in f.read_text().rstrip().rsplit("\n", 1)[-1]
        lines.append((live, f.stat().st_mtime, label, start.get("seed"), f))
    # Labels name the viewer's data files, so two runs must not share one: add the seed where they would.
    counts = {}
    for _, _, label, _, _ in lines:
        counts[label] = counts.get(label, 0) + 1
    for live, mtime, label, seed, f in sorted(lines, key=lambda x: (x[0], x[1]), reverse=True):
        print(f"{label}{f', seed {seed}' if counts[label] > 1 else ''}|{f}")     # in progress first, then newest
    for label, f in matches:            # each pairing plays each map once per seat, so the label is unique
        print(f"{label}|{f}")


if __name__ == "__main__":
    main(sys.argv[1])
