"""Pick held-out campaigns: single-player add-on campaigns with no public trace before a cutoff.

A model trained on data up to CUTOFF cannot have seen a campaign whose whole public history
starts after CUTOFF. Evidence used, all from the official add-on server listings:
  1. last upload on the current (1.18) server is after the cutoff;
  2. no add-on with the same name or title on any older server (1.8 through 1.17);
  3. if it has a forum thread, the thread was clearly opened after the cutoff. Forum topic ids
     grow over time. Single-upload add-ons date their own thread, which gives the last id known
     to be before the cutoff and the first id known to be after it. A thread between the two is
     treated as possibly old and rejected (conservative);
  4. not credited as a remake, port or "classic" version of earlier work (checked by hand,
     see EXCLUDED below), and playable in English.

Usage: python heldout/select_heldout.py [cutoff YYYY-MM-DD]
Rerun with a later cutoff for models with later training data; the set shrinks or changes.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLDER = ["1.8", "1.10", "1.12", "1.14", "1.16", "1.17"]

# Removed by hand after reading their credits and content (reason recorded for the record).
EXCLUDED = {
    "Il Trono di Sip": "Italian only",
    "Neue Heimat": "German only",
    "Liberty Classic": "remix of the mainline Liberty campaign",
    "Wesnoth JRPG Demo": "RPG demo with custom mechanics, not a standard campaign",
    "The Cost of Living: New Dawn": "remake of 'The Cost Of Living' (on the 1.8 server)",
    "The Fellowship of the Clay": "port of a 2013 campaign (on the 1.10 server)",
}


def norm(s):
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def load(version):
    p = HERE / f"addons_{version}.json"
    return json.loads(p.read_text()) if p.exists() and p.stat().st_size > 10 else []


def topic_bounds(cutoff, rows, older_names):
    """(last id known before the cutoff, first id known after it), from single-upload add-ons whose
    one upload dates their thread. Add-ons that existed on older servers are ignored: their thread
    can be years older than their upload here."""
    dated = [(r["forum_topic"], r["updated"]) for r in rows
             if r["forum_topic"] and r["forum_topic"] != 12345 and r["uploads"] == 1
             and norm(r["name"]) not in older_names and norm(r["title"]) not in older_names]
    before = [t for t, d in dated if d < cutoff]
    after = [t for t, d in dated if d >= cutoff]
    return (max(before) if before else None), (min(after) if after else None)


def select(cutoff):
    current = load("1.18")
    older_names = set()
    for v in OLDER:
        for r in load(v):
            older_names.add(norm(r["name"]))
            older_names.add(norm(r["title"]))
    older_names.discard("")
    before, after = topic_bounds(cutoff, current, older_names)
    threshold = (before, after)
    picked, rejected = {}, []
    for r in current:
        if r["type"] not in ("Campaign", "SP/MP Campaign") or r["updated"] < cutoff:
            continue
        reason = None
        if norm(r["name"]) in older_names or norm(r["title"]) in older_names:
            reason = "published on an older server"
        elif r["forum_topic"] and r["forum_topic"] != 12345 and before and r["forum_topic"] <= before:
            reason = f"forum thread {r['forum_topic']} predates the cutoff"
        elif r["forum_topic"] and r["forum_topic"] != 12345 and after and r["forum_topic"] < after:
            reason = f"forum thread {r['forum_topic']} may predate the cutoff (date uncertain)"
        elif r["title"] in EXCLUDED:
            reason = EXCLUDED[r["title"]]
        if reason:
            rejected.append((r["title"], reason))
        elif r["title"] not in picked or r["updated"] > picked[r["title"]]["updated"]:
            picked[r["title"]] = r
    return list(picked.values()), rejected, threshold


if __name__ == "__main__":
    cutoff = sys.argv[1] if len(sys.argv) > 1 else "2026-07-01"
    picked, rejected, threshold = select(cutoff)
    print(f"cutoff {cutoff}; forum topic ids: last known before {threshold[0]}, first known after {threshold[1]}")
    print(f"\nheld out ({len(picked)}):")
    for r in sorted(picked, key=lambda r: r["updated"]):
        print(f"  {r['title']:<28} {r['name']:<26} v{r['version']:<7} by {r['author'][:30]:<30} updated {r['updated']}")
    print(f"\nrejected ({len(rejected)}):")
    for t, why in sorted(rejected):
        print(f"  {t:<34} {why}")
