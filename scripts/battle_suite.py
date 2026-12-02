"""Build a battle-track suite: every scenario of the chosen campaigns that is an actual battle, as its own item.

  python scripts/battle_suite.py OUT.json [--campaigns Two_Brothers Northern_Rebirth ...] [--difficulty 1]

Each item starts from the campaign's own default start for that scenario (the scenario's gold and units, no
carried-over veterans), so every model faces exactly the same position. A scenario is kept only if starting it
hands the player a decision in that same scenario; cutscenes and dialogue-only scenarios are dropped. The
probe records what the model will face: turn limit, units, gold, map size.
"""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.env import WesnothEnv
from wesnoth_bench.agent import Run, RunConfig, advance_events

REPO = Path(__file__).resolve().parent.parent
CAMPAIGNS = REPO / "wesnoth" / "data" / "campaigns"
DEFAULT = ["Two_Brothers", "A_Tale_of_Two_Brothers", "The_South_Guard", "Heir_To_The_Throne", "Northern_Rebirth",
           "Eastern_Invasion", "The_Hammer_of_Thursagan", "Liberty", "Son_Of_The_Black_Eye", "Dead_Water"]


def campaign_id(folder: str) -> str:
    """The id the engine knows a campaign by, from its _main.cfg (usually, not always, the folder name)."""
    txt = (CAMPAIGNS / folder / "_main.cfg").read_text(errors="replace")
    m = re.search(r"\[campaign\].*?^\s*id\s*=\s*\"?([^\"\n#]+?)\"?\s*$", txt, re.S | re.M)
    return m.group(1).strip() if m else folder


def scenario_ids(campaign: str) -> list[str]:
    ids = []
    for f in sorted((CAMPAIGNS / campaign / "scenarios").glob("*.cfg")):
        m = re.search(r"\[scenario\].*?^\s*id\s*=\s*\"?([^\"\n#]+?)\"?\s*$", f.read_text(errors="replace"), re.S | re.M)
        if m:
            ids.append(m.group(1).strip())
    return ids


def probe(campaign: str, scenario: str, difficulty: int) -> dict | None:
    env = WesnothEnv(campaign=campaign, difficulty=difficulty, scenario=scenario, seed=1, dice="keyed", timeout=60)
    run = Run(RunConfig(campaign=campaign, difficulty=difficulty, scenario=scenario, seed=1, dice="keyed"), env)
    try:
        run.msg = env.start()
        advance_events(run)
        if run.msg.kind != "decision" or run.msg.state["scenario"] != scenario:
            return None                        # a cutscene: the player never gets a turn in it
        st = run.msg.state
        return {"campaign": campaign, "scenario": scenario, "name": st.get("scenario_name"), "difficulty": difficulty,
                "max_turns": st.get("max_turns"), "units": len(st["units"]), "gold": st.get("gold"),
                "enemies_in_sight": len(st["enemies"]), "map": [run.map_info["width"], len(run.map_info["rows"])] if run.map_info else None}
    except Exception as e:                     # a scenario the harness cannot start is left out, with the reason
        print(f"   {campaign}/{scenario}: {type(e).__name__}: {e}", file=sys.stderr)
        return None
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--campaigns", nargs="*", default=DEFAULT)
    ap.add_argument("--difficulty", type=int, default=1)
    a = ap.parse_args()
    items = []
    for c in a.campaigns:
        if not (CAMPAIGNS / c).exists():
            print(f"{c}: not in this Wesnoth tree, skipped", file=sys.stderr)
            continue
        ids = scenario_ids(c)
        kept = [it for s in ids if (it := probe(campaign_id(c), s, a.difficulty))]
        items += kept
        print(f"{c}: {len(kept)} battles of {len(ids)} scenarios", file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"difficulty": a.difficulty, "items": items}, indent=1))
    print(f"{len(items)} battles -> {a.out}")


if __name__ == "__main__":
    main()
