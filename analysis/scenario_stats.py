"""Start every scenario of a campaign directly and record what a good run would face:
turn limit, army size (on map + recall), enemies in sight, map size, observation size."""
import json, sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wesnoth_bench.env import WesnothEnv
from wesnoth_bench.render import render_observation

CAMPAIGN_DIR = Path(__file__).resolve().parent.parent / "wesnoth" / "data" / "campaigns"

def scenario_ids(folder):
    out = []
    for f in sorted((CAMPAIGN_DIR / folder / "scenarios").glob("*.cfg")):
        m = re.search(r"^\s*id\s*=\s*(\S+)", f.read_text(errors="replace"), re.M)
        if m:
            out.append(m.group(1))
    return out

def stats(campaign, folder, difficulty):
    rows = []
    for sid in scenario_ids(folder):
        env = WesnothEnv(campaign=campaign, difficulty=difficulty, scenario=sid, timeout=60)
        try:
            m = env.start()
            guard = 0
            while m.kind not in ("decision", "exit") and guard < 50:
                m = env.ack(); guard += 1
            if m.kind != "decision":
                rows.append({"scenario": sid, "note": f"no decision ({m.kind})"}); continue
            s = m.state
            st_map = s.get("map")
            s["fogged_set"] = s.get("fogged", [])
            full = render_observation(s, st_map)
            light = render_observation(s, st_map, include_map=False)
            rows.append({"scenario": sid, "max_turns": s["max_turns"], "units": len(s["units"]),
                         "recall": len(s["recall_list"]), "enemies_seen": len(s["enemies"]),
                         "map": f"{st_map['width']}x{st_map['height']}" if st_map else None,
                         "obs_chars_full": len(full), "obs_chars_no_map": len(light)})
        except Exception as e:
            rows.append({"scenario": sid, "note": f"error: {e}"[:120]})
        finally:
            env.close()
    return rows

if __name__ == "__main__":
    campaign, folder, diff = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rows = stats(campaign, folder, diff)
    out = Path(__file__).resolve().parent / f"stats_{campaign}_d{diff}.json"
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)
