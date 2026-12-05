"""Reading finished runs out of a trace store into one record per run, for reports and the standings page."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

FINISHED = ("scenario_limit", "exit", "turn_cap", "max_decisions", "cost_cap", "refusal")   # the run is over for good
UNFINISHED = ("time_limit", "stalled", "crashed")                                              # it can still be resumed


@dataclass
class RunRecord:
    path: str
    track: str                  # "battle": one battle from its fixed start; "campaign": a whole campaign
    campaign: str
    scenario: str               # the battle (battle track) or the first scenario played (campaign)
    difficulty: int
    seed: int | None
    model: str
    effort: str | None
    vision: str
    dice: str
    finished: bool
    stop: str | None
    won: int = 0                # battle track: won the battle; campaign: completed the campaign
    scenarios_won: int = 0
    scenarios_played: int = 0
    turns_frac: float | None = None     # turns used / turn limit, in the battle (battle track, when won)
    units_lost: int | None = None
    value_lost: int | None = None
    trade: float | None = None
    luck: float = 0.0           # damage luck dealt minus taken, as fractions of what the odds predicted
    cost: float = 0.0
    decisions: int = 0
    resumes: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def arm(self) -> str:
        """What is being compared: the model and its settings."""
        bits = [self.model.split("/")[-1]] + ([self.effort] if self.effort else [])
        if self.vision not in ("off", None):
            bits.append(f"vision {self.vision}")
        return " ".join(bits)

    @property
    def item(self) -> str:
        return f"{self.campaign}/{self.scenario}/d{self.difficulty}"

    @property
    def pair_key(self) -> tuple:
        """Runs with the same key faced the same battle, seed and dice: compare them run by run."""
        return (self.item, self.seed, self.dice)


def load_run(path: Path) -> RunRecord | None:
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    start = next((r for r in rows if r.get("type") == "start"), None)
    if not start or start.get("match"):     # head-to-head matches are rated separately (scripts/ratings.py)
        return None
    s = rows[-1] if rows[-1].get("type") == "summary" else None
    pol = start.get("policy") or {}
    battle = bool(start.get("max_scenarios"))
    first = next((r["scenario"] for r in rows if r.get("type") == "scenario_start"), None)
    rec = RunRecord(path=str(path), track="battle" if battle else "campaign", campaign=start["campaign"],
                    scenario=start.get("start_scenario") or first or "?", difficulty=start.get("difficulty", 1),
                    seed=start.get("seed") or 1, model=pol.get("model") or pol.get("name") or "?",
                    effort=pol.get("reasoning_effort") or pol.get("effort"), vision=start.get("vision") or "off",
                    dice=start.get("dice") or "stream", finished=bool(s and s.get("stop_reason") in FINISHED),
                    stop=(s or {}).get("stop_reason"), resumes=sum(1 for r in rows if r.get("type") == "resume"),
                    decisions=sum(1 for r in rows if r.get("type") == "model"))
    rec.cost = sum((r.get("usage") or {}).get("cost_usd", 0.0) for r in rows if r.get("type") in ("model", "debrief"))
    if s:
        m = s.get("metrics") or {}
        rec.scenarios_won, rec.scenarios_played = s.get("scenarios_won") or 0, s.get("scenarios_played") or 0
        if battle:
            rec.won = int(rec.scenarios_won >= 1)
        elif "campaign_completed" in m:
            rec.won = int(bool(m["campaign_completed"]))
        else:       # older traces: the game exited straight after winning its last battle, having lost none
            ends = [r.get("result") for r in rows if r.get("type") == "scenario_end"]
            rec.won = int(s.get("stop_reason") == "exit" and bool(ends) and all(e == "victory" for e in ends))
        rec.units_lost, rec.value_lost, rec.trade = m.get("units_lost"), m.get("gold_value_lost"), m.get("trade_ratio")
        rec.luck = (m.get("luck_damage_dealt") or 0.0) - (m.get("luck_damage_taken") or 0.0)
        tu = s.get("turn_use") or []
        if battle and tu and tu[0][0] and tu[0][1] and rec.won:
            rec.turns_frac = tu[0][0] / tu[0][1]
        rec.cost = s.get("cost_usd") or rec.cost
    return rec


def archived(f: Path, store: str | Path) -> bool:
    """Runs kept for the record but out of the results: anything under a folder of the store named archive-*."""
    return any(part.startswith("archive-") for part in f.relative_to(store).parts[:-1])


def load_store(store: str | Path) -> list[RunRecord]:
    out = []
    for f in sorted(Path(store).rglob("*.jsonl")):
        if f.name.endswith((".replay.jsonl", ".trace.jsonl", ".cut.jsonl")) or archived(f, store):
            continue
        if (rec := load_run(f)) is not None:
            out.append(rec)
    return out
