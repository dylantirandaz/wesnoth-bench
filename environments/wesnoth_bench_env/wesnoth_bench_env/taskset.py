"""Wesnoth Bench tasks: one task per (campaign, seed). The game engine scores every rollout.

The default task list is the held-out set (community campaigns with no public trace before
mid-2026; fetch them with `python heldout/fetch.py`). Set `campaigns` to play mainline ones.
"""

import verifiers.v1 as vf

HELDOUT = ["Where_the_Waters_Fell", "Not_Born_to_Die", "The_Forgotten_Frontier", "Afatsumun_Yolu",
           "Blossom_Autumn_Moon"]


class WesnothData(vf.TaskData):
    campaign: str
    difficulty: int
    seed: int
    heldout: bool


class WesnothTask(vf.Task[WesnothData]):
    def _summary(self, trace: vf.Trace) -> dict:
        summary = trace.info.get("wesnoth")
        if not summary:
            # The harness records the engine's summary; without it the game did not run.
            raise RuntimeError("no Wesnoth summary on the trace; the game did not complete")
        return summary

    @vf.reward
    async def scenarios_won(self, trace: vf.Trace) -> float:
        return float(self._summary(trace)["scenarios_won"])

    @vf.metric
    async def campaign_stats(self, trace: vf.Trace) -> dict[str, float]:
        s = self._summary(trace)
        regret = s.get("mean_attack_regret")
        return {
            "scenarios_played": float(s["scenarios_played"]),
            "own_deaths": float(s["own_deaths"]),
            "kills": float(s["kills"]),
            "attacks": float(s["attacks"]),
            "mean_attack_regret": float(regret) if regret is not None else 0.0,
            "decisions": float(s["decisions"]),
            "forced_end_turns": float(s["forced_end_turns"]),
            "turn_capped": float(s["stop_reason"] == "turn_cap"),
            "hit_decision_cap": float(s["stop_reason"] == "max_decisions"),
        }


class WesnothConfig(vf.TasksetConfig):
    campaigns: list[str] = HELDOUT
    """Campaign ids. Held-out ones are loaded from heldout/campaigns."""
    difficulty: int = 1
    """1-based difficulty level, as the campaign defines them."""
    seeds: int = 1
    """Seeds per campaign (1, 2, ...). The same seed replays the same game, enemy AI included."""


class WesnothTaskset(vf.Taskset[WesnothTask, WesnothConfig]):
    def load(self) -> list[WesnothTask]:
        tasks = []
        for campaign in self.config.campaigns:
            for seed in range(1, self.config.seeds + 1):
                tasks.append(WesnothTask(
                    WesnothData(
                        id=f"{campaign}/d{self.config.difficulty}/s{seed}",
                        name=f"{campaign} (difficulty {self.config.difficulty}, seed {seed})",
                        prompt=f"Play the Wesnoth campaign {campaign}.",
                        campaign=campaign, difficulty=self.config.difficulty, seed=seed,
                        heldout=campaign in HELDOUT,
                    ),
                    self.config.task,
                ))
        return tasks
