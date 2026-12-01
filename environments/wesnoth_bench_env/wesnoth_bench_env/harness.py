"""The Wesnoth Bench game loop as a verifiers harness.

It runs in-process: the same loop as `scripts/run.py --policy openai` (native tool calls, memory
resets every `segment` decisions and at each scenario, notes, choices, debriefs), pointed at the
interception endpoint verifiers provides, so every model call lands in the trace. The engine's
summary goes on `trace.info["wesnoth"]` for scoring.
"""

import asyncio
import json
from pathlib import Path

import wesnoth_bench
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harness import Harness
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from wesnoth_bench.agent import OpenAICompatPolicy, RunConfig, run_campaign
from wesnoth_bench.env import find_binary

REPO = Path(wesnoth_bench.__file__).resolve().parent.parent


class WesnothHarnessConfig(HarnessConfig):
    segment: int = 40
    """Decisions between memory resets."""
    max_decisions: int = 3000
    """Model replies per campaign before the run stops."""
    max_tokens: int = 16000
    reasoning_effort: str | None = None
    """Passed as `reasoning_effort` when set."""


class WesnothHarness(Harness[WesnothHarnessConfig]):
    NEEDS_CONTAINER = False
    EXECUTES_CODE = False

    async def setup(self, runtime: Runtime) -> None:
        find_binary()       # fails early, with build instructions, if the engine is not built

    async def launch(self, ctx: ModelContext, trace: Trace, runtime: Runtime, endpoint: str, secret: str,
                     mcp_urls: dict[str, str], data: TaskData) -> ProgramResult:
        d = trace.task.data if hasattr(trace, "task") and hasattr(trace.task, "data") else data
        heldout = REPO / "heldout" / "campaigns"
        if d.heldout and not heldout.exists():
            raise RuntimeError("held-out campaigns are not fetched; run `python heldout/fetch.py`")
        cfg = RunConfig(campaign=d.campaign, difficulty=d.difficulty, seed=d.seed, segment=self.config.segment,
                        max_decisions=self.config.max_decisions, max_cost_usd=float("inf"),
                        addons_dir=str(heldout) if d.heldout else None, dice="keyed")
        policy = OpenAICompatPolicy(ctx.model, base_url=endpoint, api_key=secret, max_tokens=self.config.max_tokens,
                                    reasoning_effort=self.config.reasoning_effort)
        summary = await asyncio.to_thread(run_campaign, policy, cfg)
        trace.info["wesnoth"] = json.loads(json.dumps(summary))
        return ProgramResult(0, json.dumps(summary), "")
