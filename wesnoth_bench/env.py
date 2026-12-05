"""Python side of Wesnoth Bench: starts a headless Wesnoth and talks to the agent bridge.

The patched engine (see patches/) exposes wesnoth.agent_exchange(): each call writes one
JSON line to the OUT fifo and blocks for one line on the IN fifo. The Lua stage
(data/ai/lua/wesnoth_bench_stage.lua) uses it once per decision; scenario hooks
(data/lua/wesnoth_bench.lua) use it to report victories and defeats.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WESNOTH_SRC = REPO_ROOT / "wesnoth"


def find_binary() -> Path:
    for p in (WESNOTH_SRC / "wesnoth", WESNOTH_SRC / "build" / "wesnoth"):
        if p.exists():
            return p
    raise FileNotFoundError("wesnoth binary not found; build it first (see README)")


@dataclass
class Message:
    """One message from the engine."""
    kind: str                 # "decision", "scenario_end", "time_over", "exit"
    raw: dict = field(default_factory=dict)

    @property
    def state(self) -> dict | None:
        return self.raw.get("state")

    @property
    def last_result(self) -> dict | None:
        return self.raw.get("last_result")


class WesnothEnv:
    """A headless Wesnoth campaign (or multiplayer game) driven over two fifos."""

    def __init__(self, campaign: str | None = None, difficulty: int = 2, scenario: str | None = None,
                 mp_scenario: str | None = None, mp_args: list[str] | None = None,
                 seed: int | None = None, load_save: str | None = None, extra_args: list[str] | None = None,
                 timeout: float = 120.0, baseline_ai: str | None = None, addons_dir: str | Path | None = None,
                 debug: bool = False, spectate: bool = False, data_dir: str | Path | None = None,
                 dice: str = "stream", aliases: str = "shared"):
        self.campaign = campaign
        self.difficulty = difficulty
        self.scenario = scenario
        self.mp_scenario = mp_scenario
        self.mp_args = mp_args or []
        self.seed = seed
        self.load_save = load_save
        self.extra_args = extra_args or []
        self.timeout = timeout
        self.baseline_ai = baseline_ai      # e.g. "ai/ais/ai_default_rca.cfg": the game's own AI plays instead
        self.debug = debug                  # enables the __debug_* commands; harness self-tests only
        self.spectate = spectate            # streams full game state for the spectator viewer; the model never sees it
        # "keyed": random draws tied to what they are for (each hit roll a hash of the attack, each scenario's
        # draws restarting from the seed), so games that diverge still share dice. "stream": the original order.
        if dice not in ("stream", "keyed"):
            raise ValueError(f"dice must be 'stream' or 'keyed', not {dice!r}")
        self.dice = dice
        # Unit names the agent sees: "shared", one sequence for the whole game (campaigns, and head-to-head games from
        # before harness version 5); "per_side", each agent side its own (wesnoth_bench_alias.lua).
        if aliases not in ("shared", "per_side"):
            raise ValueError(f"aliases must be 'shared' or 'per_side', not {aliases!r}")
        self.aliases = aliases
        self.data_dir = Path(data_dir) if data_dir else WESNOTH_SRC
        self.tmp = Path(tempfile.mkdtemp(prefix="wesnoth-bench-"))
        self.userdata = self.tmp / "userdata"
        self.userdata.mkdir()
        if addons_dir:
            # Make add-on campaigns (the held-out set) available to this run: one symlink per add-on folder.
            target = self.userdata / "data" / "add-ons"
            target.mkdir(parents=True)
            for d in Path(addons_dir).iterdir():
                if d.is_dir():
                    (target / d.name).symlink_to(d.resolve())
        self.fifo_out = self.tmp / "agent_out"   # engine writes, we read
        self.fifo_in = self.tmp / "agent_in"     # we write, engine reads
        os.mkfifo(self.fifo_out)
        os.mkfifo(self.fifo_in)
        self.proc: subprocess.Popen | None = None
        self.reader = None
        self.writer = None
        self.log_path = self.tmp / "engine.log"
        self.done = False
        self.exit_code: int | None = None
        self.transcript: list[dict] = []

    # ---- lifecycle ----

    def _args(self) -> list[str]:
        binary = find_binary()
        args = [str(binary), "--data-dir", str(self.data_dir), "--userdata-dir", str(self.userdata),
                "--nogui", "--nosound", "--exit-at-end", "--log-error=all"]
        if self.load_save:
            args += ["--load", self.load_save]
        elif self.campaign:
            args += ["--campaign", self.campaign, "--campaign-difficulty", str(self.difficulty)]
            if self.scenario:
                args += ["--campaign-scenario", self.scenario]
        else:
            args += ["--multiplayer"]
            if self.mp_scenario:
                args += ["--scenario", self.mp_scenario]
            args += self.mp_args
        if self.seed is not None:
            args += ["--rng-seed", str(self.seed)]
        return args + self.extra_args

    def start(self) -> Message:
        # Bench switches come only from this object, never from the caller's shell environment.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("WESNOTH_BENCH_", "WESNOTH_AGENT_"))}
        env["WESNOTH_AGENT_OUT"] = str(self.fifo_out)
        env["WESNOTH_AGENT_IN"] = str(self.fifo_in)
        if self.baseline_ai:
            env["WESNOTH_BENCH_BASELINE"] = self.baseline_ai
        if self.debug:
            env["WESNOTH_BENCH_DEBUG"] = "1"
        if self.spectate:
            env["WESNOTH_BENCH_SPECTATE"] = "1"
        if self.aliases == "per_side":
            env["WESNOTH_BENCH_ALIAS"] = "per_side"
        if self.seed is not None:
            # Seeds the engine's other random sources (unit traits, names) so a seed replays the same game.
            env["WESNOTH_BENCH_SEED"] = str(self.seed)
            if self.dice == "keyed":
                env["WESNOTH_BENCH_DICE"] = "keyed"
        # Each run gets its own preferences and cache folders. Shared ones let one run's saved
        # preferences or cached game data (built with a different add-on set) leak into another.
        env["XDG_CONFIG_HOME"] = str(self.tmp / "config")
        env["XDG_CACHE_HOME"] = str(self.tmp / "cache")
        env.setdefault("SDL_VIDEODRIVER", "dummy")
        env.setdefault("SDL_AUDIODRIVER", "dummy")
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self._args(), stdout=self._log, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(self.tmp))
        # Open order mirrors the engine: it opens OUT for writing, then IN for reading.
        opened = {}

        def open_pipes():
            opened["r"] = open(self.fifo_out, "r", encoding="utf-8")
            opened["w"] = open(self.fifo_in, "w", encoding="utf-8")

        t = threading.Thread(target=open_pipes, daemon=True)
        t.start()
        t.join(self.timeout)
        if t.is_alive() or "w" not in opened:
            code = self.proc.poll()
            self._kill_waiters()
            raise RuntimeError(f"engine did not connect (exit code {code}); log: {self.log_path}\n"
                               + self.log_tail())
        self.reader, self.writer = opened["r"], opened["w"]
        return self.read()

    def _kill_waiters(self):
        # Unblock a thread stuck opening a fifo by opening the other end ourselves.
        for path, mode in ((self.fifo_out, os.O_WRONLY), (self.fifo_in, os.O_RDONLY)):
            try:
                fd = os.open(path, mode | os.O_NONBLOCK)
                os.close(fd)
            except OSError:
                pass
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def log_tail(self, n: int = 30) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def close(self):
        for f in (self.writer, self.reader):
            try:
                if f:
                    f.close()
            except OSError:
                pass
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        try:
            self._log.close()
        except Exception:
            pass

    def cleanup(self):
        self.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- protocol ----

    def read(self) -> Message:
        line = self.reader.readline()
        if not line:
            self.done = True
            self.exit_code = self.proc.wait(timeout=30) if self.proc else None
            return Message("exit", {"exit_code": self.exit_code})
        raw = json.loads(line)
        self.transcript.append({"dir": "in", "kind": raw.get("type")})
        return Message(raw.get("type", "unknown"), raw)

    def send(self, cmd: dict) -> Message:
        """Send one command (or an acknowledgement) and return the next engine message."""
        if self.done:
            raise RuntimeError("engine has exited")
        try:
            self.writer.write(json.dumps(cmd) + "\n")
            self.writer.flush()
        except BrokenPipeError:
            self.done = True
            return Message("exit", {"exit_code": self.proc.poll()})
        self.transcript.append({"dir": "out", "cmd": cmd.get("cmd")})
        return self.read()

    def ack(self) -> Message:
        return self.send({"cmd": "ack"})
