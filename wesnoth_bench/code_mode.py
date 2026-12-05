"""Code-as-action mode: the model acts by writing Python against the game, instead of one tool call per command.

Every game command the code issues still goes through the harness (checked, carried out and logged as an
ordinary action row), so replay, resume, scoring and the viewer work unchanged. The code runs in a separate,
resource-limited process (wesnoth_bench/code_worker.py); what it defines persists between runs until the next
memory reset, when the session is restarted empty, the same as the conversation.
"""
from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORKER = Path(__file__).with_name("code_worker.py")
CODE_SECONDS = 30            # the model's own computing time per run; time the engine spends on commands is not counted
MAX_ACTIONS = 60             # game commands per run
MAX_QUERIES = 200            # queries per run

RUN_PYTHON_TOOL = {
    "name": "run_python",
    "description": "Run Python against the game. A `game` object issues commands: game.move(unit, x, y), "
                   "game.attack(unit, target, weapon=None), game.recruit(type, x, y), game.recall(unit, x, y), "
                   "game.use_menu_item(id, x=None, y=None), game.end_turn(), and queries game.state(), game.reach(unit), "
                   "game.enemy_reach(target), game.unit_info(unit=None, type=None), game.preview_attack(unit, target, "
                   "weapon=None, from_x=None, from_y=None). Each returns the game's answer as a dict. print() what you "
                   "want to see. Variables and functions you define persist until your next memory reset.",
    "input_schema": {"type": "object", "properties": {"code": {"type": "string", "description": "Python source"}},
                     "required": ["code"]},
}

CODE_NOTE = """

ACTING WITH CODE
In this game you act by writing Python with the run_python tool instead of calling one tool per command. The
`game` object has a method for each command (move, attack, recruit, recall, use_menu_item, end_turn) and each
query (state, reach, enemy_reach, unit_info, preview_attack); each returns the game's answer as a dict, with
"ok": false and an "error" if the game refused. Commands run in order as your code calls them. After
game.end_turn() (or when the scenario ends) further commands stop your code. Up to %d commands and %d
queries per run, and %d seconds of computing. print() what you want to read back. Helper functions and
variables you define stay available until your next memory reset; files, the network and other programs are
not available. update_notes works as before.""" % (MAX_ACTIONS, MAX_QUERIES, CODE_SECONDS)


def _limits():          # runs in the child before the worker starts
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (600, 610))                # backstop over a whole session
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))         # 1 GB
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))                  # no new processes
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))                  # no file writes
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    os.setsid()


# Off. The containment in code_worker.py is a Python audit hook inside the same process as the model's code, and an
# audit in December 2026 showed the code can switch it off (through game._call.__globals__) and then read any file or
# open sockets. Turn this back on only once the worker runs in an OS-level sandbox (its own user, no file system, no
# network). No published result used code mode.
ENABLED = False


class CodeSession:
    def __init__(self):
        if not ENABLED:
            raise RuntimeError("code mode is turned off: its sandbox can be escaped (see ENABLED in wesnoth_bench/code_mode.py)")
        self.proc = None

    def start(self):
        self.close()
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        self.tmp = tempfile.mkdtemp(prefix="wesnoth-code-")
        self.proc = subprocess.Popen([sys.executable, "-I", str(WORKER), str(p2c_r), str(c2p_w)], pass_fds=(p2c_r, c2p_w),
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     cwd=self.tmp, env={"PATH": "/usr/bin:/bin"}, preexec_fn=_limits)
        os.close(p2c_r); os.close(c2p_w)
        self.tx = os.fdopen(p2c_w, "w", buffering=1)
        self.rx_fd = c2p_r
        self.rx = os.fdopen(c2p_r, "r", buffering=1)

    def close(self):
        if self.proc is not None:
            try:
                self.tx.write(json.dumps({"op": "quit"}) + "\n"); self.tx.flush()
            except (OSError, ValueError):
                pass
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            for f in (self.tx, self.rx):
                try:
                    f.close()
                except OSError:
                    pass
            self.proc = None

    def _read(self, budget: float):
        """Next message from the worker, or None if it used up its computing time or died."""
        t0 = time.monotonic()
        ready, _, _ = select.select([self.rx_fd], [], [], max(0.0, budget))
        line = self.rx.readline() if ready else ""
        return (json.loads(line) if line else None), time.monotonic() - t0

    def run(self, code: str, handle) -> tuple[str, str | None]:
        """Run code; handle(name, args) carries out one game call and returns its value or raises StopCode."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self.tx.write(json.dumps({"op": "run", "code": code}) + "\n"); self.tx.flush()
        budget = CODE_SECONDS
        while True:
            msg, spent = self._read(budget)
            budget -= spent
            if msg is None:
                self.close()
                return "", (f"Your code used more than {CODE_SECONDS} seconds of computing and was stopped. "
                            "Its variables and functions are gone.")
            if msg.get("op") == "done":
                return msg.get("stdout") or "", msg.get("error")
            if msg.get("op") == "call":
                try:
                    reply = {"value": handle(msg.get("name"), msg.get("args") or {})}
                except StopCode as e:
                    reply = {"stop": str(e)}
                self.tx.write(json.dumps(reply) + "\n"); self.tx.flush()


class StopCode(Exception):
    pass
