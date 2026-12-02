"""Runs a model's Python for the code-as-action mode, in its own process (started by code_mode.CodeSession).

The model's code gets a `game` object whose methods are the game's commands; each call goes to the harness over
a private pipe and is carried out (and checked, and logged) exactly as a tool call would be. Variables and
functions the code defines persist between runs until the session ends (the harness ends it at each memory
reset). print() output is captured and returned to the model.

Containment, layered: the parent sets resource limits (CPU, memory, no new processes, no file writes) before
this starts, and an audit hook here refuses files outside the Python install, sockets, subprocesses and native
code. Python cannot be sandboxed perfectly; run code mode on disposable machines (CI runners).
"""
import contextlib, io, json, os, sys, traceback

PROTO_IN, PROTO_OUT = int(sys.argv[1]), int(sys.argv[2])
_rx = os.fdopen(PROTO_IN, "r", buffering=1)
_tx = os.fdopen(PROTO_OUT, "w", buffering=1)
_send = lambda msg: (_tx.write(json.dumps(msg) + "\n"), _tx.flush())
_recv = lambda: json.loads(_rx.readline() or '{"op": "quit"}')

# ---- containment: refuse what game-playing code has no use for
_PY_ROOTS = tuple({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.__file__))})
_BLOCKED_MODULES = {"socket", "_socket", "ssl", "subprocess", "_posixsubprocess", "multiprocessing", "ctypes", "_ctypes",
                    "pty", "fcntl", "resource", "signal", "urllib", "http", "ftplib", "smtplib", "asyncio"}


def _guard(event, args):
    if event == "open":
        path, mode = args[0], args[1] if len(args) > 1 else "r"
        if isinstance(path, int):
            return
        writing = any(c in str(mode or "") for c in "wax+")
        if writing or not os.path.realpath(str(path)).startswith(_PY_ROOTS):
            raise PermissionError(f"code mode: file access is not allowed ({path})")
    elif event == "import" and args[0].split(".")[0] in _BLOCKED_MODULES:
        raise ImportError(f"code mode: module {args[0]} is not allowed")
    elif event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.kill",
                           "os.system", "ctypes.", "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod",
                           "os.chdir", "shutil.", "os.putenv", "os.unsetenv")):
        raise PermissionError(f"code mode: {event} is not allowed")


import json as _json, math, random, re, itertools, collections, functools, heapq, statistics   # noqa: E401  (preloaded for the model)
sys.addaudithook(_guard)     # from here on, permanently


class GameStop(Exception):
    """The turn or the scenario ended: no more commands in this run."""


class Game:
    """The game, as Python. Methods return the game's answer as a dict (with "ok": False and an "error" if it
    refused). After end_turn, or once the scenario ends, further commands raise GameStop."""

    def _call(self, name, **args):
        _send({"op": "call", "name": name, "args": {k: v for k, v in args.items() if v is not None}})
        reply = _recv()
        if reply.get("stop"):
            raise GameStop(reply["stop"])
        return reply.get("value")

    def state(self):
        """The current visible state: units, enemies, villages, gold, turn, objectives, map rows."""
        return self._call("state")

    def move(self, unit, x, y): return self._call("move", unit=unit, x=x, y=y)
    def attack(self, unit, target, weapon=None): return self._call("attack", unit=unit, target=target, weapon=weapon)
    def recruit(self, type, x, y): return self._call("recruit", type=type, x=x, y=y)
    def recall(self, unit, x, y): return self._call("recall", unit=unit, x=x, y=y)
    def use_menu_item(self, id, x=None, y=None): return self._call("use_menu_item", id=id, x=x, y=y)
    def end_turn(self): return self._call("end_turn")
    def reach(self, unit): return self._call("reach", unit=unit)
    def enemy_reach(self, target): return self._call("enemy_reach", target=target)
    def unit_info(self, unit=None, type=None): return self._call("unit_info", unit=unit, type=type)
    def preview_attack(self, unit, target, weapon=None, from_x=None, from_y=None):
        return self._call("preview_attack", unit=unit, target=target, weapon=weapon, from_x=from_x, from_y=from_y)


namespace = {"__name__": "__wesnoth__", "game": Game(), "GameStop": GameStop, "json": _json, "math": math,
             "random": random, "re": re, "itertools": itertools, "collections": collections, "functools": functools,
             "heapq": heapq, "statistics": statistics}
OUT_LIMIT = 6000

while True:
    msg = _recv()
    if msg.get("op") != "run":
        break
    buf, error = io.StringIO(), None
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(msg["code"], "<your code>", "exec"), namespace)
    except GameStop as e:
        buf.write(f"\n[stopped: {e}]")
    except BaseException:     # the model's own errors are reported back to it, never fatal here
        tb = traceback.format_exc().splitlines()
        error = "\n".join([tb[0]] + [l for l in tb[1:] if "<your code>" in l or not l.startswith("  File")][-8:])
    out = buf.getvalue()
    if len(out) > OUT_LIMIT:
        out = out[:OUT_LIMIT // 2] + f"\n... ({len(out) - OUT_LIMIT} characters cut) ...\n" + out[-OUT_LIMIT // 2:]
    _send({"op": "done", "stdout": out, "error": error})
