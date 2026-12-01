#!/usr/bin/env bash
# Save run traces to the `runs` branch and republish the spectator data to the `spectator` branch.
#
#   scripts/ci_sync.sh STORE_WORKTREE SPECTATOR_WORKTREE [--every SECONDS]
#
# With --every it repeats until killed (the workflow runs it beside the game and stops it afterwards).
set -uo pipefail
cd "$(dirname "$0")/.."
STORE=$1; SPEC=$2; EVERY=${4:-0}
PY=${PYTHON:-python}
once() {
  git -C "$STORE" add -A
  if ! git -C "$STORE" diff --cached --quiet; then
    git -C "$STORE" commit -q -m "Save run traces"
    for i in 1 2 3 4; do
      git -C "$STORE" pull -q --rebase origin runs 2>/dev/null
      git -C "$STORE" push -q origin HEAD:runs && break; sleep $((2 ** i))
    done
  fi
  "$PY" scripts/list_runs.py "$STORE" > runs/spectate/ci_runs.txt
  if [ -s runs/spectate/ci_runs.txt ]; then
    PYTHON="$PY" bash scripts/publish_spectator.sh "$SPEC" . runs/spectate/ci_runs.txt >/dev/null || true
    git -C "$SPEC" add -A
    if ! git -C "$SPEC" diff --cached --quiet; then
      # The data is regenerated whole, so it goes on top of whatever the branch holds now.
      git -C "$SPEC" fetch -q origin spectator 2>/dev/null && git -C "$SPEC" reset -q --soft FETCH_HEAD
      git -C "$SPEC" add -A
      git -C "$SPEC" commit -q -m "Update spectator data"
      for i in 1 2 3 4; do git -C "$SPEC" push -q origin HEAD:spectator && break; sleep $((2 ** i)); done
    fi
  fi
}
mkdir -p runs/spectate
if [ "$EVERY" -gt 0 ]; then
  while true; do sleep "$EVERY"; once; done
else
  once
fi
