#!/usr/bin/env bash
# Publish the spectator data to the `spectator` branch, and save run traces to the `runs` branch.
#
#   scripts/ci_sync.sh STORE_WORKTREE SPECTATOR_WORKTREE [--every SECONDS] [--save-every SECONDS] [--no-publish]
#
# With --every it repeats until killed (the workflow runs it beside the game and stops it afterwards):
# spectator data every SECONDS (default 15), traces every --save-every seconds (default 120).
# The spectator branch holds one commit, replaced on each publish: it is generated data, and keeping
# a history of it would grow the repository by megabytes an hour.
set -uo pipefail
cd "$(dirname "$0")/.."
STORE=$1; SPEC=$2; shift 2
EVERY=0; SAVE_EVERY=120; PUBLISH=1
while [ $# -gt 0 ]; do
  case $1 in --every) EVERY=$2; shift;; --save-every) SAVE_EVERY=$2; shift;; --no-publish) PUBLISH=0;; esac
  shift
done
PY=${PYTHON:-python}

save() {
  git -C "$STORE" add -A
  if ! git -C "$STORE" diff --cached --quiet; then
    git -C "$STORE" commit -q -m "Save run traces"
    for i in 1 2 3 4; do
      git -C "$STORE" pull -q --rebase origin runs 2>/dev/null
      git -C "$STORE" push -q origin HEAD:runs && break; sleep $((2 ** i))
    done
  fi
}

publish() {
  [ "$PUBLISH" -eq 1 ] || return 0
  "$PY" scripts/list_runs.py "$STORE" > runs/spectate/ci_runs.txt
  [ -s runs/spectate/ci_runs.txt ] || return 0
  PYTHON="$PY" bash scripts/publish_spectator.sh "$SPEC" . runs/spectate/ci_runs.txt >/dev/null || return 0
  [ -s "$SPEC/data/runs.json" ] || return 0      # never publish a site without its run list
  git -C "$SPEC" add -A
  if ! git -C "$SPEC" diff --cached --quiet; then
    local commit
    commit=$(git -C "$SPEC" commit-tree "$(git -C "$SPEC" write-tree)" -m "Spectator data")
    for i in 1 2 3; do
      git -C "$SPEC" push -q -f origin "$commit:refs/heads/spectator" && break; sleep $((2 ** i))
    done
    git -C "$SPEC" reset -q --soft "$commit"
    if [ -n "${WESNOTH_BELL:-}" ]; then      # optional doorbell: tell open viewers new data is up
      "$PY" scripts/ring.py "$WESNOTH_BELL" "$commit" >/dev/null 2>&1 || true
    fi
  fi
}

mkdir -p runs/spectate
if [ "$EVERY" -gt 0 ]; then
  last_save=$(date +%s)
  while true; do
    sleep "$EVERY"
    publish
    if [ $(( $(date +%s) - last_save )) -ge "$SAVE_EVERY" ]; then save; last_save=$(date +%s); fi
  done
else
  save
  publish
fi
