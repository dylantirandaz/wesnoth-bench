#!/usr/bin/env bash
# Publish the spectator data to the `spectator` branch, and save run traces to the `runs` branch.
#
#   scripts/ci_sync.sh STORE_WORKTREE SPECTATOR_WORKTREE [--every SECONDS] [--save-every SECONDS] [--no-publish]
#
# With --every it repeats until stopped with SIGTERM (the workflow runs it beside the game, then kills it and waits):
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
  # Each save is a commit built from a private index on top of the branch as it is right now, then pushed.
  # The game keeps writing its trace while this runs, so nothing here touches the working tree, the real
  # index or HEAD: a pull --rebase once refused (the game had written since the commit), then stopped halfway
  # (the game wrote a file the rebase was rewriting), and every later save failed; a finished match was lost
  # (December 2026). Saved: every file this job added or changed since checkout, over what other jobs saved.
  local g=(git -C "$STORE") idx i tip tree commit= list
  list=$(mktemp); idx=$(mktemp -u)
  { "${g[@]}" diff --name-only -z HEAD; "${g[@]}" ls-files -z -o --exclude-standard; } | sort -zu > "$list"
  if [ ! -s "$list" ]; then rm -f "$list"; return 0; fi
  for i in 1 2 3 4 5 6 7 8; do
    rm -f "$idx"
    if "${g[@]}" fetch -q origin runs && tip=$("${g[@]}" rev-parse FETCH_HEAD) \
        && GIT_INDEX_FILE=$idx "${g[@]}" read-tree "$tip" \
        && GIT_INDEX_FILE=$idx "${g[@]}" add -A --pathspec-from-file="$list" --pathspec-file-nul \
        && tree=$(GIT_INDEX_FILE=$idx "${g[@]}" write-tree); then
      if [ "$tree" = "$("${g[@]}" rev-parse "$tip^{tree}")" ]; then commit=$tip; break; fi    # nothing new
      commit=$("${g[@]}" commit-tree "$tree" -p "$tip" -m "Save run traces") \
        && "${g[@]}" push -q origin "$commit:refs/heads/runs" && break
    fi
    commit=
    sleep $(( (RANDOM % 5) + 2 * i ))      # another job saved first: build again on top of theirs
  done
  rm -f "$idx" "$list"
  if [ -z "$commit" ]; then
    echo "::error::could not save the traces to the runs branch; the job's artifact has a copy" >&2
    return 1
  fi
  # Once the game is over, catch the store up with what other jobs saved (for the standings and the publish).
  if [ "${1:-}" = final ]; then "${g[@]}" reset -q "$commit" && "${g[@]}" checkout -q -- .; fi
}

# The standings: the benchmark report, degradation curves and head-to-head ratings over every run in the store.
# Computed at the save cadence, not every publish, so they never slow the live feed; deterministic, so unchanged
# runs give unchanged files and no new commit.
standings() {
  [ "$PUBLISH" -eq 1 ] || return 0
  mkdir -p runs/spectate/standings
  "$PY" scripts/bench_report.py "$STORE" --json runs/spectate/standings/standings.json >/dev/null 2>&1 || true
  "$PY" scripts/degradation.py "$STORE" --json runs/spectate/standings/degradation.json >/dev/null 2>&1 || true
  # The published head-to-head standings are the canonical run's (suites/h2h-canonical-v4.json) once it exists.
  if [ -d "$STORE/canon-v4" ] && [ -f suites/h2h-canonical-v4.json ]; then
    "$PY" scripts/ratings.py "$STORE/canon-v4" --harness 4 --suite suites/h2h-canonical-v4.json \
      --json runs/spectate/standings/ratings.json >/dev/null 2>&1 || true
  else
    "$PY" scripts/ratings.py "$STORE" --json runs/spectate/standings/ratings.json >/dev/null 2>&1 || true
  fi
}

publish() {
  [ "$PUBLISH" -eq 1 ] || return 0
  "$PY" scripts/list_runs.py "$STORE" > runs/spectate/ci_runs.txt
  [ -s runs/spectate/ci_runs.txt ] || return 0
  PYTHON="$PY" bash scripts/publish_spectator.sh "$SPEC" . runs/spectate/ci_runs.txt >/dev/null || return 0
  [ -s "$SPEC/data/runs.json" ] || return 0      # never publish a site without its run list
  cp runs/spectate/standings/*.json "$SPEC/data/" 2>/dev/null || true      # computed by standings(), below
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
  standings
  # Stop only between steps. Killed outright, bash would leave a git pull or push running on its own, and the
  # workflow's final save would then race it on the same repository (a lost trace, December 2026).
  stop=
  trap 'stop=1' TERM INT
  while [ -z "$stop" ]; do
    sleep "$EVERY" & wait $!          # a trapped signal ends `wait` at once; a running git finishes first
    [ -n "$stop" ] && break
    publish
    if [ $(( $(date +%s) - last_save )) -ge "$SAVE_EVERY" ]; then save; standings; last_save=$(date +%s); fi
  done
else
  save final; status=$?
  standings
  publish
  exit $status
fi
