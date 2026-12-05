#!/usr/bin/env bash
# Rebuild the spectator viewer and publish it to a static site folder (e.g. a GitHub Pages repo).
#
#   scripts/publish_spectator.sh SITE_REPO SUBDIR RUNS_FILE [--push] [--watch SECONDS]
#
# RUNS_FILE has one run per line:  label|trace.jsonl
# Runs still in progress follow their live spectator stream if this machine is playing them, else they are
# re-recorded from their trace whenever it changes.
# With --watch it repeats until no listed run is still in progress.
set -euo pipefail
cd "$(dirname "$0")/.."
SITE=$1; SUB=$2; RUNS=$3; shift 3
PUSH=0; WATCH=0
while [ $# -gt 0 ]; do
  case $1 in --push) PUSH=1;; --watch) WATCH=$2; shift;; esac
  shift
done
PY=${PYTHON:-python}
OUT=$(mktemp -d)
pass() {
  local specs=() live=0
  while IFS='|' read -r label trace; do
    [ -z "$label" ] && continue
    local id; id=$(echo "$label" | tr 'A-Z' 'a-z' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')
    local spect="runs/spectate/$id.jsonl" snap="runs/spectate/$id.trace.jsonl"
    # A run being played on this machine writes its own spectator stream (scripts/ci_play.py puts it here).
    local stream; stream="runs/live/$(basename "$(dirname "$trace")")/$(basename "$trace")"
    local fresh="$spect.live"
    [ -s "$stream" ] && cp -p "$stream" "$fresh"  # stream before trace, so the trace is never behind it; -p keeps the time
    cp -p "$trace" "$snap"
    local running=0
    if ! tail -1 "$snap" | grep -q '"type": "summary"'; then running=1; live=1; fi
    local sum; sum=$(sha1sum "$snap" | cut -d' ' -f1)
    # Use the stream once it has caught up with the trace (a resumed run replays its start first).
    if [ -s "$stream" ] && $PY scripts/stream_caught_up.py "$fresh" "$snap"; then
      mv "$fresh" "$spect"; echo "$sum" > "$spect.src"
    # Otherwise re-record whenever the trace changed since the last recording (a finished run's last moves included).
    elif [ ! -s "$spect" ] || [ "$(cat "$spect.src" 2>/dev/null)" != "$sum" ]; then
      if head -c 4000 "$snap" | grep '"match": {' >/dev/null; then     # a head-to-head game
        $PY scripts/replay_match.py "$snap" --spectate "$spect" >/dev/null && echo "$sum" > "$spect.src"
      else
        $PY scripts/replay.py "$snap" --spectate "$spect" >/dev/null && echo "$sum" > "$spect.src"
      fi
    fi
    specs+=("$label=$spect:$snap")
  done < "$RUNS"
  rm -rf "$OUT"/*
  # `set -e` does not apply inside a function called from `if`, so check: a failed bundle must not replace the site.
  if ! $PY scripts/spectator_bundle.py "$OUT" "${specs[@]}" || [ ! -s "$OUT/data/runs.json" ]; then
    echo "spectator bundle failed; the site is left as it was" >&2
    return 2
  fi
  mkdir -p "$SITE/$SUB"
  rm -rf "$SITE/$SUB/data" "$SITE/$SUB/images"
  { echo '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="color-scheme" content="dark"></head><body>'
    cat viewer/index.html; echo '</body></html>'; } > "$SITE/$SUB/index.html"
  cp -r "$OUT/data" "$OUT/images" "$SITE/$SUB/"
  if [ $PUSH -eq 1 ]; then
    git -C "$SITE" add "$SUB"
    if ! git -C "$SITE" diff --cached --quiet; then
      git -C "$SITE" commit -q -m "Wesnoth Bench spectator: update replays"
      for i in 1 2 3 4; do git -C "$SITE" -c push.negotiate=true push -q origin HEAD 2>/dev/null && break; sleep $((2 ** i)); done
    fi
  fi
  return $live
}
while true; do
  rc=0; pass || rc=$?
  [ $rc -eq 0 ] && exit 0                       # nothing still playing
  [ $rc -eq 2 ] && [ "$WATCH" -eq 0 ] && exit 2  # the bundle failed
  [ "$WATCH" -gt 0 ] || exit 0
  sleep "$WATCH"
done
