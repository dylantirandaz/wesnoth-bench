#!/usr/bin/env bash
# Rebuild the spectator viewer and publish it to a static site folder (e.g. a GitHub Pages repo).
#
#   scripts/publish_spectator.sh SITE_REPO SUBDIR RUNS_FILE [--push] [--watch SECONDS]
#
# RUNS_FILE has one run per line:  label|trace.jsonl
# Runs still in progress are re-recorded from their trace on every pass, so the page follows them live.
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
    cp "$trace" "$snap"
    local running=0
    if ! tail -1 "$snap" | grep -q '"type": "summary"'; then running=1; live=1; fi
    # Re-record whenever the trace changed since the last recording (a finished run's last moves included).
    local sum; sum=$(sha1sum "$snap" | cut -d' ' -f1)
    if [ ! -s "$spect" ] || [ "$(cat "$spect.src" 2>/dev/null)" != "$sum" ]; then
      $PY scripts/replay.py "$snap" --spectate "$spect" >/dev/null && echo "$sum" > "$spect.src"
    fi
    specs+=("$label=$spect:$snap")
  done < "$RUNS"
  rm -rf "$OUT"/*
  $PY scripts/spectator_bundle.py "$OUT" "${specs[@]}"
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
  if pass; then exit 0; fi
  [ "$WATCH" -gt 0 ] || exit 0
  sleep "$WATCH"
done
