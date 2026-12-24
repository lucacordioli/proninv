#!/usr/bin/env bash
# What the transcription pipeline is doing right now, and whether it is
# keeping up. Read-only: it starts nothing and changes nothing.
#
#   scripts/transcription-report.sh            # one snapshot
#   scripts/transcription-report.sh 1800 60    # watch for 30 min, sample every 60 s
#
# The numbers that matter. Baseline measured 2026-09-22, before the batch
# change: mode realtime, 4,346 pending, oldest 31 h and growing a second
# every second, 18% of arriving chunks transcribed, screenpipe at 113% CPU.
#
#   mode      must read "batch"
#   pending   must be flat or FALLING, not climbing
#   oldest    must stop tracking the clock
#   received / completed   compare the deltas between samples; keeping up
#                          means completed grows about as fast as received
#   cpu       well under 100% sustained, idle between sweeps
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SUPPORT="${PRONINV_SUPPORT:-$HOME/Library/Application Support/proninv}"
KEY="$(cat "$SUPPORT/state/screenpipe-api-key" 2>/dev/null || true)"
PORT="${SCREENPIPE_PORT:-3030}"
DURATION="${1:-0}"
EVERY="${2:-30}"

snapshot() {
  curl -s -m 8 -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/health" \
    | python3 "$HERE/transcription-report.py"
}

if [ "$DURATION" = "0" ]; then snapshot; exit 0; fi
END=$(( $(date +%s) + DURATION ))
echo "watching for ${DURATION}s, every ${EVERY}s -- pending must fall, not climb"
while [ "$(date +%s)" -lt "$END" ]; do snapshot || true; sleep "$EVERY"; done
