#!/bin/bash
# Whether a call is in progress on the Mac, reported to the assistant as the
# host signal `call_active` that extensions/after_meeting.py reads (scenario P2
# of validation/SCENARIOS.md). The assistant runs in a container and has no
# signal for a call; this runs on the Mac, beside the app:
#
#     services/assistant/extensions/host/report-call.sh &
#
# It posts {"call_active": true|false} to POST /initiative/signals when the
# state changes, and again every REPEAT_SECONDS: the assistant keeps signals in
# memory, so one that restarted has to be told again. A post the assistant did
# not take, or answered with another value, is said once on stderr and tried
# again at the next round.
#
# How a call is told: CALL_PROBE is a command that succeeds while a call is on.
# The default knows one app: Zoom runs a process named CptHost for as long as a
# meeting lasts. Teams, Meet in a browser and FaceTime need a probe of their
# own.
#
# NOT RUN against a real call (2026-11-15): checked only with stub probes and
# a stub curl.
#
# Switches, of this script only: ASSISTANT_URL (http://127.0.0.1:8100),
# EVERY_SECONDS (5), REPEAT_SECONDS (60), CALL_PROBE ("pgrep -xq CptHost"),
# ONCE=1 (one round, then exit: 0 when the assistant took the signal).
set -u
URL="${ASSISTANT_URL:-http://127.0.0.1:8100}"
PROBE="${CALL_PROBE:-pgrep -xq CptHost}"
EVERY="${EVERY_SECONDS:-5}"
REPEAT="${REPEAT_SECONDS:-60}"

last="" told=0 refused=""
while :; do
  if sh -c "$PROBE" >/dev/null 2>&1; then state=true; else state=false; fi
  now=$(date +%s)
  if [ "$state" != "$last" ] || [ $((now - told)) -ge "$REPEAT" ]; then
    reply=$(curl -fsS -m 5 -X POST "$URL/initiative/signals" -H 'Content-Type: application/json' -d "{\"call_active\": $state}" 2>/dev/null)
    if printf '%s' "$reply" | grep -q "\"call_active\": *$state"; then
      last=$state told=$now refused=""
    else
      [ -z "$refused" ] && echo "report-call: $URL did not take call_active=$state; trying again every ${EVERY}s" >&2
      refused=1
    fi
  fi
  [ -n "${ONCE:-}" ] && { [ -z "$refused" ]; exit; }
  sleep "$EVERY"
done
