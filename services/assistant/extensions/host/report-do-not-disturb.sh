#!/bin/bash
# The Mac's do-not-disturb (Focus) state, reported to the assistant as the host
# signal `do_not_disturb` that extensions/do_not_disturb.py reads (scenario P4
# of validation/SCENARIOS.md). The assistant runs in a container and cannot
# see the Mac's Focus; this runs on the Mac, beside the app:
#
#     services/assistant/extensions/host/report-do-not-disturb.sh &
#
# It posts {"do_not_disturb": true|false} to POST /initiative/signals when the
# state changes, and again every REPEAT_SECONDS: the assistant keeps signals in
# memory, so one that restarted has to be told again. A post the assistant did
# not take, or answered with another value, is said once on stderr and tried
# again at the next round.
#
# How the state is read: a Focus that is on has a record in
# ~/Library/DoNotDisturb/DB/Assertions.json (macOS 12 and later; whatever runs
# this script needs Full Disk Access to read it). A file that cannot be read
# reports false and says so once.
#
# NOT RUN against a real Mac's Focus state (2026-11-15): written from the
# file's known layout and checked only with a stub file and a stub curl. A
# Focus a schedule switched on may be recorded elsewhere.
#
# Switches, of this script only: ASSISTANT_URL (http://127.0.0.1:8100),
# EVERY_SECONDS (5), REPEAT_SECONDS (60), DND_FILE (the file above),
# ONCE=1 (one round, then exit: 0 when the assistant took the signal).
set -u
URL="${ASSISTANT_URL:-http://127.0.0.1:8100}"
FILE="${DND_FILE:-$HOME/Library/DoNotDisturb/DB/Assertions.json}"
EVERY="${EVERY_SECONDS:-5}"
REPEAT="${REPEAT_SECONDS:-60}"

unreadable=""
is_on() {
  if [ ! -r "$FILE" ]; then
    [ -z "$unreadable" ] && echo "report-do-not-disturb: cannot read $FILE (Full Disk Access?): reporting false" >&2
    unreadable=1
    return 1
  fi
  local records
  records=$(plutil -extract data.0.storeAssertionRecords raw -o - "$FILE" 2>/dev/null) || return 1
  [ "${records:-0}" -gt 0 ] 2>/dev/null
}

last="" told=0 refused=""
while :; do
  if is_on; then state=true; else state=false; fi
  now=$(date +%s)
  if [ "$state" != "$last" ] || [ $((now - told)) -ge "$REPEAT" ]; then
    reply=$(curl -fsS -m 5 -X POST "$URL/initiative/signals" -H 'Content-Type: application/json' -d "{\"do_not_disturb\": $state}" 2>/dev/null)
    if printf '%s' "$reply" | grep -q "\"do_not_disturb\": *$state"; then
      last=$state told=$now refused=""
    else
      [ -z "$refused" ] && echo "report-do-not-disturb: $URL did not take do_not_disturb=$state; trying again every ${EVERY}s" >&2
      refused=1
    fi
  fi
  [ -n "${ONCE:-}" ] && { [ -z "$refused" ]; exit; }
  sleep "$EVERY"
done
