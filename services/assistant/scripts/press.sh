#!/usr/bin/env bash
# The button (09-10): one press -> one answer; press again -> the next.
#
#   scripts/press.sh            # recall press: memory is asked about what
#                               # is said after the press (GET /turns)
#   scripts/press.sh action "remind the designer to bring the prototype"
#
# Prints the card's text (or the reason there is none). The page at the UI
# picks the same card up through GET /queue, so a hotkey press shows there.
#
# Binding it to a key is host-side and not in a container: on macOS a
# Shortcuts "Run Shell Script" action with a keyboard shortcut, or a
# Hammerspoon hotkey, calling this script. A Raspberry Pi later is this
# same curl from a GPIO callback.
set -euo pipefail

ASSIST="${ASSISTANT_URL:-http://localhost:${ASSISTANT_HOST_PORT:-8100}}"
KIND="${1:-recall}"
REQUEST="${2:-}"

body=$(printf '{"kind":"%s"' "$KIND")
[ -n "$REQUEST" ] && body="$body,$(printf '"request":%s' "$(printf '%s' "$REQUEST" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')")"
body="$body}"

curl -fsS -X POST "$ASSIST/press" -H 'content-type: application/json' -d "$body" | python3 -c '
import json, sys
r = json.load(sys.stdin)
card, trace = r.get("card"), r.get("trace", {})
print(f"[{r.get(\"answer\", 0)} of {r.get(\"max_answers\", 3)}] " + (
    (card.get("text") or json.dumps(card.get("content"), ensure_ascii=False)) if card else (trace.get("reason") or "nothing")))
src = trace.get("transcript_source")
if src: print(f"  moment: {src}")
'
