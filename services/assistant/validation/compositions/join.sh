#!/bin/sh
# Runs the two compositions (X1, X2 of validation/SCENARIOS.md) with their two
# halves joined: the assistant (in its test container) and the app's page
# (under node, on this machine). Each step writes the file the next one reads
# (joined.py says what and why); nothing in joined/ is written by hand.
#
#   services/assistant/validation/compositions/join.sh
#
# Needs docker and node (>= 18). COMPOSE_PROJECT_NAME defaults to `val`.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
assistant="$here/../.."
app="$here/../../../../apps/proninv"
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-val}"

echo "1. the assistant releases the held cards  -> joined/x1.released.json, joined/x2.released.json"
(cd "$assistant" && docker compose run --rm -T assistant-test python validation/compositions/export_released.py)

echo "2. the app's page renders them; the table view's approval -> joined/x1.confirm.json"
(cd "$app" && X_JOIN_WRITE=1 node --test 'tests/ui/compositions/*.test.js')

echo "3. the assistant is sent that approval, twice"
(cd "$assistant" && docker compose run --rm -T assistant-test python -m pytest validation/compositions -q)
