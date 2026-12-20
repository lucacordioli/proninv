#!/usr/bin/env bash
# The clean-Mac check of a built proninv.app: a fresh support dir, capture
# off, wait for memory-api and the assistant, one scripted press on a course
# context must yield a card, then a SIGTERM must leave no service behind.
#
#   scripts/smoke-bundle.sh [path/to/proninv.app]     # default: the last build
#   SMOKE_PRESS_MODEL=azure/gpt-5-nano scripts/smoke-bundle.sh   # press on the cloud model (default: local qwen3:8b, no cost)
#   SMOKE_ACTIONS=1 ...                                          # also an action proposal → confirm → dry-run executor (one more press)
#
# The app runs headless (no window) and with PRONINV_SKILLS_DRY_RUN=1: a confirmed proposal prepares
# its AppleScript and reports it instead of opening Calendar/Mail/Notes.
#
# Runs the bundle's own binaries and Python; nothing from the repository
# except the press context. The user's real support dir is never touched.
# With a local press model the answer takes minutes and may find nothing:
# the check is that the assistant answers the press, with a card or a reason.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
APP="${1:-$HERE/target/release/bundle/macos/proninv.app}"
BIN="$APP/Contents/MacOS/proninv"
[ -x "$BIN" ] || { echo "no app at $APP" >&2; exit 1; }
SUPPORT="$(mktemp -d /tmp/proninv-smoke.XXXXXX)"
echo "[smoke] support dir $SUPPORT"
PRESS="${SMOKE_PRESS_MODEL:-ollama_chat/qwen3:8b}"
cat > "$SUPPORT/settings.json" <<JSON
{"version": 2, "capture": {"screen": false, "audio_mic": false, "audio_system": false}, "memory": {"writing": true, "retention_days": 30},
 "writer": {"model": "ollama_chat/gemma3:4b"}, "press": {"model": "$PRESS", "fallback": ""}, "ollama": {"path": ""}, "ui": {"show_json": false}}
JSON
echo "[smoke] press model $PRESS"
for port in 8000 8100; do
  if /usr/sbin/lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then echo "[smoke] port $port is busy; stop that first" >&2; exit 1; fi
done
# PRONINV_HEADLESS: this is the whole app on a throwaway support dir; without
# it a second, empty proninv window opens on top of the user's own (2026-09-23).
PRONINV_SUPPORT_DIR="$SUPPORT" PRONINV_SKILLS_DRY_RUN=1 PRONINV_HEADLESS=1 "$BIN" > "$SUPPORT/app.out" 2>&1 &
PID=$!
cleanup() { kill -TERM "$PID" 2>/dev/null || true; }
trap cleanup EXIT
wait_for() { local url=$1 n=0; until curl -sf -m 2 "$url" >/dev/null 2>&1; do n=$((n+1)); [ $n -lt 90 ] || { echo "[smoke] $url never answered" >&2; tail -20 "$SUPPORT"/logs/*.log; exit 1; }; sleep 1; done; }
wait_for http://127.0.0.1:8000/health; echo "[smoke] memory-api up"
wait_for http://127.0.0.1:8100/health; echo "[smoke] assistant up"
echo "[smoke] seeded: $(ls "$SUPPORT/memory/wiki" 2>/dev/null | wc -l | tr -d ' ') wiki entries, writing=$(curl -s http://127.0.0.1:8000/writing)"
BODY='{"kind":"recall","transcript":"I am revising the first MITA lecture and I cannot remember the bits-per-second numbers she gave for speech and reading, or the paper about languages having similar information rates.","request":null,"app_name":"Zoom","window_name":"study group","render":"json","rules":null}'
START=$(date +%s)
RESP=$(curl -s -m 600 -H 'content-type: application/json' -d "$BODY" http://127.0.0.1:8100/press)
echo "[smoke] press answered in $(( $(date +%s) - START )) s"
python3 - "$RESP" <<'PY'
import json, sys
r = json.loads(sys.argv[1]); c = r.get("card"); t = r.get("trace") or {}
assert c or t.get("reason"), f"the assistant gave neither a card nor a reason: {r}"
if c:
    print(f"[smoke] card: {c.get('form')} — {(c.get('text') or '')[:120]}")
else:
    print(f"[smoke] no card, reason: {t.get('reason')} (query: {(t.get('query_text') or '')[:80]})")
PY
# the writer: nightly by default, nothing written until asked; "Write now" drains the queue
W=$(curl -s -m 5 http://127.0.0.1:8000/writer)
echo "[smoke] writer: $W"
python3 - "$W" <<'PY'
import json, sys
w = json.loads(sys.argv[1])
assert w["mode"] == "nightly", w
assert w["state"] in ("idle", "waiting", "paused"), w
PY
D=$(curl -s -m 60 -X POST -H 'content-type: application/json' -d '{"force": true}' http://127.0.0.1:8000/drain)
echo "[smoke] drain (force): $D"
printf "%s" "$D" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert "written" in d and d["queued"] == 0, d'
A=$(curl -s -m 5 http://127.0.0.1:8000/activity)
printf "%s" "$A" | python3 -c 'import json,sys; a=json.load(sys.stdin); assert a["writer"]["mode"] == "nightly" and a["paused"] is False, a["writer"]'
echo "[smoke] activity.writer ok"

# an action proposal reaches the assistant's dry-run executor with every field (opt-in: it costs one press on the configured model)
if [ "${SMOKE_ACTIONS:-0}" = "1" ]; then
  ACT=$(curl -s -m 600 -H 'content-type: application/json' -d '{"request":"email Mirna asking for the bandwidth paper and copy Mattias","transcript":"Student A: she cited a paper about languages carrying the same bits per second.\nStudent B: ask her for it and copy Mattias.","app_name":"Zoom","window_name":"study group"}' http://127.0.0.1:8100/action)
  PID_P=$(printf "%s" "$ACT" | python3 -c 'import json,sys; d=json.load(sys.stdin); p=d.get("proposal") or {}; print(p.get("id",""))')
  if [ -n "$PID_P" ]; then
    printf "%s" "$ACT" | python3 -c 'import json,sys; p=json.load(sys.stdin)["proposal"]; print("[smoke] proposal:", p["component"], json.dumps(p["content"], ensure_ascii=False)[:200])'
    C=$(curl -s -m 30 -H 'content-type: application/json' -d "{\"proposal_id\": \"$PID_P\", \"approved\": true}" http://127.0.0.1:8100/confirm)
    printf "%s" "$C" | python3 -c 'import json,sys; c=json.load(sys.stdin); assert c["outcome"]["outcome"] == "approved" and c["execution"]["executed"] is False, c; print("[smoke] confirmed: dry-run execution recorded with", sorted(c["execution"]["content"].keys()))'
  else
    printf "%s" "$ACT" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("[smoke] no proposal:", d["trace"].get("reason"), "at", d["trace"].get("stopped_at"))'
  fi
fi

# a crashed service comes back on its own: kill -9 memory-api, expect health within 40 s
MPID=$(/usr/sbin/lsof -nP -iTCP:8000 -sTCP:LISTEN -t | head -n1)
kill -9 "$MPID"; echo "[smoke] killed memory-api (pid $MPID)"
sleep 2
for i in $(seq 1 40); do curl -sf -m 2 http://127.0.0.1:8000/health >/dev/null 2>&1 && break; sleep 1; done
NPID=$(/usr/sbin/lsof -nP -iTCP:8000 -sTCP:LISTEN -t | head -n1)
[ -n "$NPID" ] && [ "$NPID" != "$MPID" ] || { echo "[smoke] memory-api did not come back" >&2; tail -5 "$SUPPORT/logs/memory-api.log"; exit 1; }
echo "[smoke] memory-api restarted (pid $NPID) — $(grep -c 'restart 1' "$SUPPORT/logs/memory-api.log") restart noted in its log"
kill -TERM "$PID"; trap - EXIT
for i in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
kill -0 "$PID" 2>/dev/null && { echo "[smoke] app did not exit on SIGTERM" >&2; kill -9 "$PID"; exit 1; }
sleep 1
if /usr/sbin/lsof -nP -iTCP:8000 -iTCP:8100 -sTCP:LISTEN >/dev/null 2>&1; then echo "[smoke] a service survived the app" >&2; /usr/sbin/lsof -nP -iTCP:8000 -iTCP:8100 -sTCP:LISTEN; exit 1; fi
echo "[smoke] clean exit, nothing left listening"
rm -rf "$SUPPORT"
