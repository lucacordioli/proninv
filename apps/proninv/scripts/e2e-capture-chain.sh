#!/usr/bin/env bash
# The capture chain end to end, natively, on the bundle's own Python and the
# machine's own ollama -- no Docker, no grants, no cloud model, no app:
#
#   fake screenpipe (scripts/e2e/capture-seed.json, :3031)
#     -> window-buffer (poll 2 s)  -> ingest_events.jsonl
#     -> ingest-forwarder          -> memory-api (:8001, slide_boundary, wiki store, gemma3:4b)
#     -> /turns, /situation/latest, a closed episode in the write queue,
#        POST /drain (force) writes it with the local writer, /search finds it.
#
# What it proves: every hop of §7 (client -> server) and the writer, on the
# bytes the bundle ships, with the ports and env the app would use but on
# scratch directories -- the user's support dir is never touched. What it
# does not prove: screenpipe itself (needs the grants), and the press (the
# assistant; see smoke-bundle.sh, which uses a local press model).
#
#   apps/proninv/scripts/e2e-capture-chain.sh [path/to/proninv.app]
#   E2E_WRITER_MODEL=ollama_chat/gemma3:4b  (default)   E2E_KEEP=1 keeps the scratch dir
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
APP="${1:-$HERE/target/release/bundle/macos/proninv.app}"
PY="$APP/Contents/Resources/python/bin/python3.12"
[ -x "$PY" ] || { echo "no bundled python at $PY (build the bundle first)" >&2; exit 1; }
OLLAMA="${OLLAMA_API_BASE:-http://127.0.0.1:11434}"
curl -fsS -m 3 "$OLLAMA/api/tags" >/dev/null || { echo "no ollama at $OLLAMA (start the app, or ollama serve)" >&2; exit 1; }
WORK="$(mktemp -d "${TMPDIR:-/tmp}/proninv-e2e.XXXXXX")"
echo "[e2e] scratch $WORK"
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done; [ "${E2E_KEEP:-0}" = "1" ] || rm -rf "$WORK"; }
trap cleanup EXIT
wait_for() { local n=0; until curl -fsS -m 2 "$1/health" >/dev/null 2>&1; do n=$((n+1)); [ $n -lt 60 ] || { echo "[e2e] $1 never answered" >&2; return 1; }; sleep 1; done; }
for port in 3031 8001; do
  if /usr/sbin/lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then echo "[e2e] port $port is busy" >&2; exit 1; fi
done
mkdir -p "$WORK/capture" "$WORK/memory" "$WORK/state-memory-api" "$WORK/cache" "$WORK/logs"
export LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONUNBUFFERED=1 OLLAMA_API_BASE="$OLLAMA"
# 1. a screenpipe that answers /search from the seed, the app's key set so the auth path is exercised
KEY="e2e-$$"
SCREENPIPE_API_KEY="$KEY" "$PY" "$ROOT/services/assistant/scripts/fake_screenpipe.py" --port 3031 --seed "$HERE/scripts/e2e/capture-seed.json" > "$WORK/logs/screenpipe.log" 2>&1 &
PIDS+=($!); wait_for http://127.0.0.1:3031; echo "[e2e] fake screenpipe up"
# 2. memory-api, configured as services.rs configures it, on scratch paths
MEMORY_STORE=karpathy_llm_wiki MEMORY_SEGMENTER=slide_boundary MEMORY_WIKI_CONVENTIONS=lecture \
MEMORY_DATA_DIR="$WORK/memory" MEMORY_API_STATE_DIR="$WORK/state-memory-api" MEMORY_LLM_CACHE_DIR="$WORK/cache" \
MEMORY_API_HOST=127.0.0.1 MEMORY_API_PORT=8001 MEMORY_WIKI_MODEL="${E2E_WRITER_MODEL:-ollama_chat/gemma3:4b}" \
MEMORY_WIKI_QUERY_MODEL="${E2E_WRITER_MODEL:-ollama_chat/gemma3:4b}" MEMORY_WIKI_QUERY_TEMPERATURE=0 MEMORY_LLM_TEMPERATURE=0 \
MEMORY_LLM_TIMEOUT_SECONDS=300 MEMORY_OLLAMA_NUM_CTX=16384 MEMORY_API_STALE_AFTER_SECONDS=8 MEMORY_API_FLUSH_INTERVAL_SECONDS=2 \
MEMORY_API_WRITER_MODE=nightly MEMORY_API_WRITING=on MEMORY_API_QUEUE_MAX=5000 \
"$PY" -m memory_api > "$WORK/logs/memory-api.log" 2>&1 &
PIDS+=($!); wait_for http://127.0.0.1:8001; echo "[e2e] memory-api up"
# 3. the two capture daemons
SCREENPIPE_BASE_URL=http://127.0.0.1:3031 SCREENPIPE_API_KEY="$KEY" CAPTURE_STATE_DIR="$WORK/capture" \
WINDOW_BUFFER_POLL_INTERVAL_SECONDS=2 WINDOW_SECONDS=180 RAW_NUDGE_SILENCE_SECONDS=3600 \
"$PY" -m window_buffer > "$WORK/logs/window-buffer.log" 2>&1 &
PIDS+=($!)
CAPTURE_STATE_DIR="$WORK/capture" MEMORY_SERVER_BASE_URL=http://127.0.0.1:8001 INGEST_FORWARDER_POLL_INTERVAL_SECONDS=2 \
"$PY" -m forwarder > "$WORK/logs/ingest-forwarder.log" 2>&1 &
PIDS+=($!)
echo "[e2e] window-buffer + forwarder started"
# 4. assert every hop
if ! "$PY" "$HERE/scripts/e2e/assert_chain.py" "$WORK"; then
  echo "[e2e] FAILED — logs:"; for f in "$WORK"/logs/*.log; do echo "--- $f"; grep -v "cost map\|LiteLLM" "$f" | tail -15; done; exit 1
fi
echo "[e2e] OK"
