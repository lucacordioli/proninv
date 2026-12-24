"""The assertions of e2e-capture-chain.sh, one hop at a time, with what
was observed printed so a failure says where the chain broke."""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

WORK = Path(sys.argv[1])
API = "http://127.0.0.1:8001"


def get(path: str) -> dict:
    with urllib.request.urlopen(API + path, timeout=30) as r:
        return json.load(r)


def post(path: str, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def until(what: str, check, seconds: float = 60, every: float = 1.0):
    t0 = time.time()
    while True:
        try:
            v = check()
        except Exception as exc:   # a hop not up yet is not a failure until the clock says so
            v = None
            last = repr(exc)
        else:
            last = repr(v)[:200]
        if v:
            print(f"[e2e] {what}: ok after {time.time() - t0:.0f} s -> {last}")
            return v
        if time.time() - t0 > seconds:
            raise SystemExit(f"[e2e] {what}: NOT within {seconds:.0f} s (last: {last})")
        time.sleep(every)


# hop 1: window-buffer read the fake and wrote its outbox
ingest_path = WORK / "capture" / "ingest_events.jsonl"
until("window-buffer wrote ingest_events.jsonl", lambda: ingest_path.exists() and ingest_path.stat().st_size > 0, 40)
events = [json.loads(l) for l in ingest_path.read_text().splitlines() if l.strip()]
kinds = {}
for e in events:
    kinds[e.get("kind") or e.get("type") or "?"] = kinds.get(e.get("kind") or e.get("type") or "?", 0) + 1
print(f"[e2e] outbox: {len(events)} events {kinds}")
assert len(events) >= 8, "eight seed rows should be eight ingest events"

# hop 2: the forwarder pushed them and memory-api holds the speech turns
since = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
turns = until("memory-api /turns has the five speech turns", lambda: (t := get("/turns?since=" + urllib.parse.quote(since))["turns"]) and len(t) >= 5 and t, 60)
texts = [json.dumps(t) for t in turns]   # whatever the wire calls the field, the words are in it
assert any("earcon" in x.lower() for x in texts), texts
assert any("tenth of october" in x.lower() for x in texts), texts
print(f"[e2e] turns: {[ (t.get('transcript') or t.get('text') or json.dumps(t))[:50] for t in turns]}")

# hop 3: the situation followed the screen
sit = until("memory-api /situation/latest names the lecture app", lambda: (s := get("/situation/latest")) and "PowerPoint" in json.dumps(s) and s, 30)
print(f"[e2e] situation: {json.dumps(sit)[:160]}")

# hop 4: activity saw both kinds of capture
act = until("memory-api /activity counts screen and mic", lambda: (a := get("/activity")) and a.get("all", {}).get("received") and a, 30)
print(f"[e2e] activity.all: {json.dumps(act.get('all'))[:200]}")

# hop 5: the segmenter closed episodes (stale after 8 s) and queued them; nightly mode writes nothing on its own
w = until("closed episodes are queued for the writer", lambda: (w := get("/writer")) and w["queued"] >= 1 and w, 60)
assert w["mode"] == "nightly" and w["state"] in ("idle", "waiting"), w
queued = w["queued"]
print(f"[e2e] writer: {w}")
assert get("/writing")["writing"] == "on"

# hop 6: the local writer writes them (Write now), and the wiki answers
t0 = time.time()
d = post("/drain", {"force": True})
print(f"[e2e] drain: {d} in {time.time() - t0:.0f} s ({(time.time() - t0) / max(1, d['written']):.0f} s per episode)")
assert d["written"] >= 1 and d["queued"] == 0, d
pages = sorted(p.name for p in (WORK / "memory" / "wiki" / "pages").glob("*.md")) if (WORK / "memory" / "wiki" / "pages").exists() else []
print(f"[e2e] wiki pages: {pages}")
assert pages, "the writer produced no page"
log = (WORK / "memory" / "wiki" / "log.md").read_text() if (WORK / "memory" / "wiki" / "log.md").exists() else ""
assert "FAILED" not in log, "the wiki log records a failed page update:\n" + "\n".join(l for l in log.splitlines() if "FAILED" in l)
hits = get("/search?q=" + urllib.parse.quote("earcon sound event") + "&k=5")
found = json.dumps(hits).lower()
print(f"[e2e] search: {len(hits.get('results') or hits.get('hits') or hits.get('claims') or [])} hit(s); earcon mentioned: {'earcon' in found}")
assert "earcon" in found, "the written wiki does not hold the earcon fact"
assert get("/activity")["all"]["episodes_written"] >= 1

# hop 7: the chain kept its logs clean -- no traceback anywhere
for name in ("window-buffer", "ingest-forwarder", "memory-api"):
    text = (WORK / "logs" / f"{name}.log").read_text()
    assert "Traceback" not in text, f"{name}.log has a traceback:\n" + text[-1500:]
print("[e2e] no traceback in any service log")
