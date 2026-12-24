"""Not a test, and not collected by one: what a SERVED process answers when an
extension calls `sys.exit()` (H3 of the hostile set). The tests of
test_h3_extension_that_raises.py see the route raise under the test client;
this starts the same app under uvicorn on the container's own loopback and
asks it over HTTP, to see whether the process survives and what it answers.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python validation/hostile/served_once.py decide
    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python validation/hostile/served_once.py describe

Observed on 15 November 2026: every route that asks the policy (or describes
the capability) answers a bare 500 "Internal Server Error", the process goes
on, and GET /health and POST /recall answer 200.
"""
import sys, threading, time, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "policies"), str(HERE.parent / "compositions")]
import pytest, httpx, uvicorn
from rig import app_with, press, EMAIL_PLEASE, ASKED_TO_SEND_BY_NAME, SEND_ANDREA, QUESTION, module
mp = pytest.MonkeyPatch()
mode = sys.argv[1]
if mode == "decide":
    mp.setenv("HOSTILE_RAISE", "exit")
    rig = app_with(mp, "raises_in_decide", policies="raises_in_decide")
    FIRST = press(rig, EMAIL_PLEASE, keep=True)["card"]["id"]
    print("heard:", rig.heard(ASKED_TO_SEND_BY_NAME, SEND_ANDREA))
else:
    rig = app_with(mp, "fragile_capability")
    module("fragile_capability").RAISES.update({"describe", "exit"})
server = uvicorn.Server(uvicorn.Config(rig.app, host="127.0.0.1", port=8765, log_level="warning"))
t = threading.Thread(target=server.run, daemon=True); t.start()
for _ in range(100):
    if server.started: break
    time.sleep(0.05)
with httpx.Client(base_url="http://127.0.0.1:8765", timeout=5) as c:
    for method, path, body in ([("GET", "/initiative", None), ("POST", "/dismiss", {"surface_id": FIRST, "reason": "skip"}), ("GET", "/queue", None), ("POST", "/press", {"kind": "auto", "request": EMAIL_PLEASE}), ("GET", "/queue", None), ("POST", "/recall", {"transcript": QUESTION}), ("GET", "/health", None)]
                               if mode == "decide" else [("GET", "/capabilities", None), ("GET", "/health", None)]):
        try:
            r = c.request(method, path, json=body)
            print(method, path, "->", r.status_code, r.text[:160])
        except Exception as exc:
            print(method, path, "-> client error", type(exc).__name__, exc)
        print("   server thread alive:", t.is_alive())
server.should_exit = True
