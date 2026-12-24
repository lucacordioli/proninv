# Trace equivalence

Records every language-model call the assistant makes over 27 scripted sessions (215 calls) and proves a refactor leaves them byte-identical.

- `recorder.py`: `RecordingLLM`, a `FakeLLM` that also records tier, reasoning effort, model, schema name, system and user prompt (system as `with_rules()` would send it), the response model's canonical JSON schema, and the scripted answer served.
- `sessions.py`: the sessions. They drive the real `create_app(...)` through `TestClient` (press with ask / do x4 skills x2 routes / summary / change / nothing, `/chat`, `/confirm`, `/dismiss`, Regenerate, the proactive loop and whole-call digest, the explicit `/recall` `/action` routes). Clock, zone, environment and thread pools are controlled from the harness; no package file is edited.
- `golden/b0_trace.json`: the trace of the code before the refactor.
- `test_trace_equivalence.py`: fresh run equals golden (first differing call reported); two runs agree; every `.structured(` call site is reached.

Run (from `services/assistant`): `COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/trace -q`.
Call sites reached: `docker compose run --rm assistant-test python validation/trace/sessions.py --coverage`.
Record a new reference only on purpose: `VALIDATION_UPDATE_GOLDEN=1`.
Call order is the order of a serial execution: the pools that overlap calls in real life are made serial.
