# ProNInv

ProNInv is a contextual desktop assistant for macOS. It captures on-screen
text and audio, keeps a personal memory, and prepares informational and
operational assistance that the user can ask for (Ask), release with one key
and no request (Press), or receive unasked (Proactive). This repository holds
the frozen architectural core, the ProNInv implementation, a second
instantiation of the same core in a browser, and the extensions, tests and
recorded results behind the paper's architectural evaluation.

Everything runs in Docker with a scripted language model: no network call and
no paid API call is made by any test.

## What is here

| Path | What it holds |
|---|---|
| `services/assistant/assistant/` | the assistant: need identification, assistance construction, the queue, the policy chains, the lifecycle ledger and the extension points |
| `services/assistant/extensions/` | the 15 extensions of the evaluation; its `README.md` says how an extension is written |
| `services/assistant/tests/`, `validation/` | the assistant's tests; the scenarios, compositions, hostile cases and lifecycle rules of the evaluation |
| `services/turn-assembler`, `window-buffer`, `ingest-forwarder`, `memory`, `memory-api`, `libs/text-similarity` | from capture to memory: the turn stream, the recent window, the push to the memory service, and the memory itself |
| `capture/` | the script and patch that fetch and modify screenpipe, the capture engine |
| `apps/proninv/` | the macOS desktop application: process supervision, hotkey, settings and execution adapters in Rust (`src/`), the interface and presentation adapters in JavaScript (`ui/`) |
| `services/web-assistant/` | the second instantiation: an assistant inside the browser, on the same core |
| `experiments/architectural-validation/` | the freeze of the core, one record per scenario, the cost tables, and `run-all.sh` |
| `tests/` | the check that no frozen core file changed |
| `scripts/cost.py` | what the model calls of a running ProNInv cost, read from its ledger |
| `paper/` | the supplementary material of the paper (PDF) |
| `data/` | the coding data of the systematic mapping: the codes of the 51 systems, per coder and resolved |

## From the paper to the code

| Paper | What | Where |
|---|---|---|
| §5.2 Shared responsibilities | context and memory access | `capture/`, `services/turn-assembler`, `services/window-buffer`, `services/ingest-forwarder`, `services/memory`, `services/memory-api` |
| | need identification | `services/assistant/assistant/pipeline/request_reader.py`, `proactive_loop.py`, `press_window.py` |
| | assistance construction | `services/assistant/assistant/recall/`, `services/assistant/assistant/action/` |
| | availability and presentation | `services/assistant/assistant/pipeline/surface_queue.py`, `apps/proninv/ui/` |
| | authorization and execution | `services/assistant/assistant/action/confirm_gate.py`, `apps/proninv/src/skills/` |
| §5.3 Extension points | the contract an extension implements | `services/assistant/assistant/extension_api.py` |
| | assistance capabilities | `services/assistant/assistant/action/skills/` |
| | preparation, initiative, authorization policies | `services/assistant/assistant/pipeline/preparation.py`, `initiative.py`, `authorization.py` |
| | presentation adapters | `apps/proninv/ui/card.js`, `apps/proninv/ui/adapters/` |
| §5.4 Lifecycle contract, Algorithm 1, Table 4 | the lifecycle ledger | `services/assistant/assistant/pipeline/lifecycle.py` |
| | the eight invariants as executable rules | `services/assistant/validation/lifecycle/rules.py` |
| §6 Implementation | the desktop application | `apps/proninv/` |
| §7.1 Evaluation design | scenarios and acceptance criteria, written before the code | `services/assistant/validation/SCENARIOS.md`, `SCENARIOS-v2.md` |
| | the frozen core: 99 files, one hash each | `experiments/architectural-validation/freeze/core-manifest-v2.json` |
| §7.2 Modifiability | the 15 extensions | `services/assistant/extensions/`, `apps/proninv/ui/adapters/` |
| | one record per scenario (files, lines, registration, acceptance) | `experiments/architectural-validation/extensions/`, `extensions-v2/` |
| | cost on the study version; architectural investment | `experiments/architectural-validation/baseline/`, `tables/`, `SUMMARY-v2.md` |
| §7.2 Composability, robustness | compositions and the 39 hostile cases | `services/assistant/validation/compositions/`, `validation/hostile/`, `extensions/hostile.json`, `extensions-v2/hostile.json` |
| §7.3 Lifecycle consistency | generated operation sequences, concurrent approvals | `services/assistant/validation/lifecycle/` (results in `results/`) |
| §7.4 Cross-domain instantiation | the browser assistant and its evaluation | `services/web-assistant/`, `services/web-assistant/web_validation/REPORT-v2.md` |

### Terms

| In the paper | In the code |
|---|---|
| assistance candidate | card; `Surfaceable`; an operational candidate is a proposal |
| assistance capability | skill (`action/skills/`) |
| execution adapter | host skill (`apps/proninv/src/skills/`) |
| presentation adapter | view (`ui/adapters/`) |
| lifecycle invariant I1–I8 | rule (`validation/lifecycle/rules.py`) |
| study version | `b0` (system under test) |
| final core | `b1`; `b2` is the final core with an authorization policy registered |
| informational / operational assistance | recall / action |
| Ask, Press, Proactive | typed request, press, proactive loop |

## The material of the architectural evaluation

The supplementary material of the paper refers to this repository for the
details of the evaluation. They are here:

| Material | Where |
|---|---|
| Test configurations | the settings at the top of `services/assistant/validation/lifecycle/test_lifecycle_machine.py` (200 sequences per rule, 25 steps, derandomized, no example database), repeated in the result files; the version of the generator fixed in `services/assistant/pyproject.toml` and `services/web-assistant/pyproject.toml`; every run as one command in `experiments/architectural-validation/run-all.sh` |
| Generated operation sequences | the generator and its operations in `services/assistant/validation/lifecycle/` (`test_lifecycle_machine.py`, `driver.py`); per invariant, the number of sequences generated and every violating sequence written out step by step, in `results/` (`b0_*` the study version, `v2/` the final core); the named sequences that every run replays, in the same files |
| Invariant checks | `services/assistant/validation/lifecycle/rules.py` (I1 to I8); the concurrent approvals in `test_two_interfaces_concurrent.py`; the ablation of the ledger's guards in `ablation.py` |
| Robustness testing | the 39 hostile cases in `services/assistant/validation/hostile/` and `apps/proninv/tests/ui/hostile/`, recorded in `experiments/architectural-validation/extensions/hostile.json` and `extensions-v2/hostile.json` |
| The same on the browser instantiation | `services/web-assistant/web_validation/` (`lifecycle_on_web.py`, `results/`, `REPORT-v2.md`) |

The sequences themselves are not stored as a list: with the fixed generator
version a run produces the same sequences again.

## Reproducing the architectural evaluation

Requirements: Docker, and Node 18 or later for the interface checks.

```sh
# The frozen core: "99 frozen core files; none differ"
python3 experiments/architectural-validation/tools/manifest.py verify

# Every check of the first freeze, on the final code (about 10 minutes).
# It also regenerates tables/ against the first freeze; see the note below.
experiments/architectural-validation/run-all.sh

# The scenarios added on the final core (preparation and authorization
# policies, run-time initiative), their compositions and hostile cases
cd services/assistant
docker compose run --rm assistant-test python -m pytest validation/policies validation/compositions validation/hostile -q

# Lifecycle invariants on the final core, without and with an authorization policy
docker compose run --rm assistant-test python -m pytest validation/lifecycle -q --sut=b1
docker compose run --rm assistant-test python -m pytest validation/lifecycle -q --sut=b2

# The second instantiation: 47 scenario tests, 15 of them in a real browser
cd ../web-assistant
docker compose run --rm web-assistant-test python -m pytest tests -q

# Its lifecycle invariants, without (AUTH=0) and with (AUTH=1) an authorization policy
docker compose run --rm -e WEB_LIFECYCLE_HOLD=while_typing -e WEB_LIFECYCLE_AUTH=0 web-assistant-test python -m pytest web_validation/lifecycle_on_web.py -q
docker compose run --rm -e WEB_LIFECYCLE_HOLD=while_typing -e WEB_LIFECYCLE_AUTH=1 web-assistant-test python -m pytest web_validation/lifecycle_on_web.py -q
```

Three things to know when comparing a run with the recorded results:

- **Sequence counts depend on the generator's version.** The operation
  sequences are generated by Hypothesis in derandomized mode. With the
  version pinned in `pyproject.toml` (6.170.33) the two runs above give the
  recorded 2,953 and 2,995 sequences, and the two runs on the browser
  instantiation 3,081 and 3,064; another version gives the same verdicts
  with different counts.
- **A run rewrites result files.** `--sut=b1` writes
  `services/assistant/validation/lifecycle/results/b1_*`, which hold the run
  of the first freeze; the recorded run of the final core is in
  `results/v2/`. A lifecycle run on the browser instantiation rewrites
  `services/web-assistant/web_validation/results/`. `git diff` shows what a
  run changed.
- **`run-all.sh` regenerates `tables/` against the first freeze.** The
  recorded tables are those of the first freeze. Regenerated on the final
  code they also count the changes that led to the final core, which
  `SUMMARY-v2.md` reports; `git checkout -- experiments/architectural-validation/tables`
  restores the recorded ones.

`services/assistant/validation/lifecycle/README.md` and
`services/web-assistant/web_validation/REPORT-v2.md` give the exact command
of every reported run.

## The tests of each package

Each package has its own test image; run the command from the package's
folder. The Python dependencies of every image are pinned to exact versions
in the package's `constraints.txt`.

| Folder | Command |
|---|---|
| `services/assistant` | `docker compose run --rm assistant-test` |
| `services/memory-api` | `docker compose run --rm memory-api-test` |
| `services/memory` | `docker compose run --rm memory-test` |
| `services/turn-assembler` | `docker compose run --rm turn-assembler-test` |
| `services/window-buffer` | `docker compose run --rm window-buffer-test` |
| `services/ingest-forwarder` | `docker compose run --rm ingest-forwarder-test` |
| `services/web-assistant` | `docker compose run --rm web-assistant-test python -m pytest tests -q` |
| `libs/text-similarity` | `docker compose run --rm text-similarity-test` |
| `tests` | `docker compose run --rm --build architecture-map-test` (the freeze check; the name is kept from the development repository) |
| `apps/proninv` | `scripts/check-ui.sh` (the interface tests, needs Node), `cargo test` (the application, after one `scripts/build-bundle.sh stage`) |
| `capture` | `docker compose run --rm screenpipe-check` (a build check of the patched capture engine, after `capture/fetch-screenpipe.sh`) |

## The second instantiation

`services/web-assistant` imports the core (`services/assistant/assistant`)
and nothing of ProNInv's own assembly. It has no capture side and no memory
service: what it observes is a page (its regions, form and links), and its
evidence is a page region or a profile entry.

| Path | What it holds |
|---|---|
| `web_assistant/page_context.py`, `need_inference.py`, `assistance_construction.py` | context access, need identification and assistance construction for pages |
| `web_assistant/app.py` | the assembly: queue, policies, ledger, confirm gate and execution taken from the core, and the HTTP routes |
| `web_assistant/capabilities/` | two capabilities: a filled form and a route of several steps (an answer from visited pages uses the core's own) |
| `web_assistant/policies/` | two initiative policies, one preparation policy, two authorization policies |
| `web_assistant/host/` | the script that runs in the page: it observes, shows the overlay and the side panel, executes an approved draft and reports; two views |
| `fixture_site/` | a small trip-booking site served inside the test container; it knows nothing of the assistant |
| `tests/` | the scenarios, over HTTP and in a real browser (Chromium) |
| `web_validation/` | the scenarios as written before the code, the lifecycle rules run on this instance, the reports and the recorded results |

## What is recorded and cannot be re-run from here

- **The study version.** The paper compares the final core with the version
  of ProNInv used in the user study. That older code is not in this
  repository. What it produced is: the three in-place patches and their cost
  (`experiments/architectural-validation/baseline/`), and the lifecycle
  results on it (`services/assistant/validation/lifecycle/results/b0_*`).
  The `WITH_B0=1` switch of `run-all.sh` needs the development history and
  does not work here. For the same reason `tools/tables.py` does not
  recompute the refactoring table (what the first refactoring changed in
  the core): it keeps the recorded `tables/refactoring.*` and says so in a
  warning.
- **The user study.** Its files (the scripted calls, the study runner, the
  participants' data and the analysis scripts) are not part of this
  repository. The supplementary material in `paper/` describes the study and
  reports its results.
- **A live capture run.** screenpipe needs native macOS and its permissions;
  `capture/docker*` only checks that the patched capture layer builds.

## Running the assistant

```sh
cp .env.example .env            # set one provider's credentials
capture/fetch-screenpipe.sh     # screenpipe at the pinned tag, patched
docker compose --env-file .env -f services/docker-compose.run.yml up -d --build
```

The desktop application is built on an Apple-silicon Mac, on the Mac that
will run it. It needs Xcode, Rust (through rustup), uv, Node.js 18 or later
and CMake, and about 30 GB of free disk. A first build downloads about 13 GB
(screenpipe's source, ffmpeg, Ollama, a Python runtime, the speech models and
three local language models); the built application downloads nothing more.
Every download is pinned by version and digest in
`apps/proninv/scripts/versions.env`.

```sh
cargo install tauri-cli --version "^2" --locked     # once
cd apps/proninv
ALLOW_ADHOC=1 scripts/build-bundle.sh all    # fetch, build, bundle and check everything
scripts/smoke-bundle.sh                      # optional: start the built application without a window, press once, stop it
open target/release/bundle/macos/proninv.app
```

`build-bundle.sh all` fetches and builds screenpipe, fetches ffmpeg, Ollama
and the models, builds the Python runtime with the services and the
application around them, signs it and checks the result. Each step also
runs by name (`preflight`, `screenpipe`, `ffmpeg`, `ollama`, `helper`,
`python`, `models`, `seed`, `build`, `verify`); `stage` is every step before
`build`. `SEED_MEMORY=<folder with wiki/ and episodes/>` ships a starting
memory; without it the memory starts empty.

`ALLOW_ADHOC=1` signs the application ad hoc, which needs nothing set up;
macOS then asks for the microphone and screen-recording permissions again
after each rebuild. To keep them across rebuilds, run
`scripts/make-identity.sh` once (a local signing identity in the login
keychain) and build without `ALLOW_ADHOC`. Either way the application is not
notarised by Apple: a copy built on one Mac and sent to another can be
stopped by Gatekeeper until it is allowed under System Settings, Privacy &
Security.

Capture is off at first launch; switching it on asks for the screen-recording
and microphone permissions. Memory is written by a bundled local model and
needs no account. The answer to a key press uses an Azure OpenAI deployment
by default: enter its key and endpoint in Settings, or choose one of the
bundled local models under Models (slower, and weaker at answering).

ffmpeg comes from a site that keeps only its newest release. When the pinned
release (9.1) is gone, the build takes the newest one, checks it against the
digest the site publishes beside it and says so; `STRICT=1` stops instead.

## About this publication

The repository was prepared from the development repository for sharing.
Names of real people, organisations and mail domains that appeared in
examples, prompts and tests were replaced by fictional ones, the same one
everywhere, and comments lost personal attributions. In the 99 core files no
statement of code changed:
`experiments/architectural-validation/freeze/PUBLICATION.md` says exactly
what did and how it was checked.

The design documents, the files of the user study, the per-package
READMEs, a browser console and the code that compared memory designs (its
datasets, metrics and the stores the application does not use) are not part
of this repository. Comments and docstrings still name some of them
(`docs/architecture/…`, `AGENTS.md`, `architecture.svg`, `services/ui`,
`services/memory/memory/eval/…`).

## Licence

MIT, see `LICENSE`. Third-party material is listed in
`THIRD-PARTY-NOTICES.md`.

## Citation

If you use this code, please cite the paper:

> L. Cordioli, F. Ates, and M. Matera. "Architecting System Autonomy and
> Human Control in Contextual AI Assistants." Submitted to IEEE Transactions
> on Software Engineering, 2026.

```bibtex
@unpublished{cordioli2026architecting,
  author = {Cordioli, Luca and Ates, Fatih and Matera, Maristella},
  title  = {Architecting System Autonomy and Human Control in Contextual {AI} Assistants},
  note   = {Submitted to IEEE Transactions on Software Engineering},
  year   = {2026}
}
```
