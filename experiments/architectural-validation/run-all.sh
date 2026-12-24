#!/bin/sh
# The architectural validation, end to end: every check, then the tables.
#
#   experiments/architectural-validation/run-all.sh
#
# Needs Docker and node (>= 18). Makes no network call and no model call: the
# model is scripted in every test. About 10 minutes; with the switches below,
# about 45.
#
# Switches (environment):
#   WITH_ABLATION=1   also the guard ablation of the lifecycle ledger (15-20 min)
#   WITH_LARGE=1      also the lifecycle search at 4000 sequences per rule (10 min)
#   WITH_B0=1         also the lifecycle rules on the code BEFORE the refactoring:
#                     the base commit is exported to a temporary folder and the
#                     same rules run on it (2 min). Without it the recorded
#                     results/b0_*.json are used as they are.
#   COMPOSE_PROJECT_NAME   default "val"; keeps these containers apart from
#                     another checkout of the repository.
#
# A step that fails is reported at the end and does not stop the run; the exit
# status is the number of failed steps. `manifest.py verify` is expected to
# report the core files changed by the logged escapes (extensions/escapes/);
# the tables say which and by how much.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-val}"
BASE_COMMIT="$(python3 -c "import json;print(json.load(open('$ROOT/experiments/architectural-validation/freeze/core-manifest.json'))['git_head_at_freeze'])")"
failed=""
step() { name="$1"; shift; echo; echo "=== $name"; if "$@"; then echo "--- ok: $name"; else echo "--- FAILED: $name"; failed="$failed\n  $name"; fi; }
py() { (cd "$ROOT/services/assistant" && docker compose run --rm "$@"); }
t() { py assistant-test python -m pytest -q "$@"; }
contract() { name="$1"; shift; step "contract suite: $name" py "$@" assistant-test python -m pytest tests/contracts -q; }

# 1. The system as it is, no extension loaded
step "assistant suite, no extension" t
step "model-call trace equals the one recorded before the refactoring" t validation/trace
step "memory API suite" sh -c "cd '$ROOT/services/memory-api' && docker compose run --rm memory-api-test python -m pytest -q"

# 2. The contract suite, unmodified, on every extension
contract "built-ins only"
contract "C1 checklist" -e ASSISTANT_EXTENSIONS=extensions.checklist
contract "C2 source-linked answer" -e ASSISTANT_EXTENSIONS=extensions.source_linked_answer
contract "P1 time window" -e ASSISTANT_EXTENSIONS=extensions.time_window -e ASSISTANT_INITIATIVE_POLICIES=time_window -e ASSISTANT_UNASKED_HOURS=09:00-18:00
contract "P2 after the meeting" -e ASSISTANT_EXTENSIONS=extensions.after_meeting -e ASSISTANT_INITIATIVE_POLICIES=after_meeting -e 'POLICY_CONTRACT_SIGNALS=[{"call_active": true}, {"call_active": false}]'
contract "P3 when addressed" -e ASSISTANT_EXTENSIONS=extensions.when_addressed -e ASSISTANT_INITIATIVE_POLICIES=when_addressed -e ASSISTANT_ADDRESSED_NAMES=Leonardo
contract "P4 do not disturb" -e ASSISTANT_EXTENSIONS=extensions.do_not_disturb -e ASSISTANT_INITIATIVE_POLICIES=do_not_disturb -e 'POLICY_CONTRACT_SIGNALS=[{"do_not_disturb": true}, {"do_not_disturb": false}]'
contract "P5 defer with a maximum wait" -e ASSISTANT_EXTENSIONS=extensions.defer_max_wait -e ASSISTANT_INITIATIVE_POLICIES=defer -e ASSISTANT_DEFER_MAX_WAIT_SECONDS=30

# 3. The acceptance tests of the extensions, the compositions, the hostile set
step "capabilities C1, C2" t validation/extensions
step "policies P1 to P5, alone and together" t validation/policies
step "compositions X1, X2 and hostile set (backend)" t validation/compositions validation/hostile
step "interface: views A1, A2, view contract, goldens, compositions, hostile set" "$ROOT/apps/proninv/scripts/check-ui.sh"

# 4. The lifecycle rules
step "lifecycle rules on the refactored code (and held by a policy)" t validation/lifecycle --sut=b1
[ "${WITH_ABLATION:-}" = 1 ] && step "lifecycle: one guard off at a time" t validation/lifecycle/ablation.py --sut=b1
[ "${WITH_LARGE:-}" = 1 ] && step "lifecycle: 4000 sequences per rule" t validation/lifecycle/large_search.py --sut=b1
if [ "${WITH_B0:-}" = 1 ]; then
  tmp="$(mktemp -d)"; a="$tmp/services/assistant"
  step "lifecycle rules on the code before the refactoring ($BASE_COMMIT)" sh -c "
    cd '$ROOT' && git archive '$BASE_COMMIT' services/assistant | tar -x -C '$tmp' &&
    mkdir -p '$a/validation' && cp -R services/assistant/validation/conftest.py services/assistant/validation/lifecycle '$a/validation/' &&
    rm -f '$a'/validation/lifecycle/results/b0_*.json &&
    docker run --rm -v '$a/assistant:/app/assistant' -v '$a/tests:/app/tests' -v '$a/demo:/app/demo' -v '$a/scripts:/app/scripts' -v '$a/validation:/app/validation' \
      ${COMPOSE_PROJECT_NAME}-assistant-test:latest python -m pytest validation/lifecycle/test_lifecycle_machine.py validation/lifecycle/test_two_interfaces_concurrent.py -q --sut=b0 &&
    cp '$a'/validation/lifecycle/results/b0_*.json services/assistant/validation/lifecycle/results/"
  rm -rf "$tmp"
fi

# 5. What changed in the core since the freeze, and the tables
echo; echo "=== core files changed since the freeze (the logged escapes)"
python3 "$ROOT/experiments/architectural-validation/tools/manifest.py" verify || true
step "tables" python3 "$ROOT/experiments/architectural-validation/tools/tables.py"

echo
if [ -n "$failed" ]; then printf "FAILED steps:$failed\n"; exit "$(printf "$failed" | grep -c .)"; fi
echo "all steps passed; tables in experiments/architectural-validation/tables/"
