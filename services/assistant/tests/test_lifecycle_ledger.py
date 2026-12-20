"""The lifecycle ledger (pipeline/lifecycle.py): one record per candidate,
its revisions, the evidence it rests on, the decision and the execution
outcome. The rules it keeps are the seven of validation/lifecycle/README.md;
these are the unit tests of the mechanism, and of each guard's switch.

No network and no model: memory is a fake whose versions can change or that
cannot be reached, `MemoryClient.versions` is stubbed with respx.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
import pytest
import respx
from conftest import FakeLLM, make_claim, registry
from fastapi.testclient import TestClient

from assistant.action import ActionProposal, ConfirmGate, DryRunExecutor, Execution
from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.skills import EmailDraft
from assistant.app import create_app
from assistant.models import Intent, Situation, Surfaceable
from assistant.pipeline import HybridMemory, MemoryClient, SurfaceQueue
from assistant.pipeline.card_reviser import proposal_revision
from assistant.pipeline.initiative import Decision, PolicyChain
from assistant.pipeline.lifecycle import CLOSED, Guards, LifecycleLedger
from assistant.pipeline.request_reader import RequestReading

BASE = "http://memory-api:8000"
EDIT = {"to": ["sarah"], "subject": "Deploy date", "body": "Monday, actually."}


class Memory:
    """Claims whose versions can change, in a memory that can go down."""

    def __init__(self) -> None:
        self.claims = [make_claim(text="the deploy window was moved to friday")]
        self.held = {c["id"]: "v1" for c in self.claims}
        self.down = False
        self.asked: list[list[str]] = []

    @property
    def ids(self) -> list[str]:
        return [c["id"] for c in self.claims]

    def search(self, query) -> list[dict]:
        return [dict(c) for c in self.claims]

    def versions(self, ids) -> dict[str, str]:
        self.asked.append(list(ids))
        if self.down:
            raise httpx.ConnectError("memory is down")
        return {i: self.held[i] for i in ids if i in self.held}

    def change(self) -> None:
        self.held = {i: "v2" for i in self.held}


def a_proposal(ttl_seconds: float = 300.0, claims=()) -> ActionProposal:
    return ActionProposal(intent_id=uuid4(), expires_at=Surfaceable.expiry(ttl_seconds), skill="email", component="EmailDraft",
                          content={"to": ["sarah"], "subject": "Deploy", "body": "Friday."}, source_claim_ids=list(claims))


def rig(memory=None, guards: Guards = Guards()):
    """A gate on its own ledger and a dry-run execution: (gate, ledger, executor, run)."""
    ledger = LifecycleLedger(versions=memory.versions if memory is not None else None, guards=guards)
    executor = DryRunExecutor()
    return ConfirmGate(registry(), ledger=ledger), ledger, executor, Execution(registry(), executor=executor)


def revised(ledger: LifecycleLedger, gate: ConfirmGate, old: ActionProposal) -> ActionProposal:
    new = ledger.revise(old, a_proposal())
    gate.register(new)
    return new


# --- identity and revisions (I2) ---------------------------------------------------


def test_a_revision_is_the_same_candidate_and_rests_on_the_same_evidence() -> None:
    memory = Memory()
    gate, ledger, _, _ = rig(memory)
    first = a_proposal(claims=memory.ids)
    gate.register(first)
    assert (first.revision, first.evidence) == (1, {memory.ids[0]: "v1"})

    second = revised(ledger, gate, first)

    assert second.id != first.id and second.candidate_id == first.candidate_id and second.revision == 2
    assert second.evidence == first.evidence and len(memory.asked) == 1, "no second question to memory for a revision"
    assert [(o.outcome, o.revision) for o in gate.outcomes] == [("superseded", 1), ("pending", 2)]


def test_an_approval_of_an_earlier_revision_executes_nothing() -> None:
    gate, ledger, executor, run = rig()
    first = a_proposal()
    gate.register(first)
    second = revised(ledger, gate, first)
    candidate = str(first.candidate_id)

    named = gate.confirm(candidate_id=candidate, revision=1, execute=run)
    by_old_id = gate.confirm(str(first.id), execute=run)        # an older client: the card's id names its revision
    rejection = gate.confirm(candidate_id=candidate, revision=1, approved=False)

    for refused in (named, by_old_id, rejection):
        assert refused.outcome.outcome == "superseded" and refused.outcome.detail and not refused.changed
    assert executor.records == [] and ledger.state(second) == "open", "the revised card is untouched"

    current = gate.confirm(candidate_id=candidate, revision=2, execute=run)
    assert current.outcome.outcome == "approved" and current.changed and len(executor.records) == 1


def test_an_edit_sent_with_the_approval_is_the_next_revision_approved_as_it_is_made() -> None:
    gate, ledger, executor, run = rig()
    proposal = a_proposal()
    gate.register(proposal)

    first = gate.confirm(str(proposal.id), edited_content=EDIT, execute=run)
    again = gate.confirm(str(proposal.id), edited_content=EDIT, execute=run)      # the same click, sent twice

    assert (first.outcome.outcome, first.outcome.revision) == ("edited", 2)
    assert first.proposal is proposal and proposal.revision == 1, "the executor is handed the revision the approval named"
    assert [r.content["body"] for r in executor.records] == ["Monday, actually."]
    assert again.outcome is first.outcome and not again.changed
    assert [(a.revision, a.status) for a in ledger.executions] == [(2, "unknown")]


def test_an_edit_that_does_not_fit_leaves_the_candidate_open() -> None:
    gate, ledger, executor, run = rig()
    proposal = a_proposal()
    gate.register(proposal)

    broken = gate.confirm(str(proposal.id), edited_content={"subject": 12345}, execute=run)

    assert broken.outcome.outcome == "rejected" and "did not validate" in broken.outcome.detail and not broken.changed
    assert executor.records == [] and ledger.state(proposal) == "open"
    assert gate.confirm(str(proposal.id), execute=run).outcome.outcome == "approved"


def test_an_answer_is_not_something_to_approve() -> None:
    """A card the queue showed but the gate never registered (a recall
    card) is known to the ledger and cannot be decided."""
    gate, ledger, executor, run = rig()
    answer = a_proposal()
    ledger.note(answer, "open")

    refused = gate.confirm(str(answer.id), execute=run)

    assert (refused.outcome.outcome, refused.outcome.detail) == ("rejected", "no such proposal") and executor.records == []


# --- one execution (I3) --------------------------------------------------------------


def test_a_second_approval_gets_the_first_answer_and_runs_nothing() -> None:
    gate, _, executor, run = rig()
    proposal = a_proposal()
    gate.register(proposal)

    first = gate.confirm(str(proposal.id), execute=run)
    second = gate.confirm(candidate_id=str(proposal.candidate_id), revision=1, execute=run)

    assert second.outcome is first.outcome and second.execution is first.execution and not second.changed
    assert first.outcome.outcome == "approved" and len(executor.records) == 1


def test_two_approvals_at_the_same_moment_execute_once() -> None:
    gate, _, _, _ = rig()
    ran: list[str] = []

    def slow(proposal, outcome):
        time.sleep(0.002)       # long enough for the other thread to arrive
        ran.append(str(proposal.id))
        return "ran"

    for _ in range(50):
        proposal = a_proposal()
        gate.register(proposal)
        barrier, answers = threading.Barrier(2), []

        def approve() -> None:
            barrier.wait(timeout=5)
            answers.append(gate.confirm(str(proposal.id), execute=slow))

        threads = [threading.Thread(target=approve) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert sorted(a.changed for a in answers) == [False, True] and {a.execution for a in answers} == {"ran"}
    assert len(ran) == 50, "fifty candidates, each approved twice at once, fifty executions"


# --- a candidate that is over (I6) ------------------------------------------------------


@pytest.mark.parametrize("state", CLOSED)
def test_a_closed_candidate_never_executes(state: str) -> None:
    gate, ledger, executor, run = rig()
    proposal = a_proposal()
    gate.register(proposal)
    if state == "rejected":
        assert gate.decide(str(proposal.id), approved=False).outcome == "rejected"
    elif state == "expired":
        proposal.expires_at = datetime(2020, 1, 1, tzinfo=timezone.utc)
    else:
        ledger.note(proposal, state, "the queue took it")

    answer = gate.confirm(str(proposal.id), execute=run)

    assert answer.outcome.outcome == ("expired" if state == "expired" else "superseded") and answer.outcome.detail
    assert executor.records == [] and ledger.state(proposal) == state and ledger.executions == []
    assert [o.outcome for o in gate.outcomes] == [state], "the record says what became of it"


class Hold:
    name = "hold"

    def __init__(self) -> None:
        self.on = True

    def decide(self, ctx):
        return Decision.hold("wait") if self.on else Decision.passes()


def test_the_queue_reports_what_became_of_every_card() -> None:
    ledger, hold = LifecycleLedger(), Hold()
    queue = SurfaceQueue(ledger=ledger, policies=PolicyChain([hold]), advance_on_dismiss=False)
    now = datetime.now(timezone.utc)

    def offer(asked: bool, ttl_seconds: float = 300.0) -> ActionProposal:
        card = a_proposal(ttl_seconds)
        queue.offer(Intent(kind="action", situation=Situation(as_of=now), user_initiated=asked), card, [], lambda i, c: None)
        return card

    unasked = offer(asked=False)
    assert ledger.state(unasked) == "held" and queue.current() is None
    hold.on = False
    shown = queue.current()
    assert shown is unasked and ledger.state(unasked) == "open"
    assert (shown.candidate_id, shown.revision) == (unasked.candidate_id, 1), "released as it was made"

    asked = offer(asked=True)
    assert (ledger.state(unasked), ledger.state(asked)) == ("superseded", "open")
    again = a_proposal()
    queue.revise(str(asked.id), again)
    assert (again.candidate_id, again.revision, ledger.state(again)) == (asked.candidate_id, 2, "open")
    assert queue.withdraw(str(again.id)) and ledger.state(again) == "withdrawn"

    closed = offer(asked=True)
    queue.dismiss(str(closed.id), "not useful")
    late = offer(asked=True, ttl_seconds=-1.0)
    assert queue.current() is None
    assert (ledger.state(closed), ledger.state(late)) == ("rejected", "expired")


# --- evidence (I1) ------------------------------------------------------------------------


def test_a_candidate_whose_evidence_changed_is_stale_and_its_approval_runs_nothing() -> None:
    memory = Memory()
    gate, ledger, executor, run = rig(memory)
    proposal = a_proposal(claims=memory.ids)
    gate.register(proposal)
    assert ledger.validity(proposal) == "valid"

    memory.change()
    answer = gate.confirm(str(proposal.id), execute=run)

    assert ledger.present(proposal).validity == "stale"
    assert answer.outcome.outcome == "stale" and "changed in memory" in answer.outcome.detail and not answer.changed
    assert executor.records == [] and ledger.state(proposal) == "open"
    assert ledger.validity(revised(ledger, gate, proposal)) == "stale", "an edit does not make old evidence new"


def test_a_claim_that_is_gone_is_a_change() -> None:
    memory = Memory()
    gate, ledger, _, _ = rig(memory)
    proposal = a_proposal(claims=memory.ids)
    gate.register(proposal)

    memory.held = {}

    assert ledger.validity(proposal) == "stale"


def test_when_memory_cannot_be_reached_an_approval_fails_closed_and_the_card_is_unverified() -> None:
    memory = Memory()
    gate, ledger, executor, run = rig(memory)
    proposal = a_proposal(claims=memory.ids)
    gate.register(proposal)

    memory.down = True
    answer = gate.confirm(str(proposal.id), execute=run)

    assert ledger.present(proposal).validity == "unverified"
    assert answer.outcome.outcome == "unverified" and "could not be checked" in answer.outcome.detail
    assert executor.records == [] and ledger.state(proposal) == "open", "refused, not closed"

    memory.down = False
    assert gate.confirm(str(proposal.id), execute=run).outcome.outcome == "approved" and len(executor.records) == 1


def test_evidence_that_could_not_be_read_at_preparation_is_never_taken_for_good() -> None:
    memory = Memory()
    memory.down = True
    gate, ledger, executor, run = rig(memory)
    proposal = a_proposal(claims=memory.ids)
    gate.register(proposal)

    memory.down = False

    assert proposal.evidence == {} and ledger.validity(proposal) == "unverified"
    assert gate.confirm(str(proposal.id), execute=run).outcome.outcome == "unverified" and executor.records == []


def test_a_reply_about_other_claims_than_were_asked_is_not_an_answer() -> None:
    memory = Memory()
    gate, ledger, _, _ = rig(memory)
    proposal = a_proposal(claims=memory.ids)
    gate.register(proposal)

    ledger.versions = lambda ids: {"some-other-claim": "v1"}

    assert ledger.validity(proposal) == "unverified"


def test_a_memory_without_versions_keeps_no_evidence_and_nothing_is_refused_for_it() -> None:
    gate, ledger, executor, run = rig(memory=None)
    proposal = a_proposal(claims=["claim-1"])
    gate.register(proposal)

    assert proposal.evidence == {} and ledger.validity(proposal) == "valid"
    assert gate.confirm(str(proposal.id), execute=run).outcome.outcome == "approved" and len(executor.records) == 1


# --- the execution outcome is its own record (I4) --------------------------------------------


def test_the_execution_outcome_is_unknown_until_the_host_reports_and_is_reported_once() -> None:
    gate, ledger, executor, run = rig()
    proposal = a_proposal()
    gate.register(proposal)
    assert ledger.executed(str(proposal.id), "done") is None, "nothing was started: nothing to report on"

    gate.confirm(str(proposal.id), execute=run)
    (attempt,) = ledger.executions
    assert (attempt.status, attempt.revision, attempt.proposal_id) == ("unknown", 1, str(proposal.id))

    reported = ledger.executed(candidate_id=str(proposal.candidate_id), revision=1, status="failed", detail="Mail refused it")
    second = ledger.executed(str(proposal.id), "done")

    assert reported is attempt and second is attempt and (attempt.status, attempt.detail) == ("failed", "Mail refused it")
    assert [o.outcome for o in gate.outcomes] == ["approved"], "the approval record is not the outcome record"
    assert not gate.confirm(str(proposal.id), execute=run).changed and len(executor.records) == 1, "a failure is not followed by another run"


def test_an_execution_that_raises_is_failed_and_one_that_says_it_ran_is_done() -> None:
    gate, ledger, _, _ = rig()
    broken, fine = a_proposal(), a_proposal()
    gate.register(broken)
    gate.register(fine)
    calls: list[str] = []

    def raises(proposal, outcome):
        calls.append("raised")
        raise RuntimeError("the backend is down")

    class Ran:
        executed, detail = True, "sent"

    with pytest.raises(RuntimeError):
        gate.confirm(str(broken.id), execute=raises)
    gate.confirm(str(broken.id), execute=raises)
    gate.confirm(str(fine.id), execute=lambda proposal, outcome: Ran())

    assert calls == ["raised"], "approved again: the first answer, no second attempt"
    assert [(a.status, a.detail) for a in ledger.executions] == [("failed", "the backend is down"), ("done", "sent")]


# --- each guard has its switch -------------------------------------------------------------------


def test_all_guards_are_on_unless_code_says_otherwise() -> None:
    assert Guards() == Guards(revision=True, single_execution=True, evidence=True, closed_state=True, outcome_record=True)
    assert LifecycleLedger().guards == Guards()


@pytest.mark.parametrize("off", ["revision", "single_execution", "evidence", "closed_state", "outcome_record"])
def test_with_one_guard_off_exactly_its_check_is_gone(off: str) -> None:
    memory = Memory()
    gate, ledger, executor, run = rig(memory, replace(Guards(), **{off: False}))
    proposal = a_proposal(claims=memory.ids)
    gate.register(proposal)

    if off == "revision":
        revised(ledger, gate, proposal)
        answer = gate.confirm(candidate_id=str(proposal.candidate_id), revision=1, execute=run)
        assert answer.outcome.outcome == "approved" and answer.proposal is proposal, "the earlier revision ran"
    elif off == "single_execution":
        gate.confirm(str(proposal.id), execute=run)
        gate.confirm(str(proposal.id), execute=run)
        assert len(executor.records) == 2
    elif off == "evidence":
        memory.change()
        assert ledger.validity(proposal) == "valid" and gate.confirm(str(proposal.id), execute=run).outcome.outcome == "approved"
    elif off == "closed_state":
        gate.decide(str(proposal.id), approved=False)
        assert gate.confirm(str(proposal.id), execute=run).outcome.outcome == "approved" and len(executor.records) == 1
    else:
        assert gate.confirm(str(proposal.id), execute=run).outcome.outcome == "approved"
        assert ledger.executions == [] and ledger.executed(str(proposal.id), "done") is None


# --- the routes ----------------------------------------------------------------------------------

Rev = proposal_revision(EmailDraft)
DRAFT = EmailDraft(to=["sarah"], subject="Deploy date", body="Confirming: friday.")
CHANGED = EmailDraft(to=["sarah"], subject="Deploy on friday", body="Confirming: friday.")


def build(memory: Memory, **more):
    llm = FakeLLM({RequestReading: RequestReading(kind="do", skill="email", request="email sarah confirming the deploy date"),
                   ActionQueryDraft: ActionQueryDraft(query="the friday deploy window"),
                   UpliftVerdict: UpliftVerdict(uplift=True, what="the deploy moved to friday"), EmailDraft: DRAFT})

    class NoLiveSituation:
        def current(self):
            return None

    executor = DryRunExecutor()
    client = TestClient(create_app(memory=memory, llm=llm, live_source=NoLiveSituation(), registry=registry(),
                                   executor=executor, similarity_floor=0.0, **more))
    return client, llm, executor


def ask(client: TestClient) -> dict:
    card = client.post("/chat", json={"message": "email sarah confirming the deploy date"}).json()["card"]
    assert card is not None and card["component"] == "EmailDraft"
    return card


def change(client: TestClient, llm: FakeLLM) -> dict:
    llm.answers.update({RequestReading: RequestReading(kind="change", request="change the subject to Deploy on friday"),
                        Rev: Rev(related=True, content=CHANGED, note="subject changed"), EmailDraft: CHANGED})
    body = client.post("/chat", json={"message": "change the subject to Deploy on friday"}).json()
    assert body["trace"]["next_kind"] == "revision", body["trace"]
    return body["card"]


def confirm(client: TestClient, **body) -> dict:
    return client.post("/confirm", json={"approved": True, **body}).json()


def test_every_card_carries_its_candidate_and_revision_and_confirm_takes_them() -> None:
    memory = Memory()
    client, llm, executor = build(memory)

    first = ask(client)
    assert first["revision"] == 1 and first["evidence"] == {memory.ids[0]: "v1"} and first["validity"] == "valid"
    assert client.get("/queue").json()["action"]["live"]["candidate_id"] == first["candidate_id"]

    second = change(client, llm)
    assert (second["candidate_id"], second["revision"]) == (first["candidate_id"], 2) and second["id"] != first["id"]
    assert second["evidence"] == first["evidence"]

    stale_click = confirm(client, candidate_id=first["candidate_id"], revision=1)
    assert stale_click["outcome"]["outcome"] == "superseded" and stale_click["execution"] is None
    assert "changed since you saw it" in stale_click["outcome"]["detail"]
    assert executor.records == [] and client.get("/queue").json()["action"]["live"]["id"] == second["id"], "the revised card stays up"

    approved = confirm(client, candidate_id=first["candidate_id"], revision=2)
    assert approved["outcome"]["outcome"] == "approved" and approved["outcome"]["revision"] == 2
    assert executor.records[0].content["subject"] == "Deploy on friday" and client.get("/queue").json()["action"]["live"] is None
    assert confirm(client, proposal_id=second["id"]) == approved, "the same approval again: the first answer"
    assert len(executor.records) == 1


def test_outcomes_shows_the_decision_and_the_execution_as_two_records() -> None:
    client, _, _ = build(Memory())
    card = ask(client)
    assert client.post("/executed", json={"proposal_id": card["id"], "status": "done"}).status_code == 404

    confirm(client, proposal_id=card["id"])
    before = client.get("/outcomes").json()
    reported = client.post("/executed", json={"candidate_id": card["candidate_id"], "revision": 1, "status": "failed",
                                              "detail": "Mail did not open"}).json()["execution"]
    after = client.get("/outcomes").json()

    assert [(o["outcome"], o["candidate_id"], o["revision"]) for o in after["outcomes"]] == [("approved", card["candidate_id"], 1)]
    assert [e["status"] for e in before["executions"]] == ["unknown"]
    assert [(e["status"], e["detail"], e["revision"]) for e in after["executions"]] == [("failed", "Mail did not open", 1)]
    assert reported == after["executions"][0]
    assert client.post("/executed", json={"proposal_id": card["id"], "status": "sent"}).status_code == 422


def test_the_queue_marks_a_card_whose_evidence_changed_and_its_approval_runs_nothing() -> None:
    memory = Memory()
    client, _, executor = build(memory)
    card = ask(client)

    memory.change()
    shown = client.get("/queue").json()["action"]["live"]
    answer = confirm(client, candidate_id=card["candidate_id"], revision=1)

    assert shown["validity"] == "stale" and shown["id"] == card["id"]
    assert answer["outcome"]["outcome"] == "stale" and answer["execution"] is None and executor.records == []
    assert client.get("/queue").json()["action"]["live"]["id"] == card["id"], "a refused approval leaves the card up"

    memory.down = True
    assert client.get("/queue").json()["action"]["live"]["validity"] == "unverified"
    assert confirm(client, proposal_id=card["id"])["outcome"]["outcome"] == "unverified" and executor.records == []


def test_a_candidate_that_is_over_is_refused_through_the_routes() -> None:
    client, _, executor = build(Memory())
    rejected = ask(client)
    client.post("/confirm", json={"proposal_id": rejected["id"], "approved": False})
    dismissed = ask(client)
    client.post("/dismiss", json={"surface_id": dismissed["id"], "reason": "skip"})

    answers = [confirm(client, proposal_id=card["id"])["outcome"] for card in (rejected, dismissed)]

    assert [a["outcome"] for a in answers] == ["superseded", "superseded"] and all(a["detail"] for a in answers)
    assert executor.records == []


def test_the_guards_are_handed_to_the_app_from_code() -> None:
    client, _, executor = build(Memory(), lifecycle_guards=Guards(single_execution=False))
    card = ask(client)

    confirm(client, proposal_id=card["id"])
    confirm(client, proposal_id=card["id"])

    assert client.app.state.lifecycle.guards.single_execution is False and len(executor.records) == 2


# --- the memory's side: versions(ids) -------------------------------------------------------------


@respx.mock
def test_the_memory_client_asks_for_versions_and_checks_the_reply_against_what_it_asked() -> None:
    route = respx.get(f"{BASE}/versions").mock(return_value=httpx.Response(200, json={"versions": {"a": "v1"}, "missing": ["b"]}))

    with MemoryClient(base_url=BASE) as client:
        assert client.versions(["a", "b"]) == {"a": "v1"}, "a claim memory does not hold is left out"
        assert route.calls.last.request.url.params["ids"] == "a,b"
        assert client.versions([]) == {} and route.call_count == 1, "nothing to ask: no call"

        route.mock(return_value=httpx.Response(200, json={"versions": {"a": "v1"}, "missing": []}))
        with pytest.raises(ValueError, match="asked for"):
            client.versions(["a", "b"])
        route.mock(return_value=httpx.Response(503))
        with pytest.raises(httpx.HTTPError):
            client.versions(["a"])


def test_the_hybrid_memory_asks_the_wiki_side_and_a_side_without_versions_has_none() -> None:
    class Wiki:
        def versions(self, ids):
            return {i: "v1" for i in ids if i.startswith("page")}

    assert HybridMemory(Wiki(), None).versions(["page-1", "raw-7"]) == {"page-1": "v1"}
    assert HybridMemory(object(), None).versions(["page-1"]) == {}


def test_a_card_shown_again_is_a_new_candidate_with_the_same_content() -> None:
    """A study press brings back the card its task already showed
    (`_shown_again`): the closed candidate stays closed, the card on screen
    is a new one and can be confirmed."""
    ledger = LifecycleLedger()
    gate = ConfirmGate(registry(), ledger=ledger)
    closed = a_proposal()
    gate.register(closed)
    gate.decide(str(closed.id), approved=False)

    again = closed.model_copy(update={"candidate_id": uuid4(), "revision": 1})
    gate.register(again)

    assert again.id == closed.id and (ledger.state(closed), ledger.state(again)) == ("rejected", "open")
    assert gate.decide(str(again.id), approved=True).outcome == "approved"
    assert [o.outcome for o in gate.outcomes] == ["approved"], "one record under the card's id: the new candidate's"
