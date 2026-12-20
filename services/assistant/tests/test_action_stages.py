"""Per-box unit tests for the action head."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from conftest import FakeLLM, make_claim, registry

from assistant.action import (
    ActionProposal,
    ActionQueryBuilder,
    ActionTrigger,
    BlankReminderGate,
    CommitmentDetector,
    ConfirmGate,
    DryRunExecutor,
    Execution,
    IntentFilter,
    RequestTrigger,
    SkillRouter,
    SlotFilling,
)
from assistant.action.action_query_builder import QueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.skill_router import SkillChoice
from assistant.action.skills import EmailDraft
from assistant.models import Intent, RankedClaim, Situation, Surfaceable


def intent_for(
    situation: Situation,
    request: str = "email sarah about the deploy",
    skill: str = "email",
    user_initiated: bool = False,
) -> Intent:
    """A hand-built intent is PROACTIVE unless a test says otherwise --
    `Intent.user_initiated` defaults to False, while the real
    `RequestTrigger` always sets it True. Since 2026-09-23 the gate and
    the spine read that flag, so every test below says which case it is.
    """
    return Intent(
        kind="action",
        situation=situation,
        user_initiated=user_initiated,
        payload={"request": request, "skill": skill},
    )


def ranked(claim: dict, score: float = 1.0, rank: int = 1) -> RankedClaim:
    return RankedClaim(claim=claim, score=score, rank=rank)


# --- Commitment detector ----------------------------------------------

def test_an_explicit_request_fires(situation) -> None:
    assert RequestTrigger("email sarah")(situation) is not None


def test_an_empty_request_does_not_fire(situation) -> None:
    assert RequestTrigger("  ")(situation) is None


def test_a_request_with_no_conversation_does_not_fire(situation) -> None:
    """Slot filling would have nothing but the request to fill from,
    which is a blank reminder wearing a schema.
    """
    empty = situation.model_copy(update={"recent_transcript": ""})

    assert RequestTrigger("email sarah")(empty) is None


def test_the_proactive_detector_refuses_to_pretend_it_works(situation) -> None:
    with pytest.raises(NotImplementedError):
        CommitmentDetector()(situation)


# --- Intent filter ----------------------------------------------------

def test_the_filter_passes_an_action(situation) -> None:
    assert IntentFilter()(intent_for(situation, "email sarah the deploy date")) is not None


def test_the_filter_stops_a_question_about_the_past(situation) -> None:
    """"What did we decide about the deploy?" is a recall moment wearing
    an action's clothes. Routing it here produces a drafted email nobody
    wanted.
    """
    assert IntentFilter()(intent_for(situation, "what did we decide about the deploy?")) is None


def test_the_filter_keeps_a_request_that_merely_starts_with_a_question_word(situation) -> None:
    assert IntentFilter()(intent_for(situation, "when you get a chance, email sarah")) is not None


def test_the_filter_passes_none_through(situation) -> None:
    assert IntentFilter()(None) is None


# --- Skill router -----------------------------------------------------

def test_the_router_chooses_a_registered_skill(situation) -> None:
    llm = FakeLLM({SkillChoice: SkillChoice(skill="email")})

    routed = SkillRouter(registry(), llm=llm)(intent_for(situation, skill=""))

    assert routed is not None and routed.payload["skill"] == "email"


def test_the_router_refuses_a_skill_that_is_not_registered(situation) -> None:
    """"The agent may route to a skill and invoke it, but the invocation
    stays controlled" -- 08-20. A model inventing a name fails to route.
    """
    llm = FakeLLM({SkillChoice: SkillChoice(skill="wire_transfer")})

    assert SkillRouter(registry(), llm=llm)(intent_for(situation, request="sort out the thing with sarah", skill="")) is None


def test_the_router_stops_when_nothing_fits_and_the_request_names_no_tool(situation) -> None:
    llm = FakeLLM({SkillChoice: SkillChoice(skill="")})

    assert SkillRouter(registry(), llm=llm)(intent_for(situation, request="sort out the thing with sarah", skill="")) is None


def test_the_request_verb_routes_when_the_model_says_nothing_fits(situation) -> None:
    """"email sarah" is an email whatever the model thinks fits."""
    llm = FakeLLM({SkillChoice: SkillChoice(skill="")})

    routed = SkillRouter(registry(), llm=llm)(intent_for(situation, skill=""))

    assert routed is not None and routed.payload["skill"] == "email"


def test_the_router_does_not_guess_without_a_model(situation) -> None:
    """Defaulting to the first registered skill would route every request
    to whatever sorts first. A verb is not a guess: "email sarah" is an
    email with or without a model (2026-09-27, verb-first routing).
    """
    assert SkillRouter(registry(), llm=None)(intent_for(situation, request="sort out the thing with sarah", skill="")) is None
    routed = SkillRouter(registry(), llm=None)(intent_for(situation, skill=""))
    assert routed is not None and routed.payload["skill"] == "email"


# --- Action query builder ---------------------------------------------

def test_the_query_is_built_for_what_the_draft_depends_on(situation) -> None:
    llm = FakeLLM({QueryDraft: QueryDraft(query="the friday deploy window")})

    query = ActionQueryBuilder(registry(), llm=llm)(intent_for(situation))

    assert query.text == "the friday deploy window"


def test_the_query_builder_falls_back_to_the_request(situation) -> None:
    query = ActionQueryBuilder(registry(), llm=FakeLLM())(intent_for(situation, "email sarah"))

    assert query.text == "email sarah"


def test_a_request_about_the_persons_own_task_asks_the_raw_store_for_their_name(situation) -> None:
    """2026-10-13, Phase 2 block 1: "confirm by email the thing Giulia asked
    me to do in the call" searched for confirm/giulia/bcc/asked and drafted
    to Giulia; the task was said as "Leonardo, please send Hakan ..."."""
    builder = ActionQueryBuilder(registry(), llm=FakeLLM(), user_name="Leonardo Riva")
    query = builder(intent_for(situation, "confirm by email the thing Giulia asked me to do in the call"))
    assert query.keywords[0] == "leonardo" and "giulia" in query.keywords and len(query.keywords) <= 4
    # a request that is not about the person's own task is searched as before
    plain = builder(intent_for(situation, "email Sarah the deploy window"))
    assert "leonardo" not in plain.keywords
    assert "leonardo" not in ActionQueryBuilder(registry(), llm=FakeLLM())(intent_for(situation, "what Giulia asked me to do")).keywords


def test_the_action_path_asks_for_more_candidates_than_recall(situation) -> None:
    """Section 9: an action "often pull[s] several units rather than one"."""
    assert ActionQueryBuilder(registry(), llm=None)(intent_for(situation)).k > 5


# --- Blank-reminder gate ----------------------------------------------

def test_the_gate_passes_when_memory_adds_something(situation) -> None:
    llm = FakeLLM({UpliftVerdict: UpliftVerdict(uplift=True, what="the deploy moved to friday")})
    gate = BlankReminderGate(llm=llm)

    kept = gate(intent_for(situation), [ranked(make_claim())])

    assert len(kept) == 1
    assert gate.last_uplift == "the deploy moved to friday"


def test_a_proactive_proposal_stops_when_a_blank_reminder_would_have_done(situation) -> None:
    """The one distinction section 9 says the whole component rests on --
    still the rule for a draft nobody asked for.
    """
    llm = FakeLLM({UpliftVerdict: UpliftVerdict(uplift=False)})

    assert BlankReminderGate(llm=llm)(intent_for(situation), [ranked(make_claim())]) == []


def test_a_request_the_user_made_is_kept_even_when_a_blank_reminder_would_have_done(situation) -> None:
    """2026-09-23: the verdict became an annotation rather than a veto.
    The course tour's mail scenario was right that memory added nothing
    and wrong to answer a pressed button with nothing.
    """
    llm = FakeLLM({UpliftVerdict: UpliftVerdict(uplift=False)})
    gate = BlankReminderGate(llm=llm)
    claims = [ranked(make_claim())]

    kept = gate(intent_for(situation, user_initiated=True), claims)

    assert kept == claims
    assert gate.last_uplift == "", "the card says memory added nothing, it does not invent a reason"
    assert gate.decisions == [
        "the deploy window: kept: no uplift -- a blank reminder would have done"
    ]


def test_no_supporting_claim_leaves_the_gate_nothing_to_pass_through(situation) -> None:
    """Whether the run goes on from here is the orchestrator's call now,
    not the gate's -- there is simply nothing to keep.
    """
    assert BlankReminderGate(llm=FakeLLM())(intent_for(situation, user_initiated=True), []) == []


def test_a_proactive_proposal_fails_closed_when_t2_gives_no_verdict(situation) -> None:
    """The opposite of the recall novelty gate, deliberately. A recall
    card that should not have appeared costs one dismissal; an unasked-for
    proposal memory did not inform is exactly what section 9 forbids.
    """
    gate = BlankReminderGate(llm=FakeLLM())

    assert gate(intent_for(situation), [ranked(make_claim())]) == []


def test_a_request_the_user_made_survives_a_missing_t2_verdict(situation) -> None:
    """Failing closed on a timeout would put the silence back exactly where
    the user is waiting for an answer.
    """
    gate = BlankReminderGate(llm=FakeLLM())
    claims = [ranked(make_claim())]

    assert gate(intent_for(situation, user_initiated=True), claims) == claims
    assert gate.decisions == ["the deploy window: kept: no T2 verdict"]
    assert gate.last_uplift == ""


# --- Slot filling -----------------------------------------------------

def test_slot_filling_produces_a_component_shaped_proposal(situation) -> None:
    llm = FakeLLM({EmailDraft: EmailDraft(to=["sarah"], subject="Deploy", body="Friday.")})

    proposal = SlotFilling(registry(), llm=llm)(intent_for(situation), [ranked(make_claim())])

    assert isinstance(proposal, ActionProposal)
    assert proposal.skill == "email"
    assert proposal.component == "EmailDraft"
    assert proposal.content["subject"] == "Deploy"


def test_a_response_that_does_not_fit_the_schema_produces_no_proposal(situation) -> None:
    """A draft wrong in one detail is worse than none -- a user who
    confirms quickly will send it.
    """
    assert SlotFilling(registry(), llm=FakeLLM())(intent_for(situation), [ranked(make_claim())]) is None


def test_a_draft_is_composed_from_the_request_and_the_conversation_alone(situation) -> None:
    """No claims at all: the request and the conversation are enough, and
    the proposal says plainly that memory contributed nothing (2026-09-23).
    """
    llm = FakeLLM({EmailDraft: EmailDraft(to=["sarah"], subject="Deploy", body="Friday.")})

    proposal = SlotFilling(registry(), llm=llm)(intent_for(situation, user_initiated=True), [])

    assert isinstance(proposal, ActionProposal)
    assert proposal.source_claim_ids == []
    assert proposal.memory_uplift == ""
    assert proposal.placeholders == []


def test_the_proposal_carries_what_memory_contributed(situation) -> None:
    gate = BlankReminderGate(llm=FakeLLM({UpliftVerdict: UpliftVerdict(uplift=True, what="friday")}))
    gate(intent_for(situation), [ranked(make_claim())])
    llm = FakeLLM({EmailDraft: EmailDraft(to=["sarah"], subject="Deploy", body="Friday.")})

    proposal = SlotFilling(registry(), llm=llm, gate=gate)(intent_for(situation), [ranked(make_claim())])

    assert proposal is not None and proposal.memory_uplift == "friday"


# --- Confirm gate + execution -----------------------------------------

def a_proposal(ttl_seconds: float = 300.0) -> ActionProposal:
    return ActionProposal(
        intent_id=Intent(kind="action", situation=Situation(as_of=datetime.now(timezone.utc))).id,
        expires_at=Surfaceable.expiry(ttl_seconds),
        skill="email",
        component="EmailDraft",
        content={"to": ["sarah"], "subject": "Deploy", "body": "Friday."},
    )


def test_approval_executes() -> None:
    gate, executor = ConfirmGate(registry()), DryRunExecutor()
    proposal = a_proposal()
    gate.register(proposal)

    outcome = gate.decide(str(proposal.id), approved=True)
    record = Execution(registry(), executor=executor)(proposal, outcome)

    assert outcome.outcome == "approved"
    assert record is not None and record.executed is False  # dry run
    assert record.content["subject"] == "Deploy"


def test_rejection_executes_nothing() -> None:
    gate = ConfirmGate(registry())
    proposal = a_proposal()
    gate.register(proposal)

    outcome = gate.decide(str(proposal.id), approved=False)

    assert outcome.outcome == "rejected"
    assert Execution(registry(), executor=DryRunExecutor())(proposal, outcome) is None


def test_an_edit_is_recorded_as_edited_and_executes_the_edit() -> None:
    """Section 9: "making the confirm step editable rather than a yes/no,
    and returning the edited version so the outcome is recorded as edited".
    """
    gate = ConfirmGate(registry())
    proposal = a_proposal()
    gate.register(proposal)

    outcome = gate.decide(
        str(proposal.id),
        approved=True,
        edited_content={"to": ["sarah"], "subject": "Deploy date", "body": "Monday, actually."},
    )
    record = Execution(registry(), executor=DryRunExecutor())(proposal, outcome)

    assert outcome.outcome == "edited"
    assert record is not None and record.content["body"] == "Monday, actually."


def test_an_edit_that_does_not_fit_the_schema_is_not_approval() -> None:
    """Execution must never see a shape it does not expect."""
    gate = ConfirmGate(registry())
    proposal = a_proposal()
    gate.register(proposal)

    outcome = gate.decide(str(proposal.id), approved=True, edited_content={"subject": 12345})

    assert outcome.outcome == "rejected"
    assert "did not validate" in outcome.detail


def test_an_expired_proposal_cannot_be_approved() -> None:
    """A proposal for a moment that has passed is withdrawn, not acted on."""
    gate = ConfirmGate(registry())
    proposal = a_proposal(ttl_seconds=-1.0)
    gate.register(proposal)

    outcome = gate.decide(str(proposal.id), approved=True)

    assert outcome.outcome == "expired"
    assert Execution(registry(), executor=DryRunExecutor())(proposal, outcome) is None


def test_every_proposal_and_its_outcome_is_recorded() -> None:
    """Section 9: "a silent action path is indistinguishable from a broken
    one... recording every proposal and its outcome".
    """
    gate = ConfirmGate(registry())
    approved, rejected = a_proposal(), a_proposal()
    gate.register(approved)
    gate.register(rejected)

    gate.decide(str(approved.id), approved=True)
    gate.decide(str(rejected.id), approved=False)

    outcomes = {o.proposal_id: o.outcome for o in gate.outcomes}
    assert outcomes[str(approved.id)] == "approved"
    assert outcomes[str(rejected.id)] == "rejected"


def test_nothing_is_sent_by_default() -> None:
    """No skill has a backend wired, and the default executor records
    rather than sends -- deliberate, given the 08-20 trial where a real
    send went out containing invented content.
    """
    executor = DryRunExecutor()
    proposal = a_proposal()
    gate = ConfirmGate(registry())
    gate.register(proposal)

    Execution(registry(), executor=executor)(proposal, gate.decide(str(proposal.id), approved=True))

    assert executor.records[0].executed is False


# --- Fail-open vs fail-closed: the heads differ, deliberately ----------

def test_the_action_path_stays_silent_when_the_model_does(situation) -> None:
    """Recall fails open on a silent model (test_recall_stages.py); action
    fails closed. Both correct, which is why neither is in the shared
    contract suite.

    Where it now fails closed moved on 2026-09-23. The gate no longer
    suppresses a request the user made, so a silent model is caught one
    box later: the composer has no draft that fits the schema, and a draft
    wrong in one detail is still worse than none.
    """
    from assistant.pipeline import run
    from conftest import ActionHead, FakeMemory

    result = run(situation, memory=FakeMemory([make_claim()]), **ActionHead.stages(FakeLLM()))

    assert result.surfaceable is None
    assert result.trace.stopped_at == "composer"


def test_a_proactive_run_with_no_uplift_still_proposes_nothing(situation) -> None:
    """The other half of the policy, at run level: nobody asked, so the
    gate's veto still ends the run before the composer is paid for.
    """
    from assistant.pipeline import run
    from conftest import ActionHead, FakeMemory

    stages = ActionHead.stages(FakeLLM({UpliftVerdict: UpliftVerdict(uplift=False)}))
    # The same stages, triggered the way a commitment detector would once
    # it exists: an intent the system decided on by itself.
    stages["trigger"] = lambda s: intent_for(s, user_initiated=False)

    result = run(situation, memory=FakeMemory([make_claim()]), **stages)

    assert result.surfaceable is None
    assert result.trace.stopped_at == "gate"


def test_a_user_initiated_run_with_nothing_in_memory_reaches_the_composer(situation) -> None:
    """The spine's half of the policy: no candidates is no longer the end
    of a run the user started.
    """
    from assistant.pipeline import run
    from conftest import ActionHead, FakeMemory

    result = run(situation, memory=FakeMemory([]), **ActionHead.stages(ActionHead.happy_llm()))

    assert result.surfaceable is not None
    assert result.trace.stopped_at is None
    assert result.trace.candidates_returned == 0
    assert "gate" in result.trace.timings_ms, "the gate is still timed, and still ran"


def test_blank_reminder_gate_records_the_joint_verdict_per_candidate() -> None:
    from assistant.models import Intent, RankedClaim, Situation
    from assistant.action.blank_reminder_gate import BlankReminderGate, UpliftVerdict
    from datetime import datetime, timezone

    class LLM:
        t2 = object()
        def __init__(self, uplift): self.uplift = uplift
        def structured(self, tier, system, user, schema, cache_if=None):
            return UpliftVerdict(uplift=self.uplift, what="the wrap-up approved kinetic charging" if self.uplift else "")

    situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript="x")
    # Proactive: a hand-built intent, which is what a commitment detector
    # would produce. The user-initiated wordings are asserted above.
    intent = Intent(kind="action", situation=situation, payload={"request": "remind the ID"})
    ranked = [RankedClaim(claim={"id": "a", "subject": "remote control development", "text": "kinetic"}, score=1.0, rank=1)]
    gate = BlankReminderGate(llm=LLM(True)); assert gate(intent, ranked) == ranked
    assert gate.decisions == ["remote control development: kept: uplift = 'the wrap-up approved kinetic charging'"]
    gate = BlankReminderGate(llm=LLM(False)); assert gate(intent, ranked) == []
    assert gate.decisions == ["remote control development: suppressed: T2 says memory adds nothing to the request"]
    asked = intent.model_copy(update={"user_initiated": True})
    gate = BlankReminderGate(llm=LLM(False)); assert gate(asked, ranked) == ranked
    assert gate.decisions == ["remote control development: kept: no uplift -- a blank reminder would have done"]


def test_the_router_falls_back_to_the_verb_when_the_model_gives_no_verdict(situation) -> None:
    """A T1 call that times out must not lose a request whose verb already
    says which tool it wants; a model that says nothing fits is respected
    (the test above)."""
    llm = FakeLLM({})
    intent = intent_for(situation, skill="")
    intent.payload["request"] = "remind me to try the ELIZA demo before the next lecture"

    routed = SkillRouter(registry(), llm=llm)(intent)

    assert routed is not None and routed.payload["skill"] == "calendar"


def test_a_note_request_routes_to_the_notes_skill_by_its_verb(situation) -> None:
    from assistant.action.skills import CalendarSkill, EmailSkill, NotesSkill, SkillRegistry
    llm = FakeLLM({})
    reg = SkillRegistry([EmailSkill(), CalendarSkill(), NotesSkill()])
    intent = intent_for(situation, request="write down the paper she cited about information rates", skill="")

    routed = SkillRouter(reg, llm=llm)(intent)

    assert routed is not None and routed.payload["skill"] == "notes"


def test_a_plan_note_is_written_at_medium_effort_whatever_the_default() -> None:
    """2026-10-19, every proactive run of the day: at "low", gpt-5-mini listed
    other people's tasks under the decision (rule 18); the whole-call reader
    already reads at medium for the same reason."""
    filler = SlotFilling(registry(), llm=FakeLLM(), reasoning_effort="low")
    assert filler.tier(registry().get("notes")).reasoning_effort == "medium"
    assert filler.tier(registry().get("email")).reasoning_effort == "low"
    assert filler.tier().reasoning_effort == "low"
    assert SlotFilling(registry(), llm=FakeLLM(), reasoning_effort="high").tier(registry().get("notes")).reasoning_effort == "high", "a higher default stands"


def test_a_plan_note_that_holds_a_task_line_is_sent_back_to_the_model() -> None:
    """2026-10-19, every proactive run of the day: under the decision the
    model wrote "I will send the draft to Francesca by Thursday" (rule 18).
    The supervisor names the line; a decision sentence the request itself
    states, a non-plan note, and a short line pass."""
    from datetime import datetime, timezone
    from assistant.action.skills.notes import Note
    from assistant.action.slot_filling import plan_note_tasks, problems
    request = "Update the project plan: the release is on the 7th of next month, we close the beta on the 2nd and go through the feedback on the 3rd and 4th, instead of the 30th"
    note = Note(title="Release moved to the 7th",
                body="The release is on the 7th of next month, replacing the 30th.\nWe close the beta on the 2nd and go through the feedback on the 3rd and 4th.\n"
                     "I will send a draft of the release notes to Francesca Galli by Thursday so Meridian can use the date.\nMarco will pass me the list of beta fixes.")
    found = plan_note_tasks(note, request)
    assert len(found) == 2 and "Francesca" in found[0] and "Marco will pass" in found[1], found
    assert found == [p for p in problems(note, request=request, said="", evidence=request, now=datetime(2026, 10, 19, 12, tzinfo=timezone.utc)) if "rule 18" in p]
    tight = Note(title="Release moved to the 7th", body="The release is on the 7th of next month, replacing the 30th.\nWe close the beta on the 2nd and go through the feedback on the 3rd and 4th.")
    assert plan_note_tasks(tight, request) == []
    assert plan_note_tasks(note, "Write a note: what I must do this week") == [], "only a plan update is held to rule 18"
