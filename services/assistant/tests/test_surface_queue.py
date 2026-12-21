"""The Recall queue / Proposal queue, and the Pause gate.

One box drawn on two diagrams, so one module and one test file.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from conftest import make_claim

from assistant.models import Intent, RankedClaim, Situation, Surfaceable
from assistant.pipeline import PauseGate, SurfaceQueue
from assistant.pipeline.surface_queue import share_slot
from assistant.recall import FormSelector
from assistant.recall.recall_card import RecallCard


def an_intent(user_initiated: bool = True, transcript: str = "talking about the deploy") -> Intent:
    return Intent(
        kind="recall",
        situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript=transcript),
        user_initiated=user_initiated,
    )


def ranked(*texts: str) -> list[RankedClaim]:
    return [
        RankedClaim(claim=make_claim(text=text), score=1.0 - i * 0.1, rank=i + 1)
        for i, text in enumerate(texts)
    ]


def a_card(text: str = "the deploy moved to friday", ttl: float = 90.0) -> RecallCard:
    return RecallCard(
        intent_id=an_intent().id,
        expires_at=Surfaceable.expiry(ttl),
        form="value",
        text=text,
        source_claim_ids=["claim-1"],
    )


# --- Pause gate -------------------------------------------------------

def test_the_gate_is_open_for_anything_the_user_asked_for() -> None:
    """A button press means the user is waiting for an answer now.
    Making them wait for silence would be absurd.
    """
    gate = PauseGate(quiet_seconds=10.0, clock=iter([0.0, 0.0, 1.0]).__next__)
    gate.observe(an_intent().situation)

    assert gate.is_open(an_intent(user_initiated=True)) is True


def test_the_gate_holds_a_proactive_surface_while_someone_is_talking() -> None:
    clock = iter([0.0, 1.0]).__next__
    gate = PauseGate(quiet_seconds=4.0, clock=clock)
    gate.observe(an_intent().situation)

    assert gate.is_open(an_intent(user_initiated=False)) is False


def test_the_gate_opens_once_it_has_been_quiet_long_enough() -> None:
    clock = iter([0.0, 9.0]).__next__
    gate = PauseGate(quiet_seconds=4.0, clock=clock)
    gate.observe(an_intent().situation)

    assert gate.is_open(an_intent(user_initiated=False)) is True


def test_an_unchanged_transcript_does_not_reset_the_quiet_timer() -> None:
    """Situation updates are sent on change; a repeated identical one is
    not new speech.
    """
    # Two clock reads, not three: observe() only reads it when the
    # transcript actually changed, which is the behaviour under test.
    clock = iter([0.0, 9.0]).__next__
    gate = PauseGate(quiet_seconds=4.0, clock=clock)
    situation = an_intent().situation

    gate.observe(situation)
    gate.observe(situation)

    assert gate.is_open(an_intent(user_initiated=False)) is True


# --- One at a time ----------------------------------------------------

def test_the_first_offer_goes_live() -> None:
    queue = SurfaceQueue()

    assert queue.offer(an_intent(), a_card(), ranked("a"), FormSelector()) is not None


def test_a_proactive_offer_waits_behind_a_live_one() -> None:
    queue = SurfaceQueue()
    first = a_card("first")
    queue.offer(an_intent(), first, ranked("a"), FormSelector())

    live = queue.offer(an_intent(user_initiated=False), a_card("second"), ranked("b"), FormSelector())

    assert live is not None and live.id == first.id
    assert queue.waiting_count() == 1


def test_a_user_initiated_offer_takes_the_floor() -> None:
    """The user just asked for something; holding the answer behind a
    card from an earlier press is the wrong way round.
    """
    queue = SurfaceQueue()
    queue.offer(an_intent(), a_card("first"), ranked("a"), FormSelector())
    second = a_card("second")

    live = queue.offer(an_intent(user_initiated=True), second, ranked("b"), FormSelector())

    assert live is not None and live.id == second.id
    assert queue.waiting_count() == 0


def test_offering_nothing_leaves_what_is_live_alone() -> None:
    queue = SurfaceQueue()
    first = a_card("first")
    queue.offer(an_intent(), first, ranked("a"), FormSelector())

    live = queue.offer(an_intent(), None, [], FormSelector())

    assert live is not None and live.id == first.id


# --- Expiry -----------------------------------------------------------

def test_a_live_surface_that_expired_is_withdrawn() -> None:
    """Section 7: a card for a moment that has passed is withdrawn rather
    than left on screen.
    """
    queue = SurfaceQueue()
    queue.offer(an_intent(), a_card(ttl=-1.0), ranked("a"), FormSelector())

    assert queue.current() is None
    assert [r.disposition for r in queue.records if r.disposition == "expired"]


def test_a_waiting_surface_that_expired_is_never_shown() -> None:
    queue = SurfaceQueue()
    queue.offer(an_intent(), a_card("first"), ranked("a"), FormSelector())
    queue.offer(an_intent(user_initiated=False), a_card("stale", ttl=-1.0), ranked("b"), FormSelector())

    assert queue.waiting_count() == 0


# --- Next candidate ---------------------------------------------------

def test_dismissing_a_card_surfaces_the_next_candidate() -> None:
    """08-27: "if the first result is not useful, the system can surface
    another candidate".
    """
    queue = SurfaceQueue(advance_on_dismiss=True)
    candidates = ranked("first claim", "second claim", "third claim")
    composer = FormSelector()
    intent = an_intent()
    first = composer(intent, candidates)
    queue.offer(intent, first, candidates, composer)

    nxt = queue.dismiss(str(first.id), reason="not useful")

    assert nxt is not None
    assert nxt.text == "second claim"


def test_the_next_candidate_costs_no_second_query() -> None:
    """The remaining candidates were already retrieved. Advancing must
    not go back to memory.
    """
    queue = SurfaceQueue(advance_on_dismiss=True)
    candidates = ranked("first claim", "second claim")
    composer = FormSelector()
    intent = an_intent()
    first = composer(intent, candidates)
    queue.offer(intent, first, candidates, composer)

    queue.dismiss(str(first.id))

    # Nothing here can reach memory: the queue holds no client at all.
    assert not hasattr(queue, "memory")


def test_running_out_of_candidates_surfaces_nothing() -> None:
    queue = SurfaceQueue(advance_on_dismiss=True)
    candidates = ranked("only claim")
    composer = FormSelector()
    intent = an_intent()
    first = composer(intent, candidates)
    queue.offer(intent, first, candidates, composer)

    assert queue.dismiss(str(first.id)) is None
    assert [r for r in queue.records if r.disposition == "exhausted"]


def test_the_action_queue_does_not_advance_on_dismiss() -> None:
    """A proposal is composed from several claims at once, so there is no
    "next one" -- dismissing it is rejection, which the confirm gate
    records. Forcing symmetry would invent a behaviour nothing asks for.
    """
    queue = SurfaceQueue(advance_on_dismiss=False)
    candidates = ranked("first", "second")
    composer = FormSelector()
    intent = an_intent()
    first = composer(intent, candidates)
    queue.offer(intent, first, candidates, composer)

    assert queue.dismiss(str(first.id)) is None


def test_dismissing_something_that_is_not_live_changes_nothing() -> None:
    queue = SurfaceQueue()
    first = a_card("first")
    queue.offer(an_intent(), first, ranked("a"), FormSelector())

    live = queue.dismiss("00000000-0000-0000-0000-000000000000")

    assert live is not None and live.id == first.id


# --- Records ----------------------------------------------------------

def test_every_offer_and_its_disposition_is_recorded() -> None:
    """Cheap engagement data, and the seed of the ranking feedback loop."""
    queue = SurfaceQueue(advance_on_dismiss=True)
    candidates = ranked("first claim", "second claim")
    composer = FormSelector()
    intent = an_intent()
    first = composer(intent, candidates)
    queue.offer(intent, first, candidates, composer)
    queue.dismiss(str(first.id), reason="not useful")

    dispositions = [r.disposition for r in queue.records]
    assert "live" in dispositions and "dismissed" in dispositions
    assert any(r.candidate_rank == 2 for r in queue.records)


def test_the_queue_is_bounded() -> None:
    queue = SurfaceQueue(max_waiting=2)
    queue.offer(an_intent(), a_card("live"), ranked("a"), FormSelector())
    for i in range(5):
        queue.offer(an_intent(user_initiated=False), a_card(f"q{i}"), ranked("b"), FormSelector())

    assert queue.waiting_count() == 2


# --- The press: one -> next -> next, three at most, skip (09-10) -------

def _pressed(*texts: str, max_answers: int = 3):
    queue = SurfaceQueue(advance_on_dismiss=True, max_answers=max_answers)
    candidates = ranked(*texts)
    composer = FormSelector()
    intent = an_intent()
    first = composer(intent, candidates)
    queue.offer(intent, first, candidates, composer)
    return queue, first


def test_pressing_again_gives_the_next_answer_up_to_three() -> None:
    queue, first = _pressed("first", "second", "third", "fourth")

    second = queue.advance(str(first.id))
    third = queue.advance(str(second.id))

    assert (second.text, third.text) == ("second", "third")
    assert queue.live_rank() == 3


def test_the_fourth_press_is_refused_and_the_press_is_spent() -> None:
    """Three at most: the fourth press composes nothing, withdraws the
    card and records the press as exhausted, so the next press queries.
    """
    queue, first = _pressed("first", "second", "third", "fourth")
    second = queue.advance(str(first.id))
    third = queue.advance(str(second.id))

    assert queue.advance(str(third.id)) is None
    assert queue.current() is None
    assert queue.live_rank() == 0
    last = queue.records[-1]
    assert (last.disposition, last.candidate_rank) == ("exhausted", 3)
    assert "3 answers" in last.reason


def test_skip_ends_the_press_and_drops_what_remained() -> None:
    queue, first = _pressed("first", "second", "third")

    assert queue.skip(str(first.id)) is None
    assert queue.current() is None
    assert [r.reason for r in queue.records if r.disposition == "dismissed"] == ["skip"]
    # The remaining candidates are gone: nothing to advance to.
    assert queue.advance(str(first.id)) is None


def test_the_next_press_after_a_skip_starts_a_new_answer_set() -> None:
    queue, first = _pressed("first", "second")
    queue.skip(str(first.id))

    candidates = ranked("fresh")
    composer = FormSelector()
    intent = an_intent()
    queue.offer(intent, composer(intent, candidates), candidates, composer)

    assert queue.current().text == "fresh"
    assert queue.live_rank() == 1


def test_a_user_initiated_offer_with_nothing_to_show_takes_the_floor() -> None:
    """The user asked again and memory had nothing: the card from the
    earlier request must not be returned as if it answered this one."""
    queue = SurfaceQueue(advance_on_dismiss=False, clear_on_empty_offer=True)
    first = queue.offer(an_intent(), a_card("the ELIZA reminder"), ranked("a"), lambda i, c: None)
    assert first is not None

    live = queue.offer(an_intent(transcript="a different request"), None, [], lambda i, c: None)

    assert live is None
    assert queue.records[-1].disposition == "dismissed"
    assert queue.records[-1].reason == "superseded by a new request"


# --- A press that finds nothing ---------------------------------------


def test_a_press_that_finds_nothing_does_not_show_the_last_answer() -> None:
    """2026-09-22: a recall press about error types came back with the
    previous press's card about `useAsyncData`, composed minutes earlier
    for a different intent. The guard existed but was switched on for the
    proposal queue only; the recall queue is the primary press.
    """
    queue = SurfaceQueue(advance_on_dismiss=True, clear_on_empty_offer=True)
    queue.offer(an_intent(), a_card("useAsyncData caches across components"),
                ranked("a"), FormSelector())
    assert queue.current() is not None

    # The user presses again about something else and nothing composes.
    live = queue.offer(an_intent(transcript="what were the four error types"),
                       None, [], FormSelector())

    assert live is None, "the previous answer must not stand in for this press"
    assert queue.current() is None


def test_a_proactive_pass_that_finds_nothing_leaves_a_live_card_alone() -> None:
    """Only the user asking clears it. A background pass finding nothing
    is not an answer to anything, so it must not take a card away."""
    queue = SurfaceQueue(advance_on_dismiss=True, clear_on_empty_offer=True)
    queue.offer(an_intent(), a_card("still useful"), ranked("a"), FormSelector())

    live = queue.offer(an_intent(user_initiated=False), None, [], FormSelector())

    assert live is not None
    assert queue.current() is not None


def test_a_candidate_the_composer_refuses_does_not_count_as_an_answer() -> None:
    """Tour, 2026-09-26: one Next walked past four rows the composer could
    not make a card from and showed "answer 6 of 3"; the press was then
    spent at the next Next with two answers seen. The rank is what was
    SHOWN. Skipping a refused row still costs the compose call, as before."""
    queue = SurfaceQueue(advance_on_dismiss=True, max_answers=3)
    candidates = ranked("first", "noise a", "noise b", "noise c", "noise d", "second", "third")
    real = FormSelector()
    calls: list[str] = []

    def picky(intent, ranked_claims):
        calls.append(ranked_claims[0].claim["text"])
        if ranked_claims[0].claim["text"].startswith("noise"):
            return None
        return real(intent, ranked_claims)

    intent = an_intent()
    first = picky(intent, candidates)
    queue.offer(intent, first, candidates, picky)

    second = queue.advance(str(first.id))
    assert second.text == "second" and queue.live_rank() == 2, "four refusals, one answer"
    assert calls.count("noise a") == 1, "each refused row was tried once"
    third = queue.advance(str(second.id))
    assert third.text == "third" and queue.live_rank() == 3
    assert queue.advance(str(third.id)) is None, "and the fourth press is the one that is spent"


# --- revise: Regenerate with words about the card (2026-09-27) --------------------

def test_revise_keeps_the_rank_and_the_remaining_candidates() -> None:
    queue = SurfaceQueue(pause_gate=PauseGate(quiet_seconds=0.0), advance_on_dismiss=True)
    intent = an_intent(transcript="how many action units")
    composer = FormSelector(ttl_seconds=90.0)
    first = queue.offer(intent, a_card("there are 32 action units"), ranked("there are 32 action units", "second"), composer)
    assert first is not None

    revised = a_card("there are 48 action units")
    out = queue.revise(str(first.id), revised, moment="how many action units\nremove 32 and write 48", reason="revised: 32 -> 48")

    assert out is revised and queue.current() is revised
    assert queue.live_rank() == 1, "a revision spends no answer"
    assert queue.live_moment() == "how many action units\nremove 32 and write 48"
    assert queue.live_since() is not None
    assert [r.disposition for r in queue.records[-2:]] == ["dismissed", "live"]
    assert queue.records[-2].reason == "revised: 32 -> 48"
    assert queue.records[-1].intent_id == queue.records[-2].intent_id, "the same press"
    nxt = queue.advance(str(revised.id))
    assert nxt is not None and queue.live_rank() == 2, "the remaining candidates survive a revision"


def test_revising_something_that_is_not_live_changes_nothing() -> None:
    queue = SurfaceQueue(pause_gate=PauseGate(quiet_seconds=0.0), advance_on_dismiss=True)
    live = queue.offer(an_intent(), a_card("x"), ranked("x"), FormSelector(ttl_seconds=90.0))
    before = len(queue.records)

    out = queue.revise("not-the-live-id", a_card("y"))

    assert out is live and queue.current() is live and len(queue.records) == before


# --- One card on screen, recall or action (2026-10-19) -----------------


def _shared():
    recall, action = SurfaceQueue(), SurfaceQueue(advance_on_dismiss=False)
    share_slot(recall, action)
    return recall, action


def test_two_shared_queues_show_one_card_between_them() -> None:
    recall, action = _shared()
    answer, email = a_card("47 minutes"), a_card("the email")
    assert recall.offer(an_intent(user_initiated=False), answer, ranked("a"), FormSelector()).id == answer.id
    assert action.offer(an_intent(user_initiated=False), email, ranked("b"), FormSelector()) is None, "the email waits"
    assert action.current() is None and action.waiting_count() == 1
    recall.skip(str(answer.id))
    assert recall.current() is None and action.current().id == email.id, "the screen freed: the email comes up"


def test_when_the_screen_frees_the_card_offered_first_goes_next_whichever_path() -> None:
    recall, action = _shared()
    first = a_card("first answer")
    recall.offer(an_intent(user_initiated=False), first, ranked("a"), FormSelector())
    email, second = a_card("the email"), a_card("second answer")
    action.offer(an_intent(user_initiated=False), email, ranked("b"), FormSelector())
    recall.offer(an_intent(user_initiated=False), second, ranked("c"), FormSelector())
    recall.skip(str(first.id))
    # recall is asked first (as /queue does), yet the email was offered before the second answer
    assert recall.current() is None and action.current().id == email.id
    action.dismiss(str(email.id), "rejected")
    assert action.current() is None and recall.current().id == second.id


def test_a_press_takes_the_floor_from_the_other_paths_card_too() -> None:
    recall, action = _shared()
    answer = a_card("47 minutes")
    recall.offer(an_intent(user_initiated=False), answer, ranked("a"), FormSelector())
    email = a_card("the email")
    assert action.offer(an_intent(user_initiated=True), email, ranked("b"), FormSelector()).id == email.id
    assert recall.current() is None and recall.waiting_count() == 0
    assert [r.disposition for r in recall.records][-1] == "dismissed" and recall.records[-1].reason == "superseded by a new request"


def test_a_lone_queue_is_unchanged_by_the_shared_slot() -> None:
    queue = SurfaceQueue()
    assert queue.peer is None
    first = a_card("first")
    queue.offer(an_intent(user_initiated=False), first, ranked("a"), FormSelector())
    assert queue.current().id == first.id
