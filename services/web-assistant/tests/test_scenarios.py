"""The scenarios of web_validation/SCENARIOS.md, at the assistant's HTTP interface
(the browser plays them again in test_browser.py). Scripted model, no network."""

from __future__ import annotations

from web_assistant.assistance_construction import PageAnswer
from web_assistant.capabilities.fill_form import FieldValue, FormFill
from web_assistant.capabilities.navigate import Route, RouteStep
from web_assistant.need_inference import NeedReading

from .conftest import PROFILE, booking, home, policy, see, trip


def filled(extra: str = "") -> FormFill:
    return FormFill(title="Booking: Lisbon" + extra, page="/book/lisbon", fields=[
        FieldValue(name="name", value=PROFILE["name"]), FieldValue(name="email", value=PROFILE["email"]),
        FieldValue(name="passport", value=PROFILE["passport"])])


def confirm(client, card, approved=True, **more):
    return client.post("/confirm", json={"candidate_id": card["candidate_id"], "revision": card["revision"], "approved": approved, **more}).json()


# -- W-C1 ---------------------------------------------------------------------

def test_wc1_an_answer_names_the_region_it_rests_on_and_goes_stale_with_it(client, llm) -> None:
    see(client, policy())
    llm.answers[NeedReading] = NeedReading(kind="answer", request="can I cancel for free?")
    llm.answers[PageAnswer] = PageAnswer(text="Yes, up to 14 days before departure.", cites=["/policy#cancellation"])
    card = client.post("/ask", json={"words": "can I cancel for free?"}).json()["card"]
    assert card["kind"] == "recall_card" and card["source_claim_ids"] == ["/policy#cancellation"] and card["validity"] == "valid"
    see(client, policy("Free cancellation up to 7 days before departure."))
    assert client.get("/queue").json()["live"]["validity"] == "stale"


def test_wc1_an_answer_that_cites_nothing_it_was_handed_is_not_shown(client, llm) -> None:
    see(client, policy())
    llm.answers[NeedReading] = NeedReading(kind="answer", request="can I cancel for free?")
    llm.answers[PageAnswer] = PageAnswer(text="Yes, always.", cites=["/somewhere#else"])
    assert client.post("/ask", json={"words": "can I cancel for free?"}).json()["card"] is None


# -- W-C2 ---------------------------------------------------------------------

def test_wc2_a_form_is_filled_from_the_profile_and_runs_once(client, llm) -> None:
    see(client, booking())
    llm.answers[FormFill] = filled()
    card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    assert card["component"] == "FormFill" and card["placeholders"] == []
    assert set(card["source_claim_ids"]) == {"/book/lisbon#form", "profile:name", "profile:email", "profile:passport"}
    first = confirm(client, card)
    assert first["outcome"]["outcome"] == "approved" and first["execution"]["content"]["fields"][1]["value"] == PROFILE["email"]
    again = confirm(client, card)
    # The same approval again stands, and hands the page nothing a second time.
    assert again["outcome"]["outcome"] == "approved" and again["execution"] is None
    assert len(client.get("/outcomes").json()["executions"]) == 1


def test_wc2_a_value_no_evidence_holds_is_left_blank_and_marked(client, llm) -> None:
    see(client, booking(["name", "email", "phone"]))
    llm.answers[FormFill] = FormFill(title="Booking: Lisbon", page="/book/lisbon", fields=[
        FieldValue(name="name", value=PROFILE["name"]), FieldValue(name="email", value=PROFILE["email"]),
        FieldValue(name="phone", value="+39 02 1234567")])
    card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    assert card["placeholders"] == ["phone"] and card["content"]["fields"][2]["value"] == ""


def test_wc2_a_failed_submission_is_recorded_and_not_run_again(client, llm) -> None:
    see(client, booking())
    llm.answers[FormFill] = filled()
    card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    confirm(client, card)
    report = client.post("/executed", json={"candidate_id": card["candidate_id"], "revision": 1, "status": "failed", "detail": "the site answered 500"})
    assert report.json()["execution"]["status"] == "failed"
    confirm(client, card)
    runs = client.get("/outcomes").json()["executions"]
    assert len(runs) == 1 and runs[0]["status"] == "failed"


def test_wc2_a_form_that_changed_after_it_was_prepared_is_not_submitted(client, llm) -> None:
    see(client, booking())
    llm.answers[FormFill] = filled()
    card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    see(client, booking(["name", "email", "passport", "phone"]))
    refused = confirm(client, card)
    assert refused["outcome"]["outcome"] == "stale" and refused["execution"] is None
    assert client.get("/outcomes").json()["executions"] == []


# -- W-C3 ---------------------------------------------------------------------

def route() -> Route:
    return Route(title="Booking form: Lisbon", steps=[RouteStep(label="Lisbon", url="/trip/lisbon"),
                                                      RouteStep(label="Book this trip", url="/book/lisbon")])


def test_wc3_a_route_keeps_only_links_the_pages_show_and_stops_when_a_page_changed(client, llm) -> None:
    see(client, trip())
    see(client, home())
    llm.answers[Route] = route()
    card = client.post("/ask", json={"words": "take me to the Lisbon booking form"}).json()["card"]
    assert [s["url"] for s in card["content"]["steps"]] == ["/trip/lisbon", "/book/lisbon"]
    assert set(card["source_claim_ids"]) == {"/#trips", "/trip/lisbon#actions"}
    assert confirm(client, card)["outcome"]["outcome"] == "approved"
    step = {"candidate_id": card["candidate_id"], "revision": 1}
    assert client.post("/execution/step", json={**step, "step": 0}).json()["go"] is True
    # The trip page no longer offers the booking: the second step rests on what is gone.
    changed = trip()
    changed.regions[1].links = []
    changed.regions[1].text = "Sold out"
    see(client, changed)
    stopped = client.post("/execution/step", json={**step, "step": 1}).json()
    assert stopped["go"] is False and "step 2" in stopped["why"]
    assert client.get("/outcomes").json()["executions"][0]["status"] == "failed"


def test_wc3_a_step_no_visited_page_links_to_is_dropped(client, llm) -> None:
    see(client, home())
    llm.answers[Route] = route()
    card = client.post("/ask", json={"words": "take me to the Lisbon booking form"}).json()["card"]
    assert [s["url"] for s in card["content"]["steps"]] == ["/trip/lisbon"] and card["placeholders"] == ["/book/lisbon"]


# -- W-P1, W-P2 -----------------------------------------------------------------

def test_wp1_an_unasked_card_waits_while_the_person_types_and_comes_as_prepared(client, llm, clock) -> None:
    llm.answers[NeedReading] = NeedReading(kind="do", capability="fill_form", request="fill in the booking form")
    llm.answers[FormFill] = filled()
    made = see(client, booking(), typing=True)["offered"]
    clock.advance(5)
    state = client.get("/queue").json()
    assert made and state["live"] is None and state["waiting"] == 1 and state["held"][0]["policy"] == "while_typing"
    calls = len(llm.calls)
    clock.advance(600)                       # past its lifetime: the hold keeps it alive
    client.post("/initiative/signals", json={"typing": False})
    live = client.get("/queue").json()["live"]
    assert live["id"] == made and live["revision"] == 1 and len(llm.calls) == calls


def test_wp1_what_the_person_asked_for_is_shown_while_they_type(client, llm) -> None:
    see(client, booking(), typing=True)
    llm.answers[FormFill] = filled()
    card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    assert client.get("/queue").json()["live"]["id"] == card["id"]


def test_wp1_the_key_brings_up_the_card_kept_back(client, llm, clock) -> None:
    llm.answers[FormFill] = filled()
    made = see(client, booking(), typing=True)["offered"]
    clock.advance(5)
    calls = len(llm.calls)
    pressed = client.post("/press").json()
    assert pressed["card"]["id"] == made and pressed["trace"]["reading"] == "released" and len(llm.calls) == calls


def test_wp2_an_unasked_card_waits_until_the_page_has_settled(client, llm, clock) -> None:
    llm.answers[FormFill] = filled()
    made = see(client, booking())["offered"]
    held = client.get("/queue").json()
    assert held["live"] is None and held["held"][0]["policy"] == "page_settled"
    clock.advance(3)
    assert client.get("/queue").json()["live"]["id"] == made


# -- Ask, Press, Proactive: one construction ---------------------------------------

def test_the_three_configurations_reach_the_same_candidate(llm, clock) -> None:
    from fastapi.testclient import TestClient
    from web_assistant.app import create_app

    drafts = []
    for how in ("ask", "press", "proactive"):
        llm.answers = {FormFill: filled(), NeedReading: NeedReading(kind="do", capability="fill_form", request="fill in the form")}
        client = TestClient(create_app(llm=llm, profile=dict(PROFILE), now=clock.now, monotonic=clock.monotonic, proactive=how == "proactive"))
        see(client, booking())
        if how == "ask":
            card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
        elif how == "press":
            card = client.post("/press").json()["card"]
        else:
            clock.advance(3)
            card = client.get("/queue").json()["live"]
        drafts.append((card["component"], card["content"], sorted(card["source_claim_ids"])))
    assert drafts[0] == drafts[1] == drafts[2]


# -- two interfaces: an edit is the next revision; the earlier one runs nothing ------

def test_an_approval_of_a_revision_edited_since_runs_nothing(client, llm) -> None:
    see(client, booking())
    llm.answers[FormFill] = filled()
    first = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    llm.answers[NeedReading] = NeedReading(kind="change", request="call it Lisbon in May")
    llm.answers[FormFill] = filled(" in May")
    second = client.post("/ask", json={"words": "call it Lisbon in May"}).json()["card"]
    assert second["candidate_id"] == first["candidate_id"] and second["revision"] == 2
    stale = confirm(client, first)
    assert stale["outcome"]["outcome"] == "superseded" and stale["execution"] is None
    assert confirm(client, second)["execution"]["content"]["title"] == "Booking: Lisbon in May"
    assert len(client.get("/outcomes").json()["executions"]) == 1


# -- W-P3: a policy written for ProNInv, loaded as it is ------------------------------

def _with_time_window(monkeypatch, llm, clock, policies: str):
    from fastapi.testclient import TestClient
    from web_assistant.app import EXTENSIONS, create_app

    monkeypatch.setenv("WEB_ASSISTANT_EXTENSIONS", f"{EXTENSIONS},extensions.time_window")
    monkeypatch.setenv("WEB_ASSISTANT_POLICIES", policies)
    monkeypatch.setenv("ASSISTANT_UNASKED_HOURS", "09:00-18:00")
    monkeypatch.setenv("ASSISTANT_TIMEZONE", "UTC")
    return TestClient(create_app(llm=llm, profile=dict(PROFILE), now=clock.now, monotonic=clock.monotonic))


def test_wp3_the_time_window_of_proninv_holds_and_releases_a_web_card_unmodified(monkeypatch, llm, clock) -> None:
    client = _with_time_window(monkeypatch, llm, clock, "while_typing,time_window<while_typing")
    assert client.get("/extensions").json()["policies"] == ["time_window", "while_typing"]
    llm.answers[FormFill] = filled()
    clock.advance(10 * 3600)                              # 20:00: outside the hours
    made = see(client, booking())["offered"]
    held = client.get("/queue").json()
    assert made and held["live"] is None and held["held"][0]["policy"] == "time_window"
    calls = len(llm.calls)
    clock.advance(13 * 3600 + 60)                         # 09:01 the next day, long past its lifetime
    live = client.get("/queue").json()["live"]
    assert live["id"] == made and live["revision"] == 1 and len(llm.calls) == calls


def test_wp3_its_own_place_in_the_chain_names_a_policy_only_proninv_has(monkeypatch, llm, clock) -> None:
    """The extension asks to go before `study_hold`, a built-in policy of
    ProNInv. The web chain has none: named alone it cannot be placed, and the
    start says so. The setting's own `name<other` places it (the test above)."""
    import pytest
    from assistant.extension_api import ExtensionError

    with pytest.raises(ExtensionError, match="study_hold"):
        _with_time_window(monkeypatch, llm, clock, "while_typing,time_window")
