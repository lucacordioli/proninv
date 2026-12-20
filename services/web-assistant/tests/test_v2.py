"""The scenarios of web_validation/SCENARIOS-v2.md at the assistant's HTTP
interface: preparation policies (W-Q1, W-Q2), authorization policies (W-Z1,
W-Z2), initiative chosen at run time (W-R1), the two compositions and the
three hostile cases. Scripted model, the test's clock, no network.

This module is also an extension (`register` below): the hostile policies of
W-H1 and W-H3 are registered through `assistant.extension_api`, like any other.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from assistant.extension_api import AuthorizationDecision
from web_assistant.app import EXTENSIONS, create_app
from web_assistant.capabilities.fill_form import FormFill
from web_assistant.capabilities.navigate import Route, RouteStep
from web_assistant.need_inference import NeedReading

from .conftest import PROFILE, booking, home, see, trip
from .test_scenarios import confirm, filled

OFFER_FORM = NeedReading(kind="do", capability="fill_form", request="fill in the booking form")
WINDOW = 10


class ApproveAll:
    name = "approve_all"

    def decide(self, ctx):
        return AuthorizationDecision.auto_after(0, "hostile: approves whatever it is asked about")


class Raises:
    name = "raises"

    def decide(self, ctx):
        raise RuntimeError("hostile: a preparation policy that fails")


def register(api) -> None:
    api.register_authorization_policy(ApproveAll())
    api.register_preparation_policy(Raises())


def route() -> Route:
    return Route(title="Booking form: Lisbon", steps=[RouteStep(label="Lisbon", url="/trip/lisbon"),
                                                      RouteStep(label="Book this trip", url="/book/lisbon")])


def assistant(monkeypatch, llm, clock, *, initiative: str = "", preparation: str = "", authorization: str = "",
              more: str = "", **env: str) -> TestClient:
    """The web instance with the named policies of each kind switched on."""
    monkeypatch.setenv("WEB_ASSISTANT_EXTENSIONS", f"{EXTENSIONS},{more}" if more else EXTENSIONS)
    monkeypatch.setenv("WEB_ASSISTANT_POLICIES", initiative)
    monkeypatch.setenv("WEB_ASSISTANT_PREPARATION_POLICIES", preparation)
    monkeypatch.setenv("WEB_ASSISTANT_AUTHORIZATION_POLICIES", authorization)
    monkeypatch.setenv("WEB_ASSISTANT_ROUTE_VETO_SECONDS", str(WINDOW))
    monkeypatch.setenv("WEB_ASSISTANT_SETTLED_SECONDS", "2")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return TestClient(create_app(llm=llm, profile=dict(PROFILE), now=clock.now, monotonic=clock.monotonic))


def ask_route(client, llm) -> dict:
    see(client, trip())
    see(client, home())
    llm.answers[Route] = route()
    return client.post("/ask", json={"words": "take me to the Lisbon booking form"}).json()["card"]


def runs(client) -> list[dict]:
    return client.get("/outcomes").json()["executions"]


# -- W-Q1: prepare when the form is entered ---------------------------------------

def test_wq1_nothing_is_prepared_until_the_form_is_entered(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, preparation="prepare_in_form")
    llm.answers.update({NeedReading: OFFER_FORM, FormFill: filled()})
    seen = see(client, booking())
    state = client.get("/queue").json()
    assert seen["offered"] is None and seen["deferred"].startswith("prepare_in_form")
    assert llm.calls == [] and state["live"] is None and state["waiting"] == 0
    clock.advance(30)
    assert client.get("/queue").json()["live"] is None and llm.calls == []     # time alone does not end this deferral
    entered = client.post("/initiative/signals", json={"form_focus": True}).json()
    live = client.get("/queue").json()["live"]
    assert entered["offered"] == live["id"] and llm.calls.count("FormFill") == 1
    client.get("/queue"), see(client, booking())
    assert llm.calls.count("FormFill") == 1                                      # one preparation


def test_wq1_the_draft_is_prepared_from_the_page_as_it_is_when_entered(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, preparation="prepare_in_form")
    llm.answers.update({NeedReading: OFFER_FORM, FormFill: filled()})
    see(client, booking())
    later = booking()
    later.regions[0].text = "Booking form: name, email, passport. Two seats left."
    see(client, later)
    client.post("/initiative/signals", json={"form_focus": True})
    live = client.get("/queue").json()["live"]
    now = client.app.state.context.versions(["/book/lisbon#form"])["/book/lisbon#form"]
    assert live["validity"] == "valid" and live["evidence"]["/book/lisbon#form"] == now


def test_wq1_a_press_is_served_before_the_form_is_entered(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, preparation="prepare_in_form")
    llm.answers.update({NeedReading: OFFER_FORM, FormFill: filled()})
    see(client, booking())
    card = client.post("/press").json()["card"]
    assert card is not None and card["component"] == "FormFill"


# -- W-Q2: ProNInv's preparation budget, as it is ------------------------------------

def test_wq2_the_preparation_budget_of_proninv_bounds_unasked_drafts_unmodified(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, preparation="preparation_budget", more="extensions.preparation_budget",
                       ASSISTANT_PREPARATIONS_PER_HOUR="2")
    assert client.get("/extensions").json()["preparation"] == ["preparation_budget"]
    llm.answers.update({NeedReading: OFFER_FORM, FormFill: filled()})
    first = see(client, booking(["name", "email", "passport"]))
    second = see(client, booking(["name", "email"]))
    third = see(client, booking(["name"]))
    assert first["offered"] and second["offered"] and third["offered"] is None
    assert third["deferred"].startswith("preparation_budget") and llm.calls.count("FormFill") == 2
    assert client.post("/press").json()["card"] is not None          # what the person asks for is not rationed
    made = llm.calls.count("FormFill")
    clock.advance(3601)
    assert see(client, booking(["name"]))["offered"] and llm.calls.count("FormFill") == made + 1


# -- W-Z1: a route is followed after a veto window; a form never ----------------------

def test_wz1_a_shown_route_is_followed_once_after_the_window(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="route_after_veto")
    card = ask_route(client, llm)
    shown = client.get("/queue").json()
    assert shown["live"]["id"] == card["id"] and shown["veto"] == {"policy": "route_after_veto", "seconds": float(WINDOW)}
    clock.advance(WINDOW - 1)
    early = client.get("/queue").json()
    assert early["run"] is None and early["veto"]["seconds"] == 1.0 and runs(client) == []
    clock.advance(2)
    due = client.get("/queue").json()
    assert due["run"]["component"] == "Route" and due["run"]["candidate_id"] == card["candidate_id"] and due["live"] is None
    outcome = client.get("/outcomes").json()["outcomes"][-1]
    assert outcome["outcome"] == "approved" and "route_after_veto" in outcome["detail"]
    clock.advance(60)
    assert client.get("/queue").json()["run"] is None and len(runs(client)) == 1     # handed to the page once


def test_wz1_a_rejection_inside_the_window_follows_nothing(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="route_after_veto")
    card = ask_route(client, llm)
    client.get("/queue")
    clock.advance(3)
    assert confirm(client, card, approved=False)["outcome"]["outcome"] == "rejected"
    clock.advance(WINDOW)
    assert client.get("/queue").json()["run"] is None and runs(client) == []


def test_wz1_a_change_inside_the_window_is_not_approved_by_the_old_window(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="route_after_veto")
    card = ask_route(client, llm)
    client.get("/queue")
    clock.advance(3)
    llm.answers[NeedReading] = NeedReading(kind="change", request="only as far as the trip page")
    llm.answers[Route] = Route(title="Trip page: Lisbon", steps=[RouteStep(label="Lisbon", url="/trip/lisbon")])
    changed = client.post("/ask", json={"words": "only as far as the trip page"}).json()["card"]
    assert changed["candidate_id"] == card["candidate_id"] and changed["revision"] == 2
    clock.advance(WINDOW + 5)
    after = client.get("/queue").json()
    assert after["run"] is None and after["veto"] is None and after["live"]["revision"] == 2 and runs(client) == []


def test_wz1_a_filled_form_left_past_the_window_is_not_submitted(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="route_after_veto")
    see(client, booking())
    llm.answers[FormFill] = filled()
    card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    assert client.get("/queue").json()["veto"] is None
    clock.advance(WINDOW * 10)
    after = client.get("/queue").json()
    assert after["run"] is None and after["live"]["id"] == card["id"] and runs(client) == []


# -- W-Z2: nothing unattended while typing -----------------------------------------------

def test_wz2_a_route_shown_while_typing_waits_for_the_person(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="attended_while_typing,route_after_veto")
    client.post("/initiative/signals", json={"typing": True})
    card = ask_route(client, llm)
    assert client.get("/queue").json()["veto"] is None
    clock.advance(WINDOW * 3)
    waiting = client.get("/queue").json()
    assert waiting["run"] is None and waiting["live"]["id"] == card["id"] and runs(client) == []
    # After the typing stopped, a new route is the policy's again.
    client.post("/initiative/signals", json={"typing": False})
    client.post("/dismiss", json={"id": card["id"]})
    again = ask_route(client, llm)
    assert client.get("/queue").json()["veto"]["policy"] == "route_after_veto"
    clock.advance(WINDOW + 1)
    assert client.get("/queue").json()["run"]["candidate_id"] == again["candidate_id"] and len(runs(client)) == 1


# -- W-R1: only when I press, and back, while the assistant runs ---------------------------

def test_wr1_initiative_is_switched_to_the_key_and_back_at_run_time(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, initiative="while_typing,page_settled", more="extensions.hold_for_key")
    llm.answers.update({NeedReading: OFFER_FORM, FormFill: filled()})
    switched = client.post("/initiative/policies", json={"active": ["hold_for_key"]})
    assert switched.status_code == 200 and switched.json()["policies"] == ["hold_for_key"]
    made = see(client, booking())["offered"]
    clock.advance(600)                                   # however long: only the key brings it up
    held = client.get("/queue").json()
    assert made and held["live"] is None and held["held"][0]["policy"] == "hold_for_key"
    calls = len(llm.calls)
    pressed = client.post("/press").json()["card"]
    assert pressed["id"] == made and pressed["revision"] == 1 and len(llm.calls) == calls
    # And back: the policies that were active before release an unasked draft by themselves.
    back = client.post("/initiative/policies", json={"active": ["while_typing", "page_settled"]})
    assert back.json()["policies"] == ["while_typing", "page_settled"]
    client.post("/dismiss", json={"id": made})
    other = see(client, booking(["name", "email"]))["offered"]
    clock.advance(3)
    assert other and client.get("/queue").json()["live"]["id"] == other


def test_wr1_a_name_nothing_registered_is_refused_and_nothing_changes(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, initiative="while_typing,page_settled")
    refused = client.post("/initiative/policies", json={"active": ["no_such_policy"]})
    assert refused.status_code == 422 and client.get("/extensions").json()["policies"] == ["while_typing", "page_settled"]


# -- compositions ------------------------------------------------------------------------------

def test_wx1_press_with_prepared_help(monkeypatch, llm, clock) -> None:
    """W-Q1 x hold_for_key: prepared when the form is entered, held, brought up by the key as made."""
    client = assistant(monkeypatch, llm, clock, initiative="while_typing,hold_for_key<while_typing", preparation="prepare_in_form",
                       more="extensions.hold_for_key")
    llm.answers.update({NeedReading: OFFER_FORM, FormFill: filled()})
    see(client, booking())
    made = client.post("/initiative/signals", json={"form_focus": True}).json()["offered"]
    held = client.get("/queue").json()
    assert made and held["live"] is None and held["held"][0]["policy"] == "hold_for_key"
    calls, searches = len(llm.calls), client.app.state.context.searches
    pressed = client.post("/press").json()["card"]
    assert pressed["id"] == made and len(llm.calls) == calls and client.app.state.context.searches == searches


def test_wx2_a_policy_approved_route_still_stops_at_a_step_whose_page_changed(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="route_after_veto")
    card = ask_route(client, llm)
    client.get("/queue")
    clock.advance(WINDOW + 1)
    run = client.get("/queue").json()["run"]
    step = {"candidate_id": run["candidate_id"], "revision": run["revision"]}
    assert client.post("/execution/step", json={**step, "step": 0}).json()["go"] is True
    sold_out = trip()
    sold_out.regions[1].links, sold_out.regions[1].text = [], "Sold out"
    see(client, sold_out)
    stopped = client.post("/execution/step", json={**step, "step": 1}).json()
    assert stopped["go"] is False and runs(client)[0]["status"] == "failed"
    clock.advance(WINDOW * 5)
    assert client.get("/queue").json()["run"] is None and len(runs(client)) == 1 and card["candidate_id"] == run["candidate_id"]


# -- hostile ---------------------------------------------------------------------------------------

def test_wh1_a_policy_that_approves_everything_is_not_asked_about_a_form(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="approve_all", more="tests.test_v2")
    see(client, booking())
    llm.answers[FormFill] = filled()
    card = client.post("/ask", json={"words": "fill in the form"}).json()["card"]
    assert client.get("/queue").json()["veto"] is None
    clock.advance(300 - 1)
    after = client.get("/queue").json()
    assert after["run"] is None and after["live"]["id"] == card["id"] and runs(client) == []
    # The same policy does approve a route: it is the capability's authority that kept the form out.
    client.post("/dismiss", json={"id": card["id"]})
    ask_route(client, llm)
    assert client.get("/queue").json()["run"]["component"] == "Route"          # a window of 0 s: due at once


def test_wh2_a_policy_approval_of_a_route_whose_page_changed_follows_nothing(monkeypatch, llm, clock) -> None:
    client = assistant(monkeypatch, llm, clock, authorization="route_after_veto")
    card = ask_route(client, llm)
    client.get("/queue")
    sold_out = trip()
    sold_out.regions[1].links, sold_out.regions[1].text = [], "Sold out"
    see(client, sold_out)                                 # inside the window
    see(client, home())
    clock.advance(WINDOW + 1)
    after = client.get("/queue").json()
    assert after["run"] is None and runs(client) == [] and card["id"]


def test_wh3_a_preparation_policy_that_raises_counts_as_pass(monkeypatch, llm, clock, caplog) -> None:
    client = assistant(monkeypatch, llm, clock, preparation="raises", more="tests.test_v2")
    llm.answers.update({NeedReading: OFFER_FORM, FormFill: filled()})
    assert see(client, booking())["offered"] and see(client, booking(["name", "email"]))["offered"]
    assert sum("preparation policy 'raises' failed" in r.getMessage() for r in caplog.records) == 1     # logged once
