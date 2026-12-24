"""The scenarios of web_validation/SCENARIOS-v2.md in a real browser
(Chromium, Playwright), as test_browser.py plays those of the first run: the
host script in every page of the fixture site, the model scripted, the
assistant and the site served inside this process.

Here time is real: the veto window is one or two seconds of wall clock, and a
policy-approved route is followed by the page itself, which no test of the
core's v2 does (ProNInv's desktop app does not run policy-approved actions).
"""

from __future__ import annotations

import time

import httpx
import pytest
from playwright.sync_api import expect

from web_assistant.app import EXTENSIONS
from web_assistant.capabilities.fill_form import FormFill
from web_assistant.capabilities.navigate import Route
from web_assistant.need_inference import NeedReading

from .test_browser import FORM, OFFER_FORM, ROUTE, World, ask, browser  # noqa: F401  (the browser fixture)

WINDOW = 1.5


@pytest.fixture
def make_world(browser, monkeypatch):
    made: list[World] = []

    def make(proactive: bool = False, *, initiative: str = "", preparation: str = "", authorization: str = "", more: str = "") -> World:
        monkeypatch.setenv("WEB_ASSISTANT_EXTENSIONS", f"{EXTENSIONS},{more}" if more else EXTENSIONS)
        monkeypatch.setenv("WEB_ASSISTANT_POLICIES", initiative)
        monkeypatch.setenv("WEB_ASSISTANT_PREPARATION_POLICIES", preparation)
        monkeypatch.setenv("WEB_ASSISTANT_AUTHORIZATION_POLICIES", authorization)
        monkeypatch.setenv("WEB_ASSISTANT_ROUTE_VETO_SECONDS", str(WINDOW))
        made.append(World(browser, monkeypatch, proactive=proactive))
        return made[-1]

    yield make
    for world in made:
        world.close()
        assert not world.errors, f"the page raised: {world.errors}"


def route_shown(world: World):
    world.llm.answers = {Route: ROUTE}
    page = world.tab("/trip/lisbon")
    page.goto(world.site + "/")
    page.wait_for_selector("#wa-panel")
    ask(page, "take me to the Lisbon booking form")
    expect(page.locator("#wa-panel .wa-steps li")).to_have_count(2)
    return page


# -- W-Z1 ---------------------------------------------------------------------------

def test_wz1_the_page_follows_a_route_once_after_the_window_with_no_click(make_world) -> None:
    world = make_world(authorization="route_after_veto")
    page = route_shown(world)
    # Both interfaces say that it will be done, and by which policy.
    expect(page.locator("#wa-overlay .wa-note")).to_contain_text("unless you close or change it")
    expect(page.locator("#wa-panel .wa-note")).to_contain_text("unless you close or change it")
    assert page.locator("#wa-overlay").get_attribute("data-veto") == "route_after_veto"
    page.wait_for_url("**/book/lisbon", timeout=8000)       # nobody clicked
    runs = world.runs("done")
    outcomes = world.outcomes()["outcomes"]
    assert len(runs) == 1 and "arrived at /book/lisbon" in runs[0]["detail"]
    assert [o["outcome"] for o in outcomes] == ["approved"] and "route_after_veto" in outcomes[0]["detail"]
    assert world.submissions() == []                        # a route submits nothing


def test_wz1_rejecting_in_the_page_inside_the_window_keeps_the_page_where_it_is(make_world) -> None:
    world = make_world(authorization="route_after_veto")
    page = route_shown(world)
    page.click("#wa-panel .reject")
    time.sleep(WINDOW + 1.5)
    assert page.url.rstrip("/") == world.site and world.outcomes()["executions"] == []
    assert [o["outcome"] for o in world.outcomes()["outcomes"]] == ["rejected"]


def test_wz1_a_filled_form_is_never_submitted_by_the_window(make_world) -> None:
    world = make_world(authorization="route_after_veto")
    world.llm.answers = {FormFill: FORM}
    page = world.tab("/book/lisbon")
    ask(page, "fill in the form")
    expect(page.locator("#wa-panel .confirm")).to_be_visible()
    time.sleep(WINDOW + 1.5)
    assert page.locator("#wa-overlay").get_attribute("data-veto") == ""
    assert world.submissions() == [] and world.outcomes()["executions"] == []
    page.click("#wa-panel .confirm")                        # the person's approval still does it
    expect(page.locator("[data-region='confirmation']")).to_be_visible()
    assert len(world.submissions()) == 1


# -- W-Q1, W-X1 ------------------------------------------------------------------------

def test_wq1_the_draft_is_prepared_when_the_cursor_enters_the_form(make_world) -> None:
    world = make_world(True, preparation="prepare_in_form")
    world.llm.answers = {NeedReading: OFFER_FORM, FormFill: FORM}
    page = world.tab("/book/lisbon")
    time.sleep(1.5)                                          # the page is seen, polled, settled: nothing is prepared
    assert world.llm.calls == []
    expect(page.locator("#wa-overlay")).to_be_hidden()
    page.locator("form [name='name']").focus()
    expect(page.locator("#wa-overlay")).to_contain_text("Booking: Lisbon", timeout=5000)
    assert world.llm.calls.count("FormFill") == 1


def test_wx1_press_with_prepared_help_in_the_page(make_world) -> None:
    world = make_world(True, initiative="while_typing,hold_for_key<while_typing", preparation="prepare_in_form",
                       more="extensions.hold_for_key")
    world.llm.answers = {NeedReading: OFFER_FORM, FormFill: FORM}
    page = world.tab("/book/lisbon")
    page.locator("form [name='name']").focus()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not httpx.get(world.assistant + "/queue").json()["held"]:
        time.sleep(0.1)
    held = httpx.get(world.assistant + "/queue").json()
    assert held["live"] is None and held["held"][0]["policy"] == "hold_for_key"
    expect(page.locator("#wa-overlay")).to_be_hidden()      # prepared, and not shown
    calls = len(world.llm.calls)
    page.locator("form [name='name']").press("Alt+KeyA")
    expect(page.locator("#wa-overlay")).to_contain_text("Booking: Lisbon")
    assert len(world.llm.calls) == calls


# -- W-R1 ------------------------------------------------------------------------------

def test_wr1_switching_to_the_key_at_run_time_holds_what_the_page_would_have_shown(make_world) -> None:
    world = make_world(True, initiative="while_typing,page_settled", more="extensions.hold_for_key")
    world.llm.answers = {NeedReading: OFFER_FORM, FormFill: FORM}
    assert httpx.post(world.assistant + "/initiative/policies", json={"active": ["hold_for_key"]}).status_code == 200
    page = world.tab("/book/lisbon")
    time.sleep(1.5)                                          # long past "settled": it stays back
    expect(page.locator("#wa-overlay")).to_be_hidden()
    calls = len(world.llm.calls)
    page.keyboard.press("Alt+KeyA")
    expect(page.locator("#wa-overlay")).to_contain_text("Booking: Lisbon")
    assert len(world.llm.calls) == calls
