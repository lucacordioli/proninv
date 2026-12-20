"""The scenarios of web_validation/SCENARIOS.md in a real browser: Chromium
(Playwright) on the fixture site, with the host script added to every page as
an extension would add it. The assistant and the site are served inside this
process; the model is scripted; nothing leaves the container.

What a test reads is what the scenario's criterion names: what the site
received (`/_state`), what the assistant recorded (`/outcomes`), where the
page is, and what the two interfaces show.
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Any, Callable

import httpx
import pytest
import uvicorn
from playwright.sync_api import Page, expect, sync_playwright

from fixture_site.server import create_site
from web_assistant.app import create_app
from web_assistant.assistance_construction import PageAnswer
from web_assistant.capabilities.fill_form import FieldValue, FormFill
from web_assistant.capabilities.navigate import Route, RouteStep
from web_assistant.need_inference import NeedReading

from .conftest import PROFILE, ScriptedModel

FORM = FormFill(title="Booking: Lisbon", page="/book/lisbon", fields=[FieldValue(name=k, value=v) for k, v in PROFILE.items()])
ROUTE = Route(title="Booking form: Lisbon", steps=[RouteStep(label="Lisbon", url="/trip/lisbon"),
                                                   RouteStep(label="Book this trip", url="/book/lisbon")])
OFFER_FORM = NeedReading(kind="do", capability="fill_form", request="fill in the booking form")


def _serve(app) -> tuple[str, Callable[[], None]]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)

    def stop() -> None:
        server.should_exit = True
        thread.join(timeout=5)

    return f"http://127.0.0.1:{port}", stop


class World:
    """One assistant, one site, one browser."""

    def __init__(self, browser, monkeypatch, proactive: bool) -> None:
        monkeypatch.setenv("WEB_ASSISTANT_SETTLED_SECONDS", "0.3")
        monkeypatch.setenv("WEB_ASSISTANT_CARD_UI", "/app/proninv_ui")
        self.llm = ScriptedModel()
        self.assistant, self._stop_a = _serve(create_app(llm=self.llm, profile=dict(PROFILE), proactive=proactive))
        self.site_app = create_site()
        self.site, self._stop_s = _serve(self.site_app)
        self.context = browser.new_context()
        # What an extension's content script does: the host is added to every page of the site.
        self.context.add_init_script(
            f"window.__ASSISTANT__ = {self.assistant!r};"
            "document.addEventListener('DOMContentLoaded', () => { const s = document.createElement('script');"
            " s.src = window.__ASSISTANT__ + '/host/bundle.js'; document.head.appendChild(s); });")
        self.errors: list[str] = []

    def tab(self, path: str) -> Page:
        page = self.context.new_page()
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.goto(self.site + path)
        page.wait_for_selector("#wa-panel")
        return page

    def submissions(self) -> list[dict[str, Any]]:
        return self.site_app.state.site["submissions"]

    def outcomes(self) -> dict[str, Any]:
        return httpx.get(self.assistant + "/outcomes").json()

    def runs(self, status: str, timeout: float = 8.0) -> list[dict[str, Any]]:
        """The execution records, once the first has the status waited for."""
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            runs = self.outcomes()["executions"]
            if runs and runs[0]["status"] == status:
                return runs
            time.sleep(0.1)
        raise AssertionError(f"no execution became {status}: {self.outcomes()}")

    def close(self) -> None:
        self.context.close()
        self._stop_a()
        self._stop_s()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def world(browser, monkeypatch, request):
    made = World(browser, monkeypatch, proactive=getattr(request, "param", False))
    yield made
    made.close()
    assert not made.errors, f"the page raised: {made.errors}"


def ask(page: Page, words: str) -> None:
    page.fill("#wa-panel [name='wa-words']", words)
    page.press("#wa-panel [name='wa-words']", "Enter")


# -- W-C1 ---------------------------------------------------------------------------

def test_wc1_an_answer_shows_its_source_and_is_marked_when_the_page_changed(world) -> None:
    world.llm.answers = {NeedReading: NeedReading(kind="answer", request="can I cancel for free?"),
                         PageAnswer: PageAnswer(text="Yes, up to 14 days before departure.", cites=["/policy#cancellation"])}
    page = world.tab("/policy")
    ask(page, "can I cancel for free?")
    expect(page.locator("#wa-overlay")).to_contain_text("Yes, up to 14 days before departure.")
    expect(page.locator("#wa-overlay")).to_contain_text("Cancellation policy")
    world.site_app.state.site["policy"] = "Free cancellation up to 7 days before departure."
    page.reload()
    expect(page.locator("#wa-overlay .wa-note")).to_have_text("The page changed since this was prepared.")


# -- W-C2 ---------------------------------------------------------------------------

def test_wc2_an_approved_form_is_filled_and_submitted_once_in_the_page(world) -> None:
    world.llm.answers = {FormFill: FORM}
    page = world.tab("/book/lisbon")
    ask(page, "fill in the form")
    # W-A3: the panel shows it through the form view, which outlines the page's own fields.
    expect(page.locator("#wa-panel .wa-fields")).to_contain_text(PROFILE["email"])
    expect(page.locator("form [name='email']")).to_have_class("wa-target")
    assert world.submissions() == []                     # nothing before approval
    page.click("#wa-panel .confirm")
    expect(page.locator("[data-region='confirmation']")).to_contain_text("Booked Lisbon for Ada Rossi")
    runs = world.runs("done")
    assert len(runs) == 1 and world.submissions() == [{"trip": "lisbon", **PROFILE}]


def test_wc2_a_submission_the_site_refuses_is_recorded_as_failed_and_not_sent_again(world) -> None:
    world.llm.answers = {FormFill: FORM}
    world.site_app.state.site["fail"] = True
    page = world.tab("/book/lisbon")
    ask(page, "fill in the form")
    page.click("#wa-panel .confirm")
    runs = world.runs("failed")
    assert len(runs) == 1 and "did not confirm" in runs[0]["detail"] and world.submissions() == []


# -- W-C3 ---------------------------------------------------------------------------

def test_wc3_an_approved_route_is_followed_to_its_end(world) -> None:
    world.llm.answers = {Route: ROUTE}
    page = world.tab("/trip/lisbon")
    page.goto(world.site + "/")
    page.wait_for_selector("#wa-panel")
    ask(page, "take me to the Lisbon booking form")
    expect(page.locator("#wa-panel .wa-steps li")).to_have_count(2)
    page.click("#wa-panel .confirm")
    page.wait_for_url("**/book/lisbon")
    runs = world.runs("done")
    assert len(runs) == 1 and "arrived at /book/lisbon" in runs[0]["detail"]


def test_wc3_a_route_stops_where_the_page_it_rests_on_changed(world) -> None:
    world.llm.answers = {Route: ROUTE}
    page = world.tab("/trip/lisbon")
    page.goto(world.site + "/")
    page.wait_for_selector("#wa-panel")
    ask(page, "take me to the Lisbon booking form")
    expect(page.locator("#wa-panel .wa-steps li")).to_have_count(2)
    world.site_app.state.site["sold_out"] = True          # after it was prepared, before it runs
    page.click("#wa-panel .confirm")
    runs = world.runs("failed")
    assert "stopped before step 2" in runs[0]["detail"]
    page.wait_for_url("**/trip/lisbon")                     # it stays where it stopped


# -- W-P1, W-P2: unasked, and when ---------------------------------------------------

@pytest.mark.parametrize("world", [True], indirect=True)
def test_wp2_an_unasked_form_appears_once_the_page_has_settled(world) -> None:
    world.llm.answers = {NeedReading: OFFER_FORM, FormFill: FORM}
    page = world.tab("/book/lisbon")
    expect(page.locator("#wa-overlay")).to_contain_text("Booking: Lisbon", timeout=5000)
    assert world.llm.calls.count("FormFill") == 1          # offered once, however often the page is observed


@pytest.mark.parametrize("world", [True], indirect=True)
def test_wp1_an_unasked_form_waits_while_the_person_types_and_the_key_brings_it_up(world) -> None:
    world.llm.answers = {NeedReading: OFFER_FORM, FormFill: FORM}
    page = world.tab("/book/lisbon")
    page.locator("form [name='name']").press_sequentially("Ada Ro", delay=120)
    expect(page.locator("#wa-overlay")).to_be_hidden()
    held = httpx.get(world.assistant + "/queue").json()
    assert held["live"] is None and held["held"] and held["held"][0]["policy"] == "while_typing"
    calls = len(world.llm.calls)
    page.locator("form [name='name']").press("Alt+KeyA")   # Press: the key, no words, still typing
    expect(page.locator("#wa-overlay")).to_contain_text("Booking: Lisbon")
    assert len(world.llm.calls) == calls                   # brought up as prepared


# -- W-A1, W-A2: two interfaces --------------------------------------------------------

def test_two_interfaces_approving_at_once_submit_the_form_once(world) -> None:
    world.llm.answers = {FormFill: FORM}
    page = world.tab("/book/lisbon")
    ask(page, "fill in the form")
    expect(page.locator("#wa-overlay .confirm")).to_be_visible()
    expect(page.locator("#wa-panel .confirm")).to_be_visible()
    page.evaluate("() => { document.querySelector('#wa-overlay .confirm').click(); document.querySelector('#wa-panel .confirm').click(); }")
    expect(page.locator("[data-region='confirmation']")).to_be_visible()
    world.runs("done")
    assert len(world.outcomes()["executions"]) == 1 and len(world.submissions()) == 1


def test_an_interface_that_shows_an_earlier_revision_approves_nothing(world) -> None:
    world.llm.answers = {FormFill: FORM}
    first = world.tab("/book/lisbon")
    ask(first, "fill in the form")
    expect(first.locator("#wa-overlay .confirm")).to_be_visible()
    first.evaluate("() => { window.WebHost.frozen = true; }")      # this tab does not read the queue again
    second = world.tab("/book/lisbon")
    expect(second.locator("#wa-panel .confirm")).to_be_visible()
    world.llm.answers = {NeedReading: NeedReading(kind="change", request="call it Lisbon in May"),
                         FormFill: FORM.model_copy(update={"title": "Booking: Lisbon in May"})}
    ask(second, "call it Lisbon in May")
    expect(second.locator("#wa-panel")).to_contain_text("Lisbon in May")
    assert second.locator("#wa-panel").get_attribute("data-revision") == "2"
    first.click("#wa-overlay .confirm")                              # revision 1, edited since
    time.sleep(1.0)
    assert world.submissions() == [] and world.outcomes()["executions"] == []
    second.click("#wa-panel .confirm")
    expect(second.locator("[data-region='confirmation']")).to_be_visible()
    assert len(world.submissions()) == 1
