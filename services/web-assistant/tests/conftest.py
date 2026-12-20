"""Shared fixtures: a scripted model, a clock, the app built on them. No
network and no real model anywhere (AGENTS.md)."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from web_assistant.app import create_app
from web_assistant.page_context import FormField, Link, PageObservation, Region

PROFILE = {"name": "Ada Rossi", "email": "ada.rossi@example.org", "passport": "YA1234567"}


class ScriptedModel:
    """`answers[schema]` is what the model returns for that schema; unscripted is None. Every call is counted."""

    def __init__(self) -> None:
        self.answers: dict[type, Any] = {}
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def structured(self, tier, system: str, user: str, schema, cache_if=None):
        with self._lock:
            self.calls.append(schema.__name__)
        return self.answers.get(schema)


class Clock:
    def __init__(self) -> None:
        self._now = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
        self._mono = 1000.0

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
        self._mono += seconds


def home() -> PageObservation:
    return PageObservation(url="http://site/", title="Trips", regions=[
        Region(id="trips", text="Lisbon 3 nights from 420 EUR. Oslo 2 nights from 380 EUR.",
               links=[Link(label="Lisbon", url="/trip/lisbon"), Link(label="Oslo", url="/trip/oslo")])])


def trip(price: str = "420 EUR") -> PageObservation:
    return PageObservation(url="http://site/trip/lisbon", title="Lisbon", regions=[
        Region(id="price", text=f"Lisbon, 3 nights, {price} per person."),
        Region(id="actions", text="Book this trip", links=[Link(label="Book this trip", url="/book/lisbon")])])


def policy(text: str = "Free cancellation up to 14 days before departure.") -> PageObservation:
    return PageObservation(url="http://site/policy", title="Cancellation policy", regions=[Region(id="cancellation", text=text)])


def booking(labels: Optional[list[str]] = None) -> PageObservation:
    names = labels or ["name", "email", "passport"]
    return PageObservation(url="http://site/book/lisbon", title="Booking: Lisbon",
                           regions=[Region(id="form", text="Booking form: " + ", ".join(names))],
                           fields=[FormField(name=n, label=n.capitalize(), required=True) for n in names])


@pytest.fixture
def llm() -> ScriptedModel:
    return ScriptedModel()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def app(llm, clock, monkeypatch):
    monkeypatch.setenv("WEB_ASSISTANT_SETTLED_SECONDS", "2")
    return create_app(llm=llm, profile=dict(PROFILE), now=clock.now, monotonic=clock.monotonic)


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


def see(client: TestClient, page: PageObservation, **signals: Any) -> dict[str, Any]:
    return client.post("/observe", json={"observation": page.model_dump(mode="json"), "signals": signals}).json()
