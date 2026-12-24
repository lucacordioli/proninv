"""The **Wizard** box (study mode, phase 1 of the October 2026 study;
architecture.md section 12, "the study"; not drawn on the recall or action
diagram).

Phase 1 is a Wizard-of-Oz study: the participant uses the ordinary app --
the key, the chat, the banner -- but no model answers. A second researcher
(the wizard) watches a control page and shows pre-written cards by fixed
rules, in each of the three modes:

  - ask       the participant types in the chat; the text reaches the
              wizard, who answers with a card, returned as the chat reply;
  - press     the participant presses the key; the wizard is told and
              shows a card, which lands in the banner as a press would;
  - proactive the wizard shows a card nobody asked for.

This module is the hand-over point between the two: a request the
participant made (`ask`, which blocks the press or chat call until the
wizard pushes a card or the wait runs out) and the push that answers it
(`resolve`, under the same lock, so a push that lands while a request waits
is its answer and a push with nothing waiting is unasked). The card itself
is built by the app from the deck entry, through the same queues, layouts
and confirm gate a model's card goes through -- what the participant sees
is the ordinary card, which is the point of the phase.

A deck is a JSON file in `ASSISTANT_STUDY_DECKS_DIR`:

    {"scenario": "supervision", "cards": [
      {"id": "t1-deadline", "task": "T1", "label": "the deadline", "kind": "recall",
       "form": "value", "title": "...", "text": "...", "points": ["..."], "source": "..."},
      {"id": "t2-email", "task": "T2", "label": "email to the professor", "kind": "action",
       "skill": "email", "content": {"to": ["..."], "subject": "...", "body": "..."}}]}

**Automatic since 2026-10-12.** The protocol's wizard acts "by fixed
rules", so the rules run themselves: the experimenter marks the task
(`POST /wizard/task`, a hotkey in the app), and the deck's card for that
task is served -- on a press, on a typed question, or `auto_delay_seconds`
after the task starts in the proactive condition. The deck's cards whose
label starts with "WRONG" are never served by the rules (they stay for a
manual push). A second request in the same task gets the task's next card
when the deck has one. `ASSISTANT_WIZARD_AUTO=0` keeps the human wizard:
every request then waits for a push from the control page.

Every wizard route is behind a token (the page carries it in its URL), and
the wizard only exists when `ASSISTANT_STUDY_WIZARD=1`. Capture is off in
phase 1, so nothing here reads what was said; the log records the request
kinds, the pushes and the task markers, and the text of each card shown
(study_log.py: no other content).
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

TASKS = ("T1", "T2", "T3")


@dataclass
class Pending:
    """What the participant is waiting on: a press, a Regenerate (a card was
    up), or a typed message (its text is shown to the wizard, never logged)."""

    kind: str
    text: str = ""
    since: float = field(default_factory=time.monotonic)

    def view(self) -> dict[str, Any]:
        return {"kind": self.kind, "text": self.text, "age_seconds": round(time.monotonic() - self.since, 1)}


class Wizard:
    """`active` is phase 1: presses and messages wait for a push. Inactive
    (phase 2, 2026-10-12) the object still serves the control page -- the
    task markers and the hold are the experimenter's in both phases -- but
    nothing waits for anyone and a push is refused."""

    def __init__(self, token: str = "", wait_seconds: float = 90.0, decks_dir: Optional[str] = None,
                 log: Optional[Callable[..., Any]] = None, active: bool = True, auto: bool = True,
                 auto_delay_seconds: float = 10.0, condition: str = "", deck: str = "") -> None:
        self.active = active
        # The rules (module docstring): on when the wizard is, unless asked off.
        self.auto = auto
        self.auto_delay_seconds = auto_delay_seconds
        self.condition = condition
        # One deck file's stem ("week-14-rollout") when the session is one call; else every deck.
        self.deck = deck
        # Set by the app: pusher(card_spec, user_initiated) -> the built answer.
        self.pusher: Optional[Callable[[dict[str, Any], bool], dict[str, Any]]] = None
        self._served: dict[str, int] = {}   # task -> how many of its cards were served
        self.token = token or secrets.token_hex(8)
        self.wait_seconds = wait_seconds
        self.decks_dir = Path(decks_dir) if decks_dir else None
        self._log = log or (lambda *a, **k: None)
        self._cv = threading.Condition()
        self._pending: Optional[Pending] = None
        self._answer: Optional[dict[str, Any]] = None
        self._generation = 0
        self.task: Optional[str] = None
        self.pushes = 0
        self.last_push: Optional[dict[str, Any]] = None

    # -- the participant's side --------------------------------------------

    def ask(self, kind: str, text: str = "") -> Optional[dict[str, Any]]:
        """Register a request and wait for the wizard's card: the answer the
        push built, or None when the wait ran out (or a newer request took
        the slot -- one at a time, the newest counts)."""
        auto = self._auto_answer(kind)
        if auto is not None:
            return auto
        with self._cv:
            self._generation += 1
            mine = self._generation
            self._pending = Pending(kind, text)
            self._answer = None
            self._cv.notify_all()
            deadline = time.monotonic() + self.wait_seconds
            while self._answer is None and self._generation == mine:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cv.wait(left)
            answer = self._answer if self._generation == mine else None
            if self._generation == mine:
                self._pending = None
                self._answer = None
            return answer

    # -- the wizard's side ----------------------------------------------------

    def resolve(self, build: Callable[[bool], dict[str, Any]]) -> tuple[dict[str, Any], bool]:
        """A push. `build(user_initiated)` makes and offers the card; run
        under the lock so a request that is waiting right now gets this card
        and no other. Returns (what was built, whether a request waited)."""
        with self._cv:
            asked = self._pending is not None
            answer = build(asked)
            self.pushes += 1
            self.last_push = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "card_id": answer.get("card_id"),
                              "deck_id": answer.get("deck_id"), "asked": asked}
            if asked:
                self._answer = answer
                self._cv.notify_all()
            return answer, asked

    def pending(self) -> Optional[dict[str, Any]]:
        with self._cv:
            return self._pending.view() if self._pending else None

    def mark_task(self, task: str, action: str) -> dict[str, Any]:
        if task not in TASKS or action not in ("start", "end"):
            raise ValueError(f"task must be one of {', '.join(TASKS)} and action start or end")
        self.task = task if action == "start" else None
        self._log(f"task_{action}", task=task)
        if action == "start":
            self._served.pop(task, None)
            if self.active and self.auto and self.condition == "proactive" and self.pusher is not None:
                threading.Thread(target=self._auto_proactive, args=(task,), name="wizard-auto", daemon=True).start()
        return {"task": self.task}

    # -- the rules ------------------------------------------------------------

    def cards_for(self, task: Optional[str]) -> list[dict[str, Any]]:
        """The deck's right cards for a task, in deck order: never one whose
        label starts with WRONG (those are the wizard's for a wrong request)."""
        if not task:
            return []
        out = []
        for deck in self.decks():
            if self.deck and Path(deck["file"]).stem != self.deck:
                continue
            for card in deck["cards"]:
                if str(card.get("task") or "") == task and not str(card.get("label") or "").upper().startswith("WRONG"):
                    out.append(card)
        return out

    def next_card(self, task: Optional[str]) -> Optional[dict[str, Any]]:
        """The task's next unserved card; the last one again after that."""
        cards = self.cards_for(task)
        if not cards:
            return None
        n = self._served.get(task, 0)
        self._served[task] = n + 1
        return cards[min(n, len(cards) - 1)]

    def _auto_answer(self, kind: str) -> Optional[dict[str, Any]]:
        """A press or a message answered by the rules, or None to wait for a
        human push (rules off, no task marked, no card for it)."""
        if not (self.active and self.auto and self.pusher is not None):
            return None
        card = self.next_card(self.task)
        if card is None:
            self._log("wizard_rule", kind=kind, task=self.task or "", served=False)
            return None
        answer = self.pusher(card, True)
        self.pushes += 1
        self.last_push = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "card_id": answer.get("card_id"),
                          "deck_id": answer.get("deck_id"), "asked": True, "rule": kind}
        self._log("wizard_rule", kind=kind, task=self.task or "", deck_id=answer.get("deck_id"), card_id=answer.get("card_id"), served=True)
        return answer

    def _auto_proactive(self, task: str) -> None:
        """Proactive condition: the task's card, unasked, a fixed delay after
        the task starts -- if the task is still the one marked."""
        time.sleep(self.auto_delay_seconds)
        if self.task != task or self.pusher is None:
            return
        card = self.next_card(task)
        if card is None:
            return
        try:
            answer = self.pusher(card, False)
        except Exception:  # a deck error must not kill the thread silently
            logger.warning("Wizard: the proactive rule could not push %s", card.get("id"), exc_info=True)
            return
        self.pushes += 1
        self.last_push = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "card_id": answer.get("card_id"),
                          "deck_id": answer.get("deck_id"), "asked": False, "rule": "proactive"}
        self._log("wizard_rule", kind="proactive", task=task, deck_id=answer.get("deck_id"), card_id=answer.get("card_id"), served=True,
                  delay_seconds=self.auto_delay_seconds)

    def check(self, token: Optional[str]) -> bool:
        return bool(token) and secrets.compare_digest(str(token), self.token)

    def requires_token(self) -> bool:
        """Phase 1 reaches the page from another machine, so the token is
        required; phase 2 serves it on this Mac only (the assistant binds
        loopback), and the experimenter opens it without one."""
        return self.active

    # -- the decks -----------------------------------------------------------

    def decks(self) -> list[dict[str, Any]]:
        """Every deck file, read on each call (they are small and the wizard
        may edit one between sessions). A file that does not parse is
        reported as a deck with an error, not hidden."""
        if self.decks_dir is None or not self.decks_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for path in sorted(self.decks_dir.glob("*.json")):
            try:
                deck = json.loads(path.read_text(encoding="utf-8"))
                cards = deck.get("cards") if isinstance(deck, dict) else None
                if not isinstance(cards, list):
                    raise ValueError("a deck is an object with a 'cards' list")
                out.append({"file": path.name, "scenario": str(deck.get("scenario") or path.stem), "cards": cards})
            except (OSError, ValueError) as exc:
                logger.warning("Wizard: deck %s unreadable: %s", path, exc)
                out.append({"file": path.name, "scenario": path.stem, "cards": [], "error": str(exc)})
        return out

    def state(self) -> dict[str, Any]:
        return {"active": self.active, "auto": self.auto, "condition": self.condition, "deck": self.deck or None,
                "pending": self.pending(), "task": self.task, "pushes": self.pushes, "last_push": self.last_push,
                "wait_seconds": self.wait_seconds, "decks_dir": str(self.decks_dir) if self.decks_dir else None,
                "cards_for_task": [c.get("id") for c in self.cards_for(self.task)]}
