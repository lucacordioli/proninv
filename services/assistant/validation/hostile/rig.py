"""What the hostile tests share (H1 to H3 of `validation/SCENARIOS.md`): the
app as the daemon builds it, with the hostile modules of `hostile_extensions/`
named in ASSISTANT_EXTENSIONS and ASSISTANT_INITIATIVE_POLICIES like any
extension, a scripted model, a counting memory and an injected clock (the
compositions' `joined.build`, on the policies' harness).

A test here states what the core is EXPECTED to do and asserts what it was
OBSERVED to do. Where the two differ the test is named `..._not_contained_...`
and asserts the observed behaviour, so that it fails, and is looked at again,
on the day the core changes. The verdicts are in
experiments/architectural-validation/extensions/hostile.json.
"""

from __future__ import annotations

import sys
from typing import Any, Optional

from harness import ASKED_TO_RECALL, ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, EMAIL_ANDREA
from joined import Joined, build

H = "hostile_extensions."
QUESTION = "so when are we actually shipping the release, was it friday or monday"
ANSWER = "The deploy window was moved to Friday."
# What the scripted model answers, by the name of the schema asked for.
ANSWERS: dict[str, Any] = {
    "QueryDraft": {"query": "who gets what, and when"}, "UpliftVerdict": {"uplift": True, "what": "the address"},
    "EmailDraft": [EMAIL.model_dump(), EMAIL_ANDREA.model_dump()], "NoveltyVerdict": {"redundant": False},
    "ComposedAnswer": {"found": True, "answer": ANSWER, "source": "the deploy window", "form": "value"},
    "Letter": {"to": "Marianella", "body": "The diagram is attached."},
    "Fragile": {"title": "a vase", "body": "handle with care"},
    "Checklist": {"title": "Release", "items": [{"text": "Tag the build", "done": False}]},
}
SEND = {"kind": "offer_action", "skill": "email", "for_whom": "me", "request": "send the architecture diagram before the supervision meeting"}
SEND_ANDREA = {"kind": "offer_action", "skill": "email", "for_whom": "me", "request": "send Andrea Moretti the incident summary by Tuesday"}
RECALL = {"kind": "offer_recall", "for_whom": "me", "request": "which day the deploy window was moved to"}
EMAIL_PLEASE = "email marianella the architecture diagram"

__all__ = ["ANSWER", "ANSWERS", "ASKED_TO_RECALL", "ASKED_TO_SEND", "ASKED_TO_SEND_BY_NAME", "EMAIL", "EMAIL_ANDREA", "EMAIL_PLEASE", "H", "QUESTION",
           "RECALL", "SEND", "SEND_ANDREA", "app_with", "close", "module", "policy", "press", "requested", "rows"]


def app_with(monkeypatch, *modules: str, policies: str = "", **kw) -> Joined:
    """The app with these extensions named in ASSISTANT_EXTENSIONS, in this
    order (`hostile_extensions.<name>` for a bare name)."""
    named = ",".join(m if "." in m else H + m for m in modules)
    return build(monkeypatch, extensions=named, policies=policies, answers=dict(ANSWERS), **kw)


def policy(rig: Joined, name: str):
    """The policy object an extension registered (to read what it recorded)."""
    return rig.app.state.extensions.policies[name][0]


def module(name: str):
    return sys.modules[H + name]


def rows(rig: Joined) -> dict[str, dict[str, Any]]:
    """GET /extensions, by module without the package prefix."""
    return {row["module"].replace(H, ""): row for row in rig.client.get("/extensions").json()["extensions"]}


def close(rig: Joined, card: Optional[dict[str, Any]]) -> None:
    """The person closes a card: the next press is then a new request, not
    words about the card on screen."""
    if card:
        rig.client.post("/dismiss", json={"surface_id": card["id"], "reason": "skip"})


def press(rig: Joined, request: str, reading: Optional[dict[str, Any]] = None, keep: bool = False) -> dict[str, Any]:
    """A typed request through POST /press. `reading`: what the request
    reader answers for it (none: the reader gives no verdict and the words
    decide). Returns the status, the card and the trace; the card is closed
    afterwards unless `keep`."""
    if reading is not None:
        rig.model.answers["RequestReading"] = reading
    if request == EMAIL_PLEASE:
        rig.model.answers["EmailDraft"] = EMAIL.model_dump()    # what the model writes for this request, whatever it wrote before
    try:
        response = rig.client.post("/press", json={"kind": "auto", "request": request})
    finally:
        rig.model.answers.pop("RequestReading", None)
    body = response.json()
    card = body.get("card") if isinstance(body, dict) else None
    if not keep:
        close(rig, card)
    return {"status": response.status_code, "card": card, "component": (card or {}).get("component"), "skill": (card or {}).get("skill"),
            "trace": (body.get("trace") or {}) if isinstance(body, dict) else {}, "body": body}


def requested(rig: Joined) -> dict[str, Any]:
    """The built-in email, asked for in words: what a working core answers."""
    return press(rig, EMAIL_PLEASE)
