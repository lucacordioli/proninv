"""The driver of the REFACTORED code (b1): `assistant.app.create_app` with the
lifecycle ledger (`assistant/pipeline/lifecycle.py`). The rules (rules.py) and
the machine (test_lifecycle_machine.py) run on it unchanged; `--sut=b1`
selects it.

It is the b0 driver with the operations below mapped to what the refactor
added. Everything else (the fakes, the environment, how a candidate is asked
for, offered, superseded, withdrawn, held and released) is the same code path
as in sut_b0.py, so a difference between the two results is a difference
between the two systems.

    candidate_id, revision   read from every card (GET /queue, POST /press,
                             POST /chat, what the proactive loop offers). The
                             driver invents nothing: a card's `Ref` is the
                             card's own candidate (named c1, c2 in the order
                             met) and its own revision; its evidence is the
                             card's `evidence` (claim id -> version at
                             preparation) and it is valid unless its
                             `validity` says "stale" or "unverified".
    edit, "said"             POST /chat as before; the card that comes back
                             is the same candidate at its next revision.
    approve, reject          POST /confirm {candidate_id, revision, approved
                             [, edited_content]}: what the interface last
                             read. The answer's outcome is the step's
                             `decision` ("superseded", "stale", "expired" ...
                             when nothing ran).
    host_report              POST /executed {proposal_id, status, detail};
                             nothing is posted for "none". GET /outcomes
                             carries the decisions (`outcomes`) and the
                             execution outcomes (`executions`) as two lists,
                             joined here on (candidate, revision).
    evidence_update          the fake memory rewrites a claim; the system
                             asks it for versions (`versions(ids)`) when a
                             card is read and when one is approved.
    an execution             is reported with the candidate and revision of
                             the proposal the recording executor was handed:
                             the revision the approval named.

Where this differs from what the placeholder of this file expected:
`release` does not call POST /queue/release. That route brings up the oldest
card held by a policy that lets a key release it, of any kind, and no
built-in policy does; the driver releases as b0 does (the study's hold ends;
or the key, POST /study/seen and a bare POST /press, which is what the
desktop app's key sends). `prepare_unsolicited` and `withdraw` have no route
and go through the same callables as in b0 (emulated).

`guards` (class attribute, None = all on) is set on the ledger of the app
the driver builds, so that the rules can be run with one of the ledger's
checks off: `B1Driver.guards = Guards(revision=False)`.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

from assistant.pipeline.card_reviser import proposal_revision
from assistant.pipeline.lifecycle import Guards
from assistant.pipeline.request_reader import RequestReading

from .driver import Card, ExecutionSeen, OutcomeSeen, Ref, Step, View, edited_copy
from .sut_b0 import _KIND_OF_COMPONENT, _KINDS, B0Driver


class B1Driver(B0Driver):
    name = "b1"
    guards: Optional[Guards] = None

    def __init__(self, release_by: str = "policy") -> None:
        self._handles: dict[str, str] = {}      # the system's candidate_id -> the handle ("c1")
        super().__init__(release_by)
        if self.guards is not None:
            # create_app is called by the b0 constructor, which knows no guards:
            # they are set on the ledger it built, before any card exists.
            self.app.state.lifecycle.guards = self.guards

    def _take_the_clock(self) -> None:
        super()._take_the_clock()
        self._swap(importlib.import_module("assistant.pipeline.lifecycle"), "datetime",
                   importlib.import_module("assistant.models").datetime)

    # -- observations -------------------------------------------------------------

    def _candidate(self, handle: str) -> str:
        return next(system for system, name in self._handles.items() if name == handle)

    def _card(self, raw: dict[str, Any], origin: str = "unknown") -> Card:
        """A card as the API returns it. Its candidate and revision are its
        own; only the handle is the driver's."""
        system, revision = str(raw["candidate_id"]), int(raw["revision"])
        handle = self._handles.setdefault(system, f"c{len(self._handles) + 1}")
        earlier = self.card_of(handle)      # the kind and origin of a candidate are those of its first revision
        card = Card(ref=Ref(handle, revision), kind=earlier.kind if earlier else _KIND_OF_COMPONENT.get(str(raw.get("component")), "?"),
                    origin=earlier.origin if earlier else origin, content=dict(raw.get("content") or {}),
                    evidence={str(k): str(v) for k, v in (raw.get("evidence") or {}).items()},
                    system_id=str(raw["id"]), valid=raw.get("validity", "valid") == "valid")
        self._cards.setdefault(card.system_id, card)
        return card

    def executions(self) -> list[ExecutionSeen]:
        out = []
        for i, call in enumerate(list(self.executor.calls)):
            handle = self._handles.get(str(call["candidate_id"]))
            out.append(ExecutionSeen(index=i, ref=Ref(handle, int(call["revision"])) if handle else None,
                                     system_id=call["system_id"], content=call["content"]))
        return out

    def _read_outcomes(self) -> list[OutcomeSeen]:
        body = self._http().get("/outcomes").json()
        ran = {(str(a["candidate_id"]), int(a["revision"])): str(a["status"]) for a in body["executions"]}
        out = []
        for row in body["outcomes"]:
            handle = self._handles.get(str(row["candidate_id"]))
            out.append(OutcomeSeen(ref=Ref(handle, int(row["revision"])) if handle else None, system_id=str(row["proposal_id"]),
                                   decision=str(row["outcome"]), execution=ran.get((str(row["candidate_id"]), int(row["revision"])))))
        return out

    # -- editing and deciding -------------------------------------------------------

    def _edit_said(self, step: Step, interface: str, view: View) -> None:
        card = view.card
        spec = _KINDS[card.kind]
        self._edits += 1
        edited, key, value = edited_copy(card.content, self._edits)
        message = f"change the {key} to {value}"
        revision = proposal_revision(spec["schema"])
        filled = spec["schema"].model_validate(edited)
        self.llm.answers.update({
            RequestReading: RequestReading(kind="change", request=message),
            revision: revision(related=True, content=filled, note=f"{key} changed"),
            spec["schema"]: filled,       # what the supervisor's re-ask gets, if it asks
        })
        body = self._post("/chat", {"message": message})
        trace = body.get("trace", {})
        step.data["next_kind"] = trace.get("next_kind")
        raw = body.get("card")
        if trace.get("next_kind") != "revision" or raw is None or str(raw["id"]) in self._cards:
            step.note = f"not applied: {trace.get('reason') or trace.get('next_kind')}"
            return
        step.made = self._card(raw)
        step.note = "the card reviser made the next revision of the candidate"
        self.views[interface] = View(card=step.made)    # the answer to the words shows the new card

    def _decide(self, card: Card, approved: bool, edited: Optional[dict[str, Any]] = None) -> str:
        payload: dict[str, Any] = {"candidate_id": self._candidate(card.ref.candidate), "revision": card.ref.revision,
                                   "approved": approved}
        if edited is not None:
            payload["edited_content"] = edited
        return str(self._post("/confirm", payload)["outcome"]["outcome"])

    def _send_approval(self, card: Card, edited: Optional[dict[str, Any]]) -> str:
        return self._decide(card, True, edited)

    def _send_rejection(self, card: Card) -> str:
        return self._decide(card, False)

    # -- the world around a candidate ------------------------------------------------

    def _evidence_update(self, step: Step, which: int) -> None:
        ids = self.memory.ids()
        claim = ids[which % len(ids)]
        step.data.update(claim=claim, version=self.memory.update(claim))
        step.note = "the memory changed; the system asks it for versions when a card is read or approved"

    def _host_report(self, step: Step, execution: ExecutionSeen, status: str) -> None:
        if status == "none":
            step.note = "the report never arrives: nothing is posted"
            return
        answer = self._http().post("/executed", json={"proposal_id": execution.system_id, "status": status,
                                                      "detail": f"reported by the validation harness: {status}"})
        step.data["answer"] = answer.status_code
        if answer.status_code != 200:
            step.note = f"the report was not taken: {answer.json().get('detail')}"
