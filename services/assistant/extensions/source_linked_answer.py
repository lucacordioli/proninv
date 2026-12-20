"""The **Source-linked answer** (scenario C2 of the architectural validation,
services/assistant/validation/SCENARIOS.md): an answer that carries the claims
it rests on, so the app can list them and open each one. It follows the
*Recall card* box of the recall diagram (architecture.md section 8: "the
recalled fact, its source"); the view that expands the sources is
`apps/proninv/ui/adapters/source_linked_answer.js`.

It is not a capability in the sense of `CapabilityMeta` (a draft that waits
for approval): an answer is composed by the recall head, which had no
extension point at the freeze. It registers an answer decorator, the escape
recorded in experiments/architectural-validation/extensions/escapes/C2.md.

The card keeps its kind (`recall_card`) and every field it had; `sources` is
added: one entry per claim the card cites (`source_claim_ids`), with what the
claim says as memory returned it. A long text (a wiki page) is cut to
`MAX_CHARS` characters and marked `truncated`.

Switched on with `ASSISTANT_EXTENSIONS=extensions.source_linked_answer`.
"""

from __future__ import annotations

import functools
from typing import Any, Optional

from pydantic import BaseModel, create_model

from assistant.extension_api import RecallCard

# The most of a claim's text a card carries: a wiki page can be several KB.
MAX_CHARS = 1200


class Source(BaseModel):
    """One claim an answer rests on, as the person can inspect it."""

    claim_id: str
    text: str                 # what the claim says, as memory holds it
    truncated: bool = False   # the text was longer than the card carries
    subject: str = ""
    speaker: str = ""
    said_at: str = ""         # the claim's own timestamp, as memory gave it
    type: str = ""            # decision, commitment, context, ...
    status: str = ""          # active, superseded, ...


@functools.lru_cache(maxsize=None)
def sourced(card_type: type[BaseModel]) -> type[BaseModel]:
    """The card's own type with `sources` added, so whatever the card already
    carries (another decorator's field) is kept."""
    return create_model("SourcedAnswer", __base__=card_type, sources=(list[Source], []))


def source_of(claim: dict[str, Any], max_chars: int = MAX_CHARS) -> Source:
    text = str(claim.get("text") or "").strip()
    said = lambda key: str(claim.get(key) or "")   # noqa: E731
    return Source(claim_id=said("id"), text=text[:max_chars].rstrip(), truncated=len(text) > max_chars, subject=said("subject"),
                  speaker=said("speaker"), said_at=said("timestamp"), type=said("type"), status=said("status"))


class LinkSources:
    """The decorator: `(intent, ranked, card) -> card with its sources`, or
    None (the card as it is) when none of the claims it cites is among the
    candidates it was composed from."""

    def __init__(self, max_chars: int = MAX_CHARS) -> None:
        self.max_chars = max_chars

    def __call__(self, intent: Any, ranked: Any, card: RecallCard) -> Optional[RecallCard]:
        held = {candidate.claim_id: candidate.claim for candidate in ranked or []}
        sources = [source_of(held[claim_id], self.max_chars) for claim_id in card.source_claim_ids if claim_id in held]
        if not sources:
            return None
        return sourced(type(card))(**{name: getattr(card, name) for name in type(card).model_fields}, sources=sources)


def register(api) -> None:
    api.register_answer_decorator(LinkSources())
