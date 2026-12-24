"""The **LLM -> JSON** card variant (09-10, "UI generation: try both").

The design notes name two ways to make the card: Mirage, where a model picks
a registered component and its parameters, or LLM -> JSON, where a model
writes a description of the card and the page renders it from a schema.
The fixed card (services/ui's `recall_card` / `action_proposal`) is the
pipeline's own decision with no model near the UI. This module is the
other arm: one T2 call that *shapes* an already-composed card into a
layout -- a title, blocks, what to emphasise -- which the page renders
through a generic `json_card`.

Shaping, not deciding. The pipeline has already chosen what to say and
from which claims; the layout may rephrase the card's text into blocks,
it may not add a fact. The prompt says so, the schema keeps the blocks
short, and the page still shows the same citation.

Off by default (`ASSISTANT_CARD_RENDER=fixed`) and chosen per press, so
the study can compare the two arms on the same moments. Made once per
card that reaches the user, cached by surface id, never for a candidate
nobody sees.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from ..action.skills.base import as_text, is_nested
from ..models import Surfaceable
from .llm_tiers import LLMTiers

logger = logging.getLogger(__name__)

Render = Literal["fixed", "json"]

BlockType = Literal["text", "bullets", "quote", "kv"]


class LayoutBlock(BaseModel):
    type: BlockType
    # text / quote: one string; bullets: the items; kv: "key: value" lines.
    content: list[str] = Field(min_length=1, max_length=10)


class CardLayout(BaseModel):
    """What the page renders in the JSON arm. Bounded on purpose: a card
    is glanced at, not read."""

    title: str = Field(max_length=80)
    blocks: list[LayoutBlock] = Field(min_length=1, max_length=4)
    emphasis: Optional[int] = None          # index into blocks
    show_source: bool = True
    tone: Literal["neutral", "reminder", "warning"] = "neutral"
    followup: Optional[str] = Field(default=None, max_length=120)


class LayoutResult(BaseModel):
    layout: Optional[CardLayout] = None
    reason: str = ""                        # why there is none
    elapsed_ms: float = 0.0
    cached: bool = False


SYSTEM_PROMPT = """You lay out a small card that an assistant is about to show someone in the middle of a conversation.

You are given the card the assistant already decided to show (its text and its source) and the last thing said. Turn the card into a layout: a short title, one to four blocks, and optionally which block to emphasise.

Rules:
- Use only what the card says. Do not add facts, names, dates or numbers that are not in the card text.
- Short: the reader glances at it while talking. Prefer a title plus one or two blocks.
- The title is the subject of the card, two to six words taken from the card's own words: "Action Units and intensity levels", "Battery: kinetic, decided", "Bandwidth in BCIs". It never says what kind of card this is -- not "Recall", "Recall details", "Action", "Proposal", "Answer", "Memory", "Details", "Card" -- and no "Recall:" or "Action:" in front of it or in a block. A title that could sit on any card is wrong, and so is a sentence or the first words of the card's text ("The quotes indicate the speaker is describing…" is not a title).
- A "bullets" block splits the card's points; a "quote" block keeps a sentence verbatim; a "kv" block is for fields of a proposal ("to: ...", "when: ...").
- tone: "reminder" for a recalled decision or commitment, "warning" only if the card contradicts what was just said, otherwise "neutral".
- followup, if any, is a question the person might want answered next, in at most twelve words.
"""


class LayoutComposer:
    def __init__(self, llm: Optional[LLMTiers], enabled: bool = True) -> None:
        self.llm = llm
        self.enabled = enabled
        self._cache: dict[str, LayoutResult] = {}

    def __call__(self, surfaceable: Optional[Surfaceable], transcript: str = "") -> LayoutResult:
        if surfaceable is None:
            return LayoutResult(reason="no card to lay out")
        if not self.enabled or self.llm is None:
            return LayoutResult(reason="json render is off")
        key = str(surfaceable.id)
        if key in self._cache:
            hit = self._cache[key]
            return hit.model_copy(update={"cached": True})

        t0 = time.perf_counter()
        described = _describe(surfaceable, transcript)
        layout = self.llm.structured(self.llm.t2, SYSTEM_PROMPT, described, CardLayout)
        # The title is checked against what was asked (2026-09-27: the model
        # wrote "Recall details" over "There are 32 Action Units…"): a
        # title that names the kind, or shares no word with the card, is
        # refused and asked for once more; still wrong, the card goes out
        # without a title rather than with a wrong one.
        body = _card_body(surfaceable)
        wrong = title_is_wrong(layout.title, _card_words(surfaceable), body) if layout is not None else None
        if wrong:
            logger.info("layout: title refused -- %s ('%s'); asking again", wrong, layout.title)
            again = self.llm.structured(
                self.llm.t2, SYSTEM_PROMPT,
                described + f"\n\nYour previous title was refused: {wrong}. The title is the subject of the card in the card's own words.",
                CardLayout,
            )
            if again is not None and not title_is_wrong(again.title, _card_words(surfaceable), body):
                layout = again
            else:
                layout = layout.model_copy(update={"title": ""})
                logger.info("layout: title refused twice; the card goes out without one")
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        if layout is not None:
            layout = _without_echo(layout)
        if layout is not None and layout.emphasis is not None and not 0 <= layout.emphasis < len(layout.blocks):
            layout.emphasis = None
        result = LayoutResult(
            layout=layout,
            reason="" if layout is not None else "the layout call failed or returned no valid layout",
            elapsed_ms=elapsed,
        )
        logger.info("layout: %s in %.0f ms", "made" if layout else "none", elapsed)
        self._cache[key] = result
        return result


_KIND_TITLE = re.compile(
    r"^\s*(recall|proposal|draft|answer|memory|card|note|summary|reminder|details|information|info|result)s?"
    r"(\s+(details|card|answer|summary|note|result|info|information|found|item))?\s*[:.!]?\s*$",
    re.IGNORECASE,
)
# "card: concise summary of yesterday's actions" (2026-09-28): a kind word
# in front of a real subject is still a kind word.
_KIND_PREFIX = re.compile(r"^\s*(recall|action|proposal|card|answer|memory|draft|summary)\s*[:\-\u2013\u2014]", re.IGNORECASE)
_WORD = re.compile(r"[a-zA-Z][a-zA-Z'-]{3,}")
_STOP = frozenset("""this that with from into then than have been were what when where which about would could
should there their they them these those also just like make made please thank thanks the and for not but total""".split())


# The labels of the layout call's own input ("last thing said:", "card
# text:", a transcript's "you:") pasted back as content (2026-09-28 replay:
# a bullet read "last thing said: you: how many action units…").
_INPUT_LINE = re.compile(r"^\s*(last thing said|card text|proposal fields|what memory added|kind|form|source|you|heard)\s*:", re.I)


def _without_echo(layout: "CardLayout") -> Optional["CardLayout"]:
    blocks = []
    for b in layout.blocks:
        kept = [c for c in b.content if not _INPUT_LINE.match(c)]
        if kept:
            blocks.append(b.model_copy(update={"content": kept}))
    if not blocks:
        return None
    return layout.model_copy(update={"blocks": blocks})


def _card_body(surfaceable: Surfaceable) -> str:
    data: dict[str, Any] = surfaceable.model_dump(mode="json")
    return str(data.get("text", "")) if data.get("kind") == "recall_card" else ""


def _card_words(surfaceable: Surfaceable) -> set[str]:
    """The content words of a recall card, for the shared-word check. A
    proposal's title ("Email Sarah the recap") need not repeat a field
    word, so for a proposal only the kind-word check applies."""
    data: dict[str, Any] = surfaceable.model_dump(mode="json")
    if data.get("kind") != "recall_card":
        return set()
    return {w.lower().rstrip("s") for w in _WORD.findall(str(data.get("text", "")))} - _STOP


def title_is_wrong(title: str, card_words: set[str], body: str = "") -> Optional[str]:
    """Why a title is not about the card; None when it is. Pure. A title
    names the subject in the card's own words, never the kind of card, in
    a few words -- not the card's first sentence (2026-09-28: the title was
    the body's opening 80 characters)."""
    t = (title or "").strip()
    if not t:
        return "empty"
    if re.match(r"^\s*(source|sources|page|from)\s*:", t, re.IGNORECASE):
        # "Source: course overview" (2026-09-29): where it came from, not what it is
        return "it names the source, not the subject"
    if len(t.split()) > 8:
        return "too long: a title is two to six words"
    if len(t.split()) < 2:
        return "too short: a title is two to six words"
    # A number in the title that the card does not hold is invented
    # (2026-09-28 live suite: title "33" over a card reading "32").
    if body and any(n not in body for n in re.findall(r"\d+(?:[.,]\d+)?", t)):
        return "it holds a number the card does not"
    norm = lambda text: [w.lower().strip(".,;:!?\"'") for w in text.split()]  # noqa: E731
    head, opening = norm(t)[:5], norm(body)[:5]
    if (len(head) >= 4 and opening[: len(head)] == head) or (body.strip() and norm(t) == norm(body)):
        return "it repeats the opening of the text"
    low = t.lower()
    if _KIND_TITLE.match(t) or _KIND_PREFIX.match(t) or low.startswith("recall") or low.startswith("proposal"):
        return "it names the kind of card, not its subject"
    words = {w.lower().rstrip("s") for w in _WORD.findall(t)} - _STOP
    if card_words and not words & card_words:
        return "it shares no word with the card"
    return None


def _describe(surfaceable: Surfaceable, transcript: str) -> str:
    data: dict[str, Any] = surfaceable.model_dump(mode="json")
    kind = data.get("kind", "card")
    # No "kind:" line (2026-09-27): told the card was a recall card, the
    # model titled it "Recall details".
    lines: list[str] = []
    if kind == "recall_card":
        lines += [f"form: {data.get('form')}", f"source: {data.get('source_summary') or 'unknown'}", "", "card text:", str(data.get("text", ""))]
    elif kind == "action_proposal":
        lines += [f"skill: {data.get('skill')}", f"component: {data.get('component')}", "", "proposal fields:"]
        lines += [f"{k}: {as_text(v) if is_nested(v) else v}" for k, v in (data.get("content") or {}).items()]
        if data.get("memory_uplift"):
            lines += ["", "what memory added:", str(data["memory_uplift"])]
    else:
        lines += ["", "card:", str(data)]
    tail = (transcript or "").strip()[-600:]
    if tail:
        lines += ["", "last thing said:", tail]
    return "\n".join(lines)
