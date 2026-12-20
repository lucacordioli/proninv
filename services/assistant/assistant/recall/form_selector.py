"""The **Form selector** box -- "value · task · frame".

Chooses which of the three shapes a card takes, and writes its text.

Deterministic, no LLM: the diagram gives this box no T1/T2 marker, and
its three marked calls (Recall trigger, Query builder, Novelty gate) are
already accounted for. The claim's own `type` field -- which the Claim
extractor already assigns per architecture.md section 5 -- carries enough
to choose the form, so spending a fourth call to re-derive it would be
paying for something the memory layer already decided.

    decision, preference  -> value   a thing that was settled
    commitment, task      -> task    a thing someone owes
    context               -> frame   a thing that gives the moment shape

"one item" on the diagram is enforced here: the top-ranked survivor
becomes the card and the rest are dropped. The queue and pause gate that
would hold the others are the next boxes along and are not built yet.
"""

from __future__ import annotations

import re
import logging
from datetime import tzinfo
from typing import Callable, Optional

from pydantic import BaseModel

from ..models import Intent, RankedClaim, Surfaceable
from ..pipeline.llm_tiers import LLMTiers
from ..pipeline.raw_rows import parse_ts
from .recall_card import RecallCard, RecallForm

logger = logging.getLogger(__name__)

# The answer arm (2026-09-15). On the meeting memory a unit is one sentence
# and the card shows it as is. On the course memory a unit is a wiki page,
# and a card that shows a page is a dump, not an answer: "what was the
# professor's name" came back as 9 KB of the lecturer's page. With a model,
# the card is what the pages say about the moment, in two sentences, with
# the page it came from; the pages themselves stay in the backend.
ANSWER_PROMPT = """You answer, from notes of past lectures and meetings, what the speakers in a \
conversation are trying to recall.

You are given the conversation snippet and a few pages of the notes; the first page, \
"course overview", is the map of the whole (the course, who teaches it, the topics by \
lecture): read it for questions about the course as a whole, and for anything specific \
answer from the page that actually holds the detail. Answer in at most \
two plain sentences, using only what the pages say: the numbers, names, lists and \
definitions as the pages give them. Say which page you used in `source` (its subject, \
exactly as titled). If the pages do not contain what the speakers are looking for, \
set found=false and leave the answer empty. Never invent. In the conversation, the \
person's own lines ("you:") are the question, never a source: restating their own words is \
not an answer. What other people said there ("heard:" lines, a lecturer, a friend, a call) \
is a source like a "said by" block -- when it holds the answer ("the report is due on \
November 14"), answer from it and give `source` as "said just now". What such a line or \
block holds was said by someone else, never by the person: do not write "you said" of it; \
name who said it when the block does, or just state the fact. \
Answer the question itself; never describe the conversation, the speaker, their words, \
quotes or the blocks ("the quotes indicate…", "the speaker is describing…" is not an answer).

Some blocks are not notes but the raw capture: a block titled "seen in <app> at <time>" \
(or "seen on screen at <time>" when the capture could not tell which app it was) \
is the exact text that was on the speakers' screen at that time, and "said by <who> at \
<time>" the exact words spoken then -- by someone else, or by "you" earlier, never the \
question being asked now. They are recent and literal; for "what was I just \
doing / playing / reading" and "what did she just say" they are the answer. Cite such a \
block by that title, exactly.

Also say what shape the card should take, in `form`:
- "value": a settled thing -- a fact, a number, a name, a definition, a decision, a list \
  the notes give;
- "task": something owed or to be done -- a deadline, an assignment, a commitment, a \
  reminder, an exercise;
- "frame": context that gives the moment shape -- what a topic is about, who said what, \
  how things relate -- when there is no single settled value to show."""

_STOP = {"that", "this", "with", "from", "were", "have", "which", "their", "there", "about", "into", "than", "then", "they", "them", "what", "when", "your", "will", "also", "been", "being", "does", "said", "says"}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9'’-]{3,}", text.lower()) if w not in _STOP}


# Phrases that occur in ANSWER_PROMPT and in no page. 2026-09-24, tour
# scenario 10: the top candidate was the raw "Asphalt 8" row and nano answered
# "The page to use is: course overview." -- a sentence lifted from the prompt's
# description of the map. It came back found=true with text, so cache_if
# accepted it and the junk was frozen for every later press. Same failure
# class as the writer's _echoes_prompt (fold.py), same remedy: it is not an
# answer, ask once more, never cache it.
_ECHO_PHRASES = ("page to use", "map of the whole", "questions about the whole", "the first page,")


# A refusal that comes back as prose with found=true (2026-09-27, on the
# real banner: "The notes do not provide bits-per-second values for speech
# or reading..." cited to the course overview, while the bandwidth page
# holds exactly those numbers). It is a refusal, and gets the refusal's
# treatment: asked again, never cached, never shown.
_REFUSAL_OPENERS = re.compile(
    # "The sources provided (course overview, memory-api, …) do not contain"
    # was shown as an answer on 2026-09-28: the subject may be any of these
    # nouns and may carry a parenthesis before the verb.
    r"^(the (provided |given |available )?(notes|pages?|excerpts?|material|memory|wiki|text|sources?|documents?|context|information)\b[^.]{0,120}?\b(do|does|did) not (provide|mention|contain|say|give|state|include|specify|describe|cover|offer)"
    r"|there is no (mention|information|record)|no (specific|clear|explicit) (information|mention|value|number|detail)s? (is|are|was|were)?"
    r"|(i|we) (could not|cannot|can't|couldn't) find|not (mentioned|provided|stated|specified|given|available) in the (notes|pages?|excerpt))",
    re.I,
)


def _reads_as_refusal(answer: str) -> bool:
    return bool(_REFUSAL_OPENERS.match(" ".join(answer.split()).strip()))


_META = re.compile(
    r"\b(the quotes?|the speakers?\b|the person (is|was) (describing|saying|asking)|said by you|the conversation (snippet )?"
    r"(is|was|shows|indicates|mentions)|these are captured|the blocks? titled|the transcript (shows|says|indicates)"
    # an answer about the sources instead of from them (2026-09-29 regression:
    # "The page to cite is the course overview. It contains the key details…")
    r"|the page to cite|(this|the) page (contains|holds|covers|describes)|mentioned in the question|the question (asks|mentions))",
    re.I,
)


_REFUSAL_CLAUSE = re.compile(r"\b(do|does|did) not (specify|provide|mention|contain|give|state|include|say)\b|\bno (numeric|specific|exact) (value|number|figure)", re.I)


def drop_refusal_sentences(answer: str) -> str:
    """An answer with a refusal sentence in it ("… but do not specify a
    bandwidth value for speech") keeps only its other sentences; an answer
    that is all refusal comes back empty (2026-09-28 live suite)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", (answer or "").strip())
    kept = [p for p in parts if p.strip() and not _REFUSAL_CLAUSE.search(p) and not _reads_as_refusal(p)]
    return " ".join(kept).strip()


def _is_meta(answer: str) -> bool:
    """An answer about the conversation rather than to it (2026-09-28: "The
    quotes indicate the speaker is describing adding one more ballot…").
    Treated like a refusal: asked again, never shown."""
    return bool(_META.search(" ".join(answer.split())))


def _echoes_prompt(answer: str) -> bool:
    text = " ".join(answer.split()).lower()
    return any(ph in text for ph in _ECHO_PHRASES)


def _page_holding(answer: str, read: list, exclude_text: str):
    """The page among `read` that holds MORE of the answer's words than the
    text the model cited (`exclude_text`, the map); a raw row wins a tie.

    Until 2026-09-24 this gave up as soon as the map shared ANY content
    word with the answer -- "next" was enough -- so every raw-store answer
    was filed under "course overview" the moment the map mentioned one of
    its words, which it always does once a day's capture has been folded
    into it. Tour scenarios 10 and 11: the answers came from a screen row
    and a spoken turn, the cards named the map.
    """
    words = _content_words(answer)
    if not words:
        return None
    in_map = len(words & _content_words(exclude_text))
    best, best_hits = None, 0
    for c in read:
        hits = len(words & _content_words(c.text))
        if hits > best_hits:
            best, best_hits = c, hits
    if best is None:
        return None
    if best_hits > in_map or (best_hits == in_map and best.claim.get("source") == "raw"):
        return best
    return None


MAX_PAGES_READ = 3
OVERVIEW_SUBJECT = "course overview"
_NO_VERDICT = object()


class ComposedAnswer(BaseModel):
    found: bool
    answer: str = ""
    source: str = ""
    form: RecallForm = "frame"

_FORM_BY_CLAIM_TYPE: dict[str, RecallForm] = {
    "decision": "value",
    "preference": "value",
    "commitment": "task",
    "task": "task",
    "context": "frame",
}

DEFAULT_CARD_TTL_SECONDS = 90.0


class FormSelector:
    def __init__(
        self,
        ttl_seconds: float = DEFAULT_CARD_TTL_SECONDS,
        llm: Optional[LLMTiers] = None,
        context: Optional[Callable[[], str]] = None,
        tz: Optional[tzinfo] = None,
        refusal_retries: int = 1,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.llm = llm
        # How many more times a refusal ("not in these pages") is asked
        # before it is believed. One retry measured ~80 % on the tour
        # (2026-09-23); nano still refused about one sample in three on
        # scenario 10 with the right row at #1 (2026-09-24). Each extra ask
        # is another nano round trip on a press that found nothing, so this
        # is a knob (ASSISTANT_ANSWER_RETRIES), not a fixed number.
        self.refusal_retries = max(0, int(refusal_retries))
        # Raw candidates are titled by their local time; tests pass UTC.
        self.tz = tz
        # The memory's overview (the course, the lecturers, the topics by
        # lecture): read with every answer, so a question about the whole
        # does not depend on which topic page ranked first.
        self.context = context

    def __call__(self, intent: Intent, ranked: list[RankedClaim]) -> Optional[Surfaceable]:
        if not ranked:
            return None
        if self.llm is not None and intent.situation.recent_transcript.strip():
            composed = self._answer(intent, ranked)
            if composed is not _NO_VERDICT:
                return composed
            # No verdict (timeout, unparseable): the unit itself, as before.

        top = ranked[0]
        text = top.text.strip()
        if not text:
            return None

        return RecallCard(
            intent_id=intent.id,
            expires_at=Surfaceable.expiry(self.ttl_seconds),
            form=_FORM_BY_CLAIM_TYPE.get(top.claim_type, "frame"),
            text=text,
            source_summary=self._source_summary(top),
            source_claim_ids=[top.claim_id],
        )

    def _answer(self, intent: Intent, ranked: list[RankedClaim]):
        """One T2 call over the top pages; the card is the answer and names
        its page. Nothing found means no card, which the queue reports as
        exhausted for this moment; no verdict at all returns `_NO_VERDICT`
        so the caller can fall back to the unit."""
        read = ranked[:MAX_PAGES_READ]
        pages = "\n\n".join(f"### {self._title(c)}\n{c.text.strip()}" for c in read if c.text.strip())
        overview = (self.context() if self.context is not None else "").strip()
        if overview:
            pages = f"### {OVERVIEW_SUBJECT}\n{overview}\n\n{pages}"
        # The pages lead and the conversation follows (2026-09-23): the
        # overview at their head is the same text press after press, so
        # system + overview can reach the provider's prefix-cache floor,
        # which a per-press transcript in front would never let it do.
        user = f"Pages:\n\n{pages}\n\nConversation:\n{intent.situation.recent_transcript.strip()}"

        def ask() -> Optional[ComposedAnswer]:
            return self.llm.structured(
                self.llm.t2,
                ANSWER_PROMPT,
                user,
                ComposedAnswer,
                # Only keep an answer that was found. "Not found" is a
                # sample, not a fact about these pages -- see
                # LLMTiers.structured.
                cache_if=lambda c: c.found and bool(c.answer.strip()) and not _echoes_prompt(c.answer) and not _reads_as_refusal(c.answer) and not _is_meta(c.answer),
            )

        composed = ask()
        if composed is None:
            return _NO_VERDICT
        if composed.found and _echoes_prompt(composed.answer):
            logger.info("FormSelector: the model echoed the prompt (%r); asking again", composed.answer[:60])
            again = ask()
            if again is not None and again.found and not _echoes_prompt(again.answer):
                composed = again
            else:
                logger.info("FormSelector: echoed the prompt twice; no answer")
                return None
        if composed.found and _REFUSAL_CLAUSE.search(composed.answer):
            kept = drop_refusal_sentences(composed.answer)
            if kept != composed.answer.strip():
                logger.info("FormSelector: dropped the refusal sentences from the answer (%r)", composed.answer[:60])
            composed = composed.model_copy(update={"answer": kept, "found": bool(kept)})
        if composed.found and (_reads_as_refusal(composed.answer) or _is_meta(composed.answer)):
            logger.info("FormSelector: the answer reads as a refusal or is about the conversation (%r); treating it as not found", composed.answer[:60])
            composed = composed.model_copy(update={"found": False})
        asked = 1
        while (not composed.found or not composed.answer.strip()) and asked <= self.refusal_retries:
            # Ask again before believing it. The reasoning models are
            # pinned to temperature 1, so a refusal is one sample, and
            # measurably often the wrong one: 2026-09-23, two of four tour
            # questions flipped between the right answer and "the notes do
            # not give an exact number" across runs, with the number on
            # the page both times. Nothing is cached until an answer is
            # found, so this asks again rather than re-reading a refusal.
            composed = ask() or composed
            if composed.found and (_reads_as_refusal(composed.answer) or _is_meta(composed.answer)):
                composed = composed.model_copy(update={"found": False})
            asked += 1
        if not composed.found or not composed.answer.strip():
            logger.info("FormSelector: no answer in the top %d pages (asked %d times)", len(read), asked)
            return None
        source = composed.source.strip().lower()
        if source == OVERVIEW_SUBJECT and overview:
            # The model named the map. 2026-09-20: nano cited "course
            # overview" for "Gauntlet", a word only the "game" page holds.
            # When the map has none of the answer's words and a page read
            # has them, that page is the source.
            holder = _page_holding(composed.answer, read, exclude_text=overview)
            if holder is not None:
                logger.info("FormSelector: the model cited the overview; the answer's words are in %r", self._title(holder))
                source = self._title(holder).lower()
        if source == OVERVIEW_SUBJECT and overview:
            # Answered from the map itself; it cites no meeting, so the
            # top page stands in as the claim the card is filed under.
            summary, subject = "", OVERVIEW_SUBJECT
            used = read[0]
        else:
            used = next((c for c in read if self._title(c).lower() == source), read[0])
            summary = self._source_summary(used)
            # A raw block's source line already says where and when.
            subject = "" if used.claim.get("source") == "raw" else str(used.claim.get("subject") or "")
        return RecallCard(
            intent_id=intent.id,
            expires_at=Surfaceable.expiry(self.ttl_seconds),
            form=composed.form,
            text=composed.answer.strip(),
            source_summary=f"{subject} · {summary}" if subject and summary else subject or summary,
            source_claim_ids=[used.claim_id],
        )

    @staticmethod
    def _content_words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9][a-z0-9'’-]{3,}", text.lower()) if w not in _STOP}

    def _page_holding(self, answer: str, read: list[RankedClaim], exclude_text: str) -> Optional[RankedClaim]:
        return _page_holding(answer, read, exclude_text)

    def _hhmm(self, claim: dict) -> str:
        ts = parse_ts(claim.get("timestamp"))
        if ts is None:
            return "?"
        return (ts.astimezone(self.tz) if self.tz is not None else ts.astimezone()).strftime("%H:%M")

    def _seen(self, claim: dict, joiner: str) -> str:
        """Where a screen capture was seen, or that it was merely seen.

        2026-09-23: the capture engine now declines to name an app when it
        cannot tell which window the pixels belonged to -- it used to name
        whichever app macOS called frontmost, which filed a Terminal under
        "Asphalt 8". An unnamed frame reads "seen on screen"; "seen in
        screen" is what the old `or subject or 'the screen'` fallback
        produced once app_name could be empty.
        """
        where = str(claim.get("app_name") or claim.get("window_name") or "").strip()
        when = self._hhmm(claim)
        return f"seen in {where} {joiner} {when}" if where else f"seen on screen {joiner} {when}"

    def _title(self, c: RankedClaim) -> str:
        """The heading the answer model sees and cites: a page's subject,
        or, for the raw store, where and when."""
        claim = c.claim
        if claim.get("source") == "raw":
            if claim.get("kind") == "speech":
                return f"said by {claim.get('speaker') or claim.get('subject') or 'someone'} at {self._hhmm(claim)}"
            return self._seen(claim, "at")
        return str(claim.get("subject") or c.claim_id)

    def _source_summary(self, candidate: RankedClaim) -> str:
        """Section 8: the card carries "the recalled fact, its source" --
        who said it and, when the memory knows it, which meeting and
        which turns ("PM · ES2004c turns 546–549"). A wiki page cites the
        meeting it was written from the same way. The ingest timestamp is
        the fallback when nothing better is known. A raw capture cites
        where and when: "seen in Asphalt 8 · 16:32", "said by Mirna · 18:02"."""
        claim = candidate.claim
        if claim.get("source") == "raw":
            if claim.get("kind") == "speech":
                who = claim.get("speaker") or claim.get("subject")
                return f"said by {who} · {self._hhmm(claim)}" if who else f"said · {self._hhmm(claim)}"
            return self._seen(claim, "·")
        parts = [str(claim["speaker"])] if claim.get("speaker") else []
        meeting = claim.get("meeting_id")
        if meeting:
            start, end = claim.get("turn_start"), claim.get("turn_end")
            turns = f" turns {start}–{end}" if start is not None and end is not None else ""
            parts.append(f"{meeting}{turns}")
        elif claim.get("timestamp"):
            parts.append(str(claim["timestamp"]))
        return " · ".join(parts)
