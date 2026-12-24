"""Keywords and horizon for a memory query -- deterministic, no model.

The raw store (screenpipe's own database) is searched by single words:
its FTS5 layer double-quotes every whitespace token and ANDs them, so a
whole sentence matches nothing and OR is not expressible. The query
builder therefore hands the memory layer a few content words next to the
query sentence. The horizon says whether the speakers reach for something
recent (their own screen, this conversation) or for an earlier lecture;
the model sets it, and these cues stand in when it does not.
"""

from __future__ import annotations

import re
from typing import Literal

Horizon = Literal["recent", "past", "any"]

STOP = {
    "that", "this", "with", "from", "were", "have", "which", "their", "there", "about", "into", "than",
    "then", "they", "them", "what", "when", "your", "will", "also", "been", "being", "does", "said", "says",
    "just", "like", "know", "think", "really", "something", "thing", "things", "some", "were", "where",
    "could", "would", "should", "going", "want", "wanted", "remember", "recall", "earlier", "today",
    "yesterday", "before", "after", "again", "still", "right", "okay", "yeah", "sorry", "actually",
    "lecture", "lectures", "meeting", "meetings", "professor", "student", "students", "speaker",
    "minute", "minutes", "hour", "hours", "second", "seconds", "week", "weeks", "month", "months",
    "next", "last", "screen", "display", "displayed", "shown", "showed", "showing", "mentioned",
    "seeing", "looking", "called", "started", "playing", "reading", "watching", "doing", "talking",
    "topic", "refers", "specific", "event", "schedule", "image", "picture", "call", "video",
}

_WORD = re.compile(r"[a-z0-9][a-z0-9'’-]{3,}")
_PROPER = re.compile(r"\b[A-Z][a-zA-Z0-9]{2,}\b")
_NUMBER = re.compile(r"\b\d[\d.,:]*\b")

_RECENT_CUES = re.compile(
    r"\b(just (said|now|did|played|read|opened|showed|mentioned)|a (minute|moment|second|while) ago|"
    r"(few|couple of) minutes ago|right now|this morning|this afternoon|today|earlier today|"
    # "just" is mandatory here (2026-09-22). Without it, "what did she
    # say about that" -- the most ordinary way to ask about anything
    # anyone ever said -- read as a recency cue, which weights the raw
    # screen store over the wiki. A question about February's lecture was
    # answered from an OCR frame of the editor that was open at the time.
    r"was i (playing|reading|watching|doing|looking)|were we (just|talking)|what did (she|he|they|you) just say|"
    r"on my screen|that (game|tab|page|window|video|song|site) i (was|had))\b",
    re.IGNORECASE,
)
_PAST_CUES = re.compile(
    r"\b(first|second|third|last|previous) (lecture|lesson|class|meeting|session)\b|\b(last|previous) (week|month)\b|\bin (february|march|april|may|june|september|october|november|december)\b",
    re.IGNORECASE,
)


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in STOP}


def keywords_for(query_text: str, transcript: str = "", max_n: int = 4) -> list[str]:
    """The words worth asking the raw store for, most specific first:
    proper nouns and numbers from the query, then content words that the
    conversation also used, then the rest by length. Lower-cased, unique,
    at most `max_n`."""
    ordered: list[str] = []

    def add(word: str) -> None:
        w = word.lower().strip("'’-.,:")
        if len(w) >= 3 and w not in STOP and w not in ordered and not any(ch in w for ch in "'’"):
            ordered.append(w)

    for m in _PROPER.findall(query_text):
        add(m)
    for m in _NUMBER.findall(query_text):
        if len(m.strip(".,:")) >= 2:
            add(m)
    said = content_words(transcript)
    words = sorted(content_words(query_text), key=lambda w: (-len(w), w))
    for w in words:
        if w in said:
            add(w)
    for w in words:
        add(w)
    return ordered[:max_n]


def horizon_of(text: str) -> Horizon:
    """"recent" when the speakers point at the last hour of their own
    doing; "past" when they name an earlier lecture; else "any"."""
    if _RECENT_CUES.search(text):
        return "recent"
    if _PAST_CUES.search(text):
        return "past"
    return "any"
