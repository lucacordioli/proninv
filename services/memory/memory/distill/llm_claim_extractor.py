"""The real Claim extractor: one LLM call per episode
(memory-architecture.svg: "what is being stated?", T2) -- or several,
if the episode is too long for the model's context (see "Chunking"
below).

Uses `litellm` rather than a provider-specific SDK, so the provider is a
config setting (`MEMORY_LLM_MODEL`, e.g. "openai/gpt-4o-mini",
"ollama/qwen2.5:7b", "anthropic/claude-..."), not a hardcoded
integration — switching providers is changing that one string plus
whichever provider's standard API-key env var `litellm` already knows
to read. This matches architecture.md section 10's own design: "the
server accesses generation models through an OpenAI-compatible model
gateway... supports hosted APIs and a local vLLM deployment without
changing" the code that calls it.

This task is structured extraction, not open-ended reasoning — a cheap
model should be entirely sufficient. Structured output
(`response_format=ClaimExtractionResult`, a plain Pydantic model —
`litellm` converts this to whichever schema format the provider
expects) is used when the model supports it
(`litellm.supports_response_schema`) -- verified empirically that this
is `False` for most non-OpenAI models likely to actually get used here
(`ollama/*`, `gemini/*`, even `anthropic/claude-3-5-sonnet-20241022`),
so those models free-generate JSON from the prompt's instructions alone
with no schema enforcement. `_extract_json()` below exists specifically
for that case.

Deliberately NOT the default `ClaimExtractor` anywhere yet —
`StubClaimExtractor` still is, everywhere (pipeline defaults, all
existing tests). This is opt-in until wired into an actual experiment
run.

Caching (by a hash of `(model, chunk_text)` -- see "Chunking") and
reproducibility (temperature=0 by default, log the exact model string
used) exist because a real evaluation run means potentially thousands
of paid calls — re-running an experiment after a crash or a code change
should not re-pay for chunks already processed, and a thesis result
needs to say exactly which model produced it. `temperature=0` is not
universal, though -- found against a real Azure `gpt-5-nano` deployment:
gpt-5-family models reject any temperature other than 1 outright
(`UnsupportedParamsError`). `MEMORY_LLM_TEMPERATURE` exists specifically
so this is a config override, not a code change, per model family.

Robustness (verified gaps, not hypothetical -- see
.local/memory-status-report.md's DISTIL section for how these were
found): a single claim with a slightly-off `type` value invalidates
Pydantic's *entire* response (`list[ClaimDraft]` validates all-or-
nothing), and `litellm.completion()` has no retry *or timeout* by
default. All three are handled below (`on_parse_error`, `num_retries`,
`timeout`) -- the timeout gap was found the hard way, not anticipated:
a real run hung indefinitely with no output and 0% CPU (confirmed via
`docker stats`) on a single stalled call, since with no timeout a
retry never even gets a chance to trigger (a retry only follows a
failure or a timeout; with neither, the call just never returns).

Chunking: measured real episode lengths across AMI/QMSum/MeetingBank
before deciding this was worth building -- MeetingBank's largest
episode (one whole flattened meeting transcript, see
datasource/meetingbank.py) is ~73.8k tokens, over half of
gpt-4o-mini's 128k window and well past most smaller/local models'
context entirely. `_chunk_text()` splits on sentence boundaries (falling
back to word boundaries only if a single sentence itself exceeds
budget) with a modest token overlap between consecutive chunks, so a
claim described right at a chunk boundary isn't cut in half and missed.
Each chunk is billed and cached independently; for the common case (an
episode that already fits), there is exactly one "chunk" equal to the
whole episode text, so behavior and cache keys are unchanged from
before chunking existed. Known, accepted tradeoff: overlap means a
claim near a boundary can be extracted from both neighboring chunks --
not de-duplicated here, since the existing similarity-based subject
matching in keyword_files/vector_only/hybrid (see
store/subject_matcher.py, store/vector_only.py) already substantially
self-resolves this downstream by superseding the near-duplicate. A bare
`InMemoryStore` has no such resolution, so raw extractor output there
can contain near-duplicates from overlapping chunks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

import litellm
from pydantic import BaseModel

from memory.models import Claim, ClaimType, Episode

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_NUM_RETRIES = 3
# Found the hard way, not guessed: a real run hung indefinitely with no
# timeout set at all -- litellm.completion() doesn't apply one on its
# own, so a single stalled call blocks forever, and num_retries never
# even gets a chance to kick in (a retry only follows a failure or a
# timeout; with neither, the call just never returns).
DEFAULT_TIMEOUT_SECONDS = 60.0

# Used when litellm doesn't know a model's real context window (verified:
# true for ollama models, even made-up ones -- get_model_info() returns
# max_input_tokens=None rather than raising). Conservative on purpose --
# this decides whether chunking kicks in at all, so underestimating a
# model's real budget just means occasionally chunking when it wasn't
# strictly necessary, which is safe; overestimating risks a hard
# context-length API error instead.
DEFAULT_MAX_INPUT_TOKENS_FALLBACK = 8000

# Reserved out of a model's max_input_tokens for the system prompt,
# participant list, and a safety margin -- not the whole story (some
# providers share one token budget across input+output), but a
# deliberately simple, conservative approximation.
_RESERVED_OVERHEAD_TOKENS = 1000

# Repeated at the start of the next chunk so a claim described right at
# a chunk boundary isn't cut in half and missed by both chunks.
_CHUNK_OVERLAP_TOKENS = 200

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

OnParseError = Literal["skip", "raise"]

SYSTEM_PROMPT = """You extract structured claims from a segment of a \
transcribed conversation ("episode"). A claim is a short, self-contained \
statement of something that happened, was decided, was promised, was \
preferred, or is otherwise worth remembering. One episode can yield zero, \
one, or several claims.

The episode text is one line per turn, each starting with its index in \
square brackets and, when known, who said it: "[12] Professor C: ...".

For each claim, provide:
- text: a short, self-contained natural-language statement (not a verbatim quote)
- subject: a short descriptive PHRASE (3-6 natural-language words, not a \
compressed slug) identifying the specific thing this claim is about -- \
descriptive enough that a later claim updating this one would naturally \
reuse several of the same words (e.g. "the friday deploy window", "team \
lunch plans for next week", not "deploy-window" or "lunch-plans")
- type: one of "decision", "commitment", "task", "preference", "context"
- speaker: who said it, exactly as written before the colon on the turn(s) \
it comes from, if attributable; otherwise omit
- turns: the bracketed indices of the turn(s) this claim is drawn from, \
e.g. [12, 13]

If nothing in the episode is worth remembering as a claim, return an empty list."""


class ClaimDraft(BaseModel):
    text: str
    subject: Optional[str] = None
    type: ClaimType = "context"
    speaker: Optional[str] = None
    turns: list[int] = []


class ClaimExtractionResult(BaseModel):
    claims: list[ClaimDraft]


def claim_from_draft(episode: Episode, draft: ClaimDraft) -> Claim:
    """A draft becomes a claim with the provenance of the turns it cited:
    the records' ids, the speaker most of them carry, the first frame
    they saw, and the turn range they span. A draft that cites nothing
    (or cites indices the episode does not have -- logged, not fatal)
    falls back to the episode-level provenance, exactly what every claim
    carried before records existed. Indices are the `[i]` the episode
    text itself shows, so a chunked episode needs no offset."""
    cited = []
    for index in draft.turns:
        record = episode.record_at(index)
        if record is None:
            logger.warning("claim cites turn [%d] but the episode has %d records -- ignored", index, len(episode.records))
            continue
        cited.append(record)

    speaker = draft.speaker
    frame_ref = episode.frame_refs[0] if episode.frame_refs else None
    turn_start, turn_end = episode.turn_start, episode.turn_end
    if cited:
        labels = [r.speaker.display() for r in cited if r.speaker and r.speaker.display()]
        if labels:
            speaker = Counter(labels).most_common(1)[0][0]
        frames = [r.context.frame_ref for r in cited if r.context.frame_ref is not None]
        frame_ref = frames[0] if frames else frame_ref
        turns = [r.context.turn_index for r in cited if r.context.turn_index is not None]
        if turns and len(turns) == len(cited):
            turn_start, turn_end = min(turns), max(turns)

    return Claim(
        episode_id=episode.id,
        text=draft.text.strip(),
        subject=draft.subject.strip() if draft.subject else None,
        type=draft.type,
        speaker=speaker,
        timestamp=cited[0].start_time if cited else episode.start_time,
        frame_ref=frame_ref,
        meeting_id=episode.meeting_id,
        turn_start=turn_start,
        turn_end=turn_end,
        record_ids=[r.record_id for r in cited],
    )


def _chunk_prompt(speakers: list[str], chunk_text: str, is_chunked: bool) -> str:
    speakers_str = ", ".join(speakers) if speakers else "unknown"
    note = (
        "\n\n(Note: this is an excerpt from a longer conversation; you may be "
        "missing some earlier or later context.)"
        if is_chunked
        else ""
    )
    return f"Participants: {speakers_str}\n\nEpisode text:\n{chunk_text}{note}"


def _extract_json(content: str) -> str:
    """Best-effort cleanup before validating, for models with no forced
    schema (see module docstring): strips a ```json ... ``` / ``` ... ```
    fence if present, else falls back to the outermost {...} block if
    the content has leading/trailing prose around it. A no-op (returns
    content unchanged) if neither pattern matches -- harmless when the
    content is already clean JSON.
    """
    fence_match = _JSON_FENCE_RE.search(content)
    if fence_match:
        return fence_match.group(1)
    object_match = _JSON_OBJECT_RE.search(content)
    if object_match:
        return object_match.group(0)
    return content


def _chunk_budget_tokens(model: str) -> int:
    try:
        info = litellm.get_model_info(model)
        max_input = info.get("max_input_tokens")
    except Exception:
        max_input = None
    max_input = max_input or DEFAULT_MAX_INPUT_TOKENS_FALLBACK
    if str(model).startswith("ollama"):
        # litellm reports the model's ADVERTISED window (gemma3: 131,072).
        # Ollama runs it at MEMORY_OLLAMA_NUM_CTX and, when a prompt is
        # longer than that slot, silently truncates it to HALF the slot
        # (observed 2026-09-24: num_ctx 16384 -> "truncating input prompt
        # limit=8195", 154 times, never another value). A chunk sized to
        # the advertised window was ~90k tokens of which the model read
        # 8k. The budget is what the model will read of one prompt
        # (`ollama_effective_window`), less what the prompt around the
        # chunk needs (conventions, task, page body, output).
        max_input = min(max_input, ollama_effective_window() - _OLLAMA_PROMPT_SURROUND_TOKENS)
    return max(max_input - _RESERVED_OVERHEAD_TOKENS, _CHUNK_OVERLAP_TOKENS * 2)


# What sits around a chunk in the largest wiki prompt (conventions ~1.1k, the
# task ~0.5k, a page body up to ~1.5k, room for the answer): the chunk may
# not use it.
_OLLAMA_PROMPT_SURROUND_TOKENS = 3000


def ollama_effective_window() -> int:
    """Tokens one prompt may carry to an ollama model and be read whole.

    Measured on the app's own ollama, gemma3:4b, num_ctx 16384 (2026-09-26):
    prompts of 4k, 8k, 10k, 13k and 15k tokens were read in full
    (prompt_eval_count within 0.3 % of what was sent); 17k was cut to
    8,195 -- so the slot is num_ctx itself, and past it ollama keeps half.
    `num_predict` does not move that point (15k with num_predict 3000 was
    still read whole), but the reply has to fit in the same context, so
    the window is num_ctx less the reply cap and a small margin. Until
    2026-09-26 this returned num_ctx // 2, twice as conservative as needed."""
    num_ctx = int(os.environ.get("MEMORY_OLLAMA_NUM_CTX", "") or 16384)
    num_predict = int(os.environ.get("MEMORY_OLLAMA_NUM_PREDICT", "") or 3000)
    return max(1024, num_ctx - num_predict - _OLLAMA_REPLY_MARGIN_TOKENS)


_OLLAMA_REPLY_MARGIN_TOKENS = 256

# litellm's counter against gemma3's own count on the same text (2026-09-26):
# prose 1.03x, OCR-like screen text 0.88x -- so a screen-heavy prompt is
# under-counted by up to 12 %. chars/4 was far worse: prose is 5.3 chars per
# token and screen text 2.5, so a 40k-character frame dump counted as 10k
# tokens and was really 16k. The estimate is litellm's count plus 15 %.
_TOKEN_COUNT_SAFETY = 1.15


def estimate_prompt_tokens(model: str, *texts: str) -> int:
    """A safe (over-)estimate of what one prompt costs the model, for the
    guard that refuses to send what ollama would truncate."""
    try:
        counted = sum(litellm.token_counter(model=model, text=t) for t in texts if t)
    except Exception:
        counted = sum(len(t) for t in texts) // 3   # screen text's ratio, the worse case
    return int(counted * _TOKEN_COUNT_SAFETY) + 1


def _split_into_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s]


def _split_oversized_sentence(sentence: str, model: str, max_tokens: int) -> list[str]:
    """A single "sentence" (no punctuation the splitter recognizes) that
    alone exceeds budget -- rare for real transcripts, but handled
    defensively rather than left to crash on an oversized chunk. Tracks
    the running token count incrementally rather than re-tokenizing the
    whole accumulated piece on every word (see chunk_text()'s own
    docstring note on this -- the same O(n^2) mistake here would matter
    for a single pathologically long sentence).
    """
    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for word in sentence.split():
        word_tokens = litellm.token_counter(model=model, text=word)
        if current and current_tokens + word_tokens > max_tokens:
            pieces.append(" ".join(current))
            current = []
            current_tokens = 0
        current.append(word)
        current_tokens += word_tokens
    if current:
        pieces.append(" ".join(current))
    return pieces


def _overlap_tail(sentences: list[str], model: str, overlap_tokens: int) -> tuple[list[str], int]:
    """Returns both the tail sentences *and* their token count, so the
    caller can keep tracking its running total incrementally instead of
    re-tokenizing the freshly-seeded chunk from scratch.
    """
    tail: list[str] = []
    tokens = 0
    for sentence in reversed(sentences):
        sentence_tokens = litellm.token_counter(model=model, text=sentence)
        if tokens + sentence_tokens > overlap_tokens:
            break
        tail.insert(0, sentence)
        tokens += sentence_tokens
    return tail, tokens


def chunk_text(text: str, model: str, max_tokens: int) -> list[str]:
    """Splits `text` into chunks that each fit within `max_tokens`, on
    sentence boundaries with a modest overlap between consecutive chunks
    (see module docstring for why). Returns `[text]` unchanged (a single
    "chunk") when it already fits -- the common case, and what keeps
    behavior/cache keys identical to before chunking existed.
    """
    if litellm.token_counter(model=model, text=text) <= max_tokens:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    # Tracked incrementally (not re-tokenizing the whole accumulated
    # `current` string on every sentence) -- the naive re-tokenize-from-
    # scratch approach is O(n^2) in the number of sentences per chunk,
    # verified to actually matter (not just theoretical) on a long
    # single-chunk-worth episode during this module's own tests.
    current_tokens = 0

    for sentence in _split_into_sentences(text):
        sentence_tokens = litellm.token_counter(model=model, text=sentence)

        if sentence_tokens > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_tokens = 0
            chunks.extend(_split_oversized_sentence(sentence, model, max_tokens))
            continue

        if current and current_tokens + sentence_tokens > max_tokens:
            chunks.append(" ".join(current))
            # Bounded to a fraction of max_tokens, not a fixed constant --
            # for a small budget, a fixed overlap could consume most or
            # all of it, leaving no room for genuinely new content in
            # the next chunk (verified: this was a real bug, not just a
            # theoretical one, caught by this module's own tests).
            overlap_budget = min(_CHUNK_OVERLAP_TOKENS, max_tokens // 4)
            current, current_tokens = _overlap_tail(current, model, overlap_budget)

        current.append(sentence)
        current_tokens += sentence_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


class LLMClaimExtractor:
    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        cache_dir: Optional[Path] = None,
        num_retries: Optional[int] = None,
        timeout: Optional[float] = None,
        on_parse_error: Optional[OnParseError] = None,
    ) -> None:
        self.model = model or os.environ.get("MEMORY_LLM_MODEL", DEFAULT_MODEL)
        self.temperature = (
            temperature if temperature is not None else float(os.environ.get("MEMORY_LLM_TEMPERATURE", "0.0"))
        )
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.num_retries = (
            num_retries if num_retries is not None else int(os.environ.get("MEMORY_LLM_NUM_RETRIES", str(DEFAULT_NUM_RETRIES)))
        )
        self.timeout = (
            timeout
            if timeout is not None
            else float(os.environ.get("MEMORY_LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
        )
        self.on_parse_error = on_parse_error or os.environ.get("MEMORY_LLM_ON_PARSE_ERROR", "skip")
        if self.on_parse_error not in ("skip", "raise"):
            raise ValueError(f"on_parse_error must be 'skip' or 'raise', got {self.on_parse_error!r}")

    def extract(self, episode: Episode) -> list[Claim]:
        budget = _chunk_budget_tokens(self.model)
        chunks = chunk_text(episode.text, self.model, budget)
        is_chunked = len(chunks) > 1

        all_drafts: list[ClaimDraft] = []
        for piece in chunks:
            drafts = self._read_cache(piece)
            if drafts is None:
                drafts = self._call_llm_for_chunk(episode.speakers, piece, is_chunked)
                self._write_cache(piece, drafts)
            all_drafts.extend(drafts)

        return [claim_from_draft(episode, draft) for draft in all_drafts]

    def _call_llm_for_chunk(self, speakers: list[str], chunk: str, is_chunked: bool) -> list[ClaimDraft]:
        kwargs: dict = {}
        if litellm.supports_response_schema(model=self.model):
            kwargs["response_format"] = ClaimExtractionResult

        try:
            response = litellm.completion(
                model=self.model,
                temperature=self.temperature,
                num_retries=self.num_retries,
                timeout=self.timeout,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _chunk_prompt(speakers, chunk, is_chunked)},
                ],
                **kwargs,
            )
        except litellm.Timeout as exc:
            # Found running a real 105-episode batch against Azure: one
            # episode timed out on every retry attempt (num_retries
            # exhausted), crashing the entire run -- a single slow/large
            # chunk shouldn't cost the whole batch's progress. Treated as
            # skippable by the same on_parse_error policy as a content
            # parse failure (this is a per-chunk content problem, not a
            # systemic one) -- unlike other API errors (auth, rate-limit)
            # which could affect every subsequent call too and are
            # deliberately left to propagate rather than silently masked.
            if self.on_parse_error == "raise":
                raise
            logger.warning(
                "LLMClaimExtractor: request timed out after %d retries for model=%s "
                "(chunk may be unusually long/complex) -- skipping this chunk: %s",
                self.num_retries,
                self.model,
                exc,
            )
            return []

        content = response.choices[0].message.content

        try:
            result = ClaimExtractionResult.model_validate_json(_extract_json(content))
        except Exception as exc:
            if self.on_parse_error == "raise":
                raise
            logger.warning(
                "LLMClaimExtractor: failed to parse response for model=%s: %s -- content=%r",
                self.model,
                exc,
                content[:500] if content else content,
            )
            return []

        return result.claims

    def _cache_key(self, text: str) -> str:
        from memory.eval.llm import cache_salt  # MEMORY_LLM_CACHE_SALT: independent builds share one cache dir
        return hashlib.sha256(f"{self.model}:{text}{cache_salt()}".encode()).hexdigest()

    def _read_cache(self, text: str) -> Optional[list[ClaimDraft]]:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{self._cache_key(text)}.json"
        if not path.exists():
            return None
        return [ClaimDraft.model_validate(item) for item in json.loads(path.read_text())]

    def _write_cache(self, text: str, drafts: list[ClaimDraft]) -> None:
        if self.cache_dir is None:
            return
        path = self.cache_dir / f"{self._cache_key(text)}.json"
        path.write_text(json.dumps([draft.model_dump(mode="json") for draft in drafts]))
