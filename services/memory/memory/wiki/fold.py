"""**Ingest** and **query**, the gist's first two operations, at the model
boundary -- every LLM call the wiki makes goes through `Folder`.

    "The LLM reads the source, discusses key takeaways with you, writes a
     summary page in the wiki, updates the index, updates relevant entity
     and concept pages across the wiki, and appends an entry to the log."

    "The LLM searches the index or relevant pages, reads them, and
     synthesises an answer with citations."

This is the module that makes `karpathy_llm_wiki` an LLM wiki rather
than a filing system. Without it, pages are just claims grouped by
subject and the backend measures nothing the flat stores do not.

Per ingest: one call for the source summary, one **routing** call over
the index ("which pages does this source touch?", cheap as the wiki
grows because it reads the index and not the pages), then one
**rewrite** call per routed page. Per query: one **synthesis** call
over the pages the store selected. Per lint pass: one **contradiction**
call per candidate page pair.

Every prompt ends with the wiki's `conventions.md` -- the gist's third
layer, the schema. Edit that file and the next call obeys it; nothing
about the wiki's structure or voice is fixed in code alone.

**Reproducibility.** `temperature=0` and a cache keyed by
`(model, schema, system, user)` -- the same mechanism `LLMClaimExtractor`
already uses to make a paid, generative step repeatable. A page
rewritten twice from the same inputs produces the same text, so a
retrieval number over these pages is reproducible for a given cache.
That is the answer to the drift the gist's own commenters raise; it is
not a reason to avoid generating.

**Failure.** Mirrors `LLMClaimExtractor` exactly, on purpose: a timeout
(after `num_retries`) or an unparseable response is a per-call content
problem and is *skipped* under `on_parse_error="skip"` (the default) or
re-raised under `"raise"`. Auth, rate-limit and other API errors are
left to propagate, since they affect every subsequent call too and
masking them would silently produce an empty wiki. A skipped call
returns `None` and records why in `last_failure`, so the store can log
"unparseable" and not "no pages affected" -- those are different facts.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
import logging
import os
import re
from pathlib import Path
from typing import Literal, Optional, TypeVar

import litellm
from pydantic import BaseModel

from memory.distill.llm_claim_extractor import _chunk_budget_tokens, chunk_text, estimate_prompt_tokens, ollama_effective_window
from memory.models import Episode

from .page import KINDS, Kind, WikiPage

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_NUM_RETRIES = 3
MAX_PAGES_PER_INGEST = 4
# The gist says "10-15 wiki pages" for a whole wiki, not per ingest. At 15 a
# three-minute slide routed to 15 pages and one episode cost 18 model calls
# and 6 m 47 s (2026-09-24, gemma3:4b); every extra page is a rewrite AND a
# takeaways call. Four is a slide's worth of genuine subjects.

OnParseError = Literal["skip", "raise"]

T = TypeVar("T", bound=BaseModel)


class RoutedPage(BaseModel):
    """One page a source belongs on: an existing subject where one fits,
    a new one where the source introduces something the wiki has no page
    for -- the gist's "important concepts mentioned but lacking their own
    page", caught at ingest rather than left to lint."""

    subject: str
    # A plain str, coerced in `Folder.route()`: a Literal here would make
    # one off-vocabulary kind invalidate the whole reply (Pydantic
    # validates all-or-nothing) -- the same failure mode the claim
    # extractor documents for `type`. Found by this module's own tests.
    kind: str = "concept"


class AffectedPages(BaseModel):
    pages: list[RoutedPage] = []


class PageUpdate(BaseModel):
    """One page, rewritten to account for a new source. `contradicted`
    is set when the excerpt changed something the page used to say --
    the gist's "noting where new data contradicts old claims", surfaced
    so the ingest log can flag the page and a reviewer can look."""

    body: str = ""
    links: list[str] = []
    contradicted: bool = False


class SelectedPages(BaseModel):
    """Which pages to open for a question -- the gist's "reads the index
    first to find relevant pages, then drills into them"."""

    subjects: list[str] = []


class Gap(BaseModel):
    """One thing a page needs and no source has -- the gist's "data
    gaps". `subject` is the page; `missing` is what it lacks."""

    subject: str
    missing: str


class Suggestions(BaseModel):
    """Lint's second job: "data gaps", "suggesting new questions to
    investigate and new sources to look for"."""

    gaps: list[Gap] = []
    questions: list[str] = []
    sources: list[str] = []


class SourceSummary(BaseModel):
    summary: str = ""


class Answer(BaseModel):
    """A synthesised answer and the subjects of the pages it relied on --
    the gist's "answer with citations"."""

    text: str = ""
    cited: list[str] = []


class ContradictionVerdict(BaseModel):
    """Whether two pages assert incompatible things about a shared
    subject. The gist's first lint check, and the only one that cannot be
    decided mechanically."""

    contradicts: bool = False
    detail: str = ""


SUMMARY_PROMPT = """You maintain a wiki about an ongoing project, built from meeting \
transcripts. Summarise this transcript excerpt in a few plain sentences: what was \
discussed, decided, or committed to, and by whom. Write only what the excerpt supports."""

ROUTE_PROMPT = """You maintain a wiki about an ongoing project, built from meeting \
transcripts.

Given an excerpt and the wiki's index, name the pages this excerpt should update. Reuse \
an existing subject EXACTLY as written when one fits, with its existing kind. Add a new \
subject only when the excerpt introduces something with no page yet; give it a kind of \
"entity" (a person, team, tool, thing) or "concept" (a topic, decision, plan, question).

Most excerpts belong to ONE page, sometimes two: a page per genuine subject, not per \
sentence, and never a page for every noun the excerpt mentions. Name a third or a fourth \
only when the excerpt truly covers separate subjects; {max_pages} is the limit, not a \
target. A subject is what the excerpt is ABOUT -- a topic, a decision, a thing. It is \
never a window title, a file name, a slide header string, a course code, a room or a \
date, and a person's name only when the excerpt is genuinely about that person, not \
merely spoken by them. If the excerpt says nothing worth recording, return an empty list."""

REWRITE_PROMPT = """You maintain one page of a project wiki. Rewrite it to account for \
a new excerpt.

Rules:
1. The page states what is CURRENTLY true about its subject. When the excerpt changes \
   something the page used to say, state the new fact, and keep exactly one short line \
   noting the earlier statement, marked as superseded -- for example \
   "(Earlier: the deploy was monday -- superseded.)" -- so a reader can see the \
   conflict. Set `contradicted` to true in that case. Do not keep any other old wording; \
   the full history is kept elsewhere. That line is an illustration, never text to copy: \
   when the current page body is "(new page)" there is nothing to supersede, so write no \
   such line and leave `contradicted` false.
2. Write only what the excerpt and the existing page support. Add nothing else.
3. Keep it short and plain: a few sentences, or a short list where that reads better.
4. Reference other subjects in `links` when the page genuinely depends on them, using \
   subjects that exist in the wiki or that this excerpt also introduces. You may also \
   write [[subject]] inline in the body.
5. If the excerpt adds nothing to this page, return its existing body unchanged and \
   `contradicted` false."""

SELECT_PROMPT = """You answer questions from a project wiki built from meeting transcripts. \
You are shown the wiki's index -- every page with a one-line summary -- and a question.

Name the pages worth opening to answer it, most relevant first, at most {k}. Open \
every page whose summary could hold part of the answer -- the page named after the \
topic, and the pages on its parts, its methods and its examples -- not only the single \
best one; a question about a detail is usually answered on the page of the topic it \
belongs to. Return fewer than {k} only when the index has nothing else related. Use \
the subjects exactly as written in the index. If no page is relevant, return an empty \
list."""

SPECIAL_PROMPTS = {
    "overview": """You maintain `overview.md` of a project wiki built from meeting \
transcripts: what the wiki covers -- the project, the people, the main topics, and where \
to look. A map for a newcomer, not a chronicle of events. Rewrite it given its current \
text, the wiki's index, and the source just ingested. Link to pages with [[subject]]. \
Keep it short.""",
    "synthesis": """You maintain `synthesis.md` of a project wiki built from meeting \
transcripts: what the wiki currently concludes -- the decisions in force, the state of \
the work, who owns what, and the open questions. Rewrite it given its current text, the \
wiki's index, and the source just ingested. Say the current position; when something \
changed, say what it changed from in one short line. Link to pages with [[subject]]. \
Keep it short.""",
}

SUGGEST_PROMPT = """You review a project wiki built from meeting transcripts. You are \
shown its index (every page with a one-line summary) and its recent log.

Report, briefly:
- `gaps`: things a page refers to but the wiki does not actually know -- a tool or \
  person named but never described, a decision without its date or owner, a question \
  raised and never answered. Name the page's subject exactly as in the index and say \
  what is missing.
- `questions`: questions this wiki cannot yet answer but a reader would ask.
- `sources`: kinds of documents, meetings or people that would fill the gaps.
At most five of each. Nothing generic. The wiki records only what its sources say, \
so a gap is filled by a new source, never by outside knowledge."""

ANSWER_PROMPT = """You answer a question using pages from a project wiki built from \
meeting transcripts.

Rules:
1. Answer from the pages only. If they do not contain the answer, say so plainly.
2. Be concise and concrete: names, dates, decisions, owners.
3. In `cited`, list the subjects of the pages you actually relied on, exactly as given."""

CONTRADICTION_PROMPT = """You check two pages of a project wiki for contradictions.

They contradict only if they assert things that cannot both be true right now — \
different dates for the same event, different owners for the same task, a decision \
stated one way on one page and the opposite way on the other.

They do NOT contradict merely because they cover different topics, describe different \
stages of the same thing, or one is more detailed than the other. Two pages can \
disagree in emphasis without disagreeing in fact.

When they contradict, quote in one sentence exactly which two statements clash. When \
uncertain, answer false — a false alarm sends someone to read two pages for nothing."""


class Folder:
    """Every model call the wiki makes."""

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        cache_dir: Optional[Path] = None,
        num_retries: Optional[int] = None,
        timeout: Optional[float] = None,
        max_pages: int = MAX_PAGES_PER_INGEST,
        on_parse_error: Optional[OnParseError] = None,
        conventions: str = "",
    ) -> None:
        self.model = model or os.environ.get("MEMORY_WIKI_MODEL") or os.environ.get(
            "MEMORY_LLM_MODEL", DEFAULT_MODEL
        )
        # The query path (select the pages, synthesise an answer) may run on
        # a different, faster model than the writer: a press waits on it,
        # an ingest does not. Defaults to the writer's model.
        self.query_model = os.environ.get("MEMORY_WIKI_QUERY_MODEL", "").strip() or self.model
        self.temperature = (
            temperature
            if temperature is not None
            else float(os.environ.get("MEMORY_LLM_TEMPERATURE", "0.0"))
        )
        self.query_temperature = float(os.environ.get("MEMORY_WIKI_QUERY_TEMPERATURE", "0.0"))
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.num_retries = (
            num_retries
            if num_retries is not None
            else int(os.environ.get("MEMORY_LLM_NUM_RETRIES", str(DEFAULT_NUM_RETRIES)))
        )
        self.timeout = (
            timeout
            if timeout is not None
            else float(os.environ.get("MEMORY_LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
        )
        self.max_pages = max_pages
        self.on_parse_error: OnParseError = on_parse_error or os.environ.get("MEMORY_LLM_ON_PARSE_ERROR", "skip")  # type: ignore[assignment]
        if self.on_parse_error not in ("skip", "raise"):
            raise ValueError(f"on_parse_error must be 'skip' or 'raise', got {self.on_parse_error!r}")
        # The schema layer. The store sets this from `conventions.md`
        # when it opens the wiki; it is appended to every prompt.
        self.conventions = conventions
        # Why the most recent call returned None, if it did.
        self.last_failure: Optional[str] = None

    # -- ingest --------------------------------------------------------

    def summarise_source(self, episode: Episode) -> Optional[str]:
        """The gist's "writes a summary page in the wiki" -- one page per
        source, so a page can cite where a statement came from. A source
        longer than the model's window is summarised chunk by chunk and
        the summaries joined."""
        parts: list[str] = []
        for piece, chunked in self._chunks(episode):
            answer = self._call(SUMMARY_PROMPT, _excerpt(episode, piece, chunked), SourceSummary)
            if answer is None:
                return None
            parts.append(answer.summary.strip())
        return " ".join(p for p in parts if p)

    def route(self, episode: Episode, existing: list[WikiPage], recent: str = "") -> Optional[list[RoutedPage]]:
        """Which pages does this source touch? Reads the index (and the
        recent log), not the pages. `None` means a call failed; `[]`
        means the model said nothing here is worth recording. A chunked
        source is routed chunk by chunk and the subjects unioned."""
        from .index_page import listing  # local: index_page imports page, not fold

        seen: set[str] = set()
        out: list[RoutedPage] = []
        for piece, chunked in self._chunks(episode):
            answer = self._call(
                ROUTE_PROMPT.format(max_pages=self.max_pages),
                f"Index:\n{listing(existing)}\n\nRecent log:\n{recent or '(nothing yet)'}"
                f"\n\n{_excerpt(episode, piece, chunked)}",
                AffectedPages,
            )
            if answer is None:
                return None
            for routed in answer.pages:
                subject = " ".join(routed.subject.split())
                if not subject or subject.lower() in seen:
                    continue
                seen.add(subject.lower())
                kind = routed.kind if routed.kind in KINDS else "concept"
                out.append(RoutedPage(subject=subject, kind=kind))
        return out[: self.max_pages]

    def rewrite(
        self,
        subject: str,
        current_body: str,
        episode: Episode,
        kind: Kind = "concept",
        emphasis: str = "",
    ) -> Optional[PageUpdate]:
        """A chunked source rewrites the page once per chunk, each chunk
        seeing the body the previous one produced. `emphasis` is the
        reviewer's note -- the gist's "guide the LLM on what to
        emphasize" -- and goes into every rewrite for this source."""
        body = current_body
        links: list[str] = []
        contradicted = False
        note = f"\n\nThe reviewer asks you to emphasise: {emphasis.strip()}" if emphasis.strip() else ""
        for piece, chunked in self._chunks(episode):
            update = self._call(
                REWRITE_PROMPT,
                # The excerpt is identical across every rewrite of one ingest, so it
                # leads and the per-page part follows (2026-09-23, prefix cache).
                f"{_excerpt(episode, piece, chunked)}\n\nPage subject: {subject} ({kind})"
                f"\n\nCurrent page body:\n{body or '(new page)'}{note}",
                PageUpdate,
            )
            if update is None:
                return None
            body = update.body
            if _echoes_prompt(body):
                # Small models return the prompt's own placeholders as the
                # page ("(new page)", "(Previously: ...)") -- bench 2026-09-18.
                # That is not a page; the call counts as failed.
                self.last_failure = "model echoed the prompt instead of writing the page"
                logger.warning("wiki fold: %s (%s)", self.last_failure, subject)
                return None
            links = update.links or links
            contradicted = contradicted or update.contradicted
        # The reply is checked against what was asked (AGENTS.md): a rewrite
        # keeps what the page said and adds the excerpt, so a body that came
        # back at under 40 % of its size has dropped facts. Not refused --
        # a genuine consolidation exists -- but said out loud, once per page.
        if len(current_body) > 600 and len(body) < 0.4 * len(current_body):
            self.last_failure = None
            logger.warning("wiki fold: the rewrite of %r shrank the page from %d to %d characters -- content may have been dropped",
                           subject, len(current_body), len(body))
        return PageUpdate(body=body, links=links, contradicted=contradicted)

    def special(self, name: str, current_body: str, index_listing: str, source_summary: str) -> Optional[PageUpdate]:
        """`overview.md` / `synthesis.md`, rewritten after an ingest from
        their current text, the index, and the source just filed."""
        return self._call(
            SPECIAL_PROMPTS[name],
            f"Index:\n{_slice_index(index_listing, f'{source_summary} {current_body[:2000]}')}\n\nCurrent text:\n{current_body or '(empty)'}"
            f"\n\nSource just ingested:\n{source_summary or '(no summary)'}",
            PageUpdate,
        )

    # -- query ---------------------------------------------------------

    def select(self, query: str, index_text: str, k: int, recent: str = "") -> Optional[list[str]]:
        """Read the index, name the pages to open. The gist's query step
        one; `None` means the call failed -- and it NEVER raises: this is
        the read path under a press, and the store has a keyword fallback
        for exactly this. `_call` lets auth and rate-limit errors propagate
        on purpose (a write must fail and be retried, not skipped); at
        query time that policy made every model failure an HTTP 500 on
        `/search` (2026-09-27, found with a local query model on the
        122-page course index), when the right answer was keyword search.

        A local query model also gets an index it can read whole: the full
        course index is ~28k tokens, past any window this app runs ollama
        with, so it is sliced to the lines nearest the question the way
        the special pages already are. A cloud model keeps the whole index."""
        system_hint = SELECT_PROMPT.format(k=k)
        shown = index_text
        # Opt-in for any model (2026-10-05, study mode): the whole index was
        # ~44k tokens on every search of a 344-page wiki -- the largest item
        # on the Azure bill by a factor of a hundred. With
        # MEMORY_WIKI_INDEX_SLICE_LINES set (> 0) the model reads only the
        # lines nearest the question. Unset or 0 = the whole index, as before.
        slice_lines = _env_slice_lines()
        if slice_lines > 0:
            shown = _slice_index_weighted(index_text, query, max_pages=slice_lines, max_sources=max(10, slice_lines // 4))
        elif self.query_model.startswith(("ollama", "ollama_chat")):
            budget = ollama_effective_window()
            if estimate_prompt_tokens(self.query_model, self._system(system_hint), index_text, recent, query) > budget:
                shown = _slice_index(index_text, query)
                logger.info("wiki select: index sliced for %s (%d lines shown)", self.query_model,
                            sum(1 for l in shown.splitlines() if l.lstrip().startswith("- ")))
        try:
            answer = self._call(
                system_hint,
                f"Index:\n{shown}\n\nRecent log:\n{recent or '(nothing yet)'}\n\nQuestion: {query}",
                SelectedPages,
                model=self.query_model,
                temperature=self.query_temperature,
            )
        except Exception as exc:
            self.last_failure = f"{type(exc).__name__}: {str(exc)[:120]}"
            logger.warning("wiki select: %s failed (%s); the store falls back to keyword ranking", self.query_model, self.last_failure)
            return None
        if answer is None:
            return None
        seen: set[str] = set()
        out: list[str] = []
        for subject in answer.subjects:
            key = " ".join(subject.split()).lower()
            if key and key not in seen:
                seen.add(key)
                out.append(" ".join(subject.split()))
        return out[:k]

    def synthesise(self, query: str, pages: list[WikiPage]) -> Optional[Answer]:
        """Read the selected pages, answer with citations."""
        if not pages:
            return Answer(text="The wiki has no page about this.", cited=[])
        shown = "\n\n".join(f"### {p.subject}\n{p.body or '(empty)'}" for p in pages)
        return self._call(
            ANSWER_PROMPT, f"Pages:\n\n{shown}\n\nQuestion: {query}", Answer,
            model=self.query_model, temperature=self.query_temperature,
        )

    # -- lint ----------------------------------------------------------

    def contradiction(self, subject_a: str, body_a: str, subject_b: str, body_b: str) -> Optional[ContradictionVerdict]:
        """Do these two pages disagree? Cached and `temperature=0` like
        every other call here, so a lint run over an unchanged wiki
        reports the same findings. Only pages that plausibly relate are
        compared -- see `wiki/lint.py`."""
        return self._call(
            CONTRADICTION_PROMPT,
            f"Page A — {subject_a}:\n{body_a}\n\nPage B — {subject_b}:\n{body_b}",
            ContradictionVerdict,
        )

    def suggest(self, index_text: str, recent: str) -> Optional[Suggestions]:
        """Lint's "data gaps", "new questions to investigate and new
        sources to look for", from the index and the recent log."""
        return self._call(SUGGEST_PROMPT, f"Index:\n{index_text}\n\nRecent log:\n{recent}", Suggestions)

    # -- plumbing ------------------------------------------------------

    def _chunks(self, episode: Episode) -> list[tuple[str, bool]]:
        """`(text, is_chunked)` pieces of the episode that each fit the
        model's window -- the claim extractor's own splitter, so the two
        LLM readers of an episode agree on what fits. One piece, equal
        to the whole text, in the common case."""
        pieces = chunk_text(_reduced_text(episode), self.model, _chunk_budget_tokens(self.model))
        return [(piece, len(pieces) > 1) for piece in pieces]

    def _system(self, prompt: str) -> str:
        """The conventions come FIRST, the call's own task after them
        (2026-09-23). Azure caches an exact prefix of about a thousand
        tokens: with the task prompt in front, each of the seven call
        types had its own prefix and the ~1,100-token conventions block
        was paid fresh every time. In front, it is one prefix shared by
        every call, every episode."""
        if not self.conventions.strip():
            return prompt
        return f"The wiki's conventions, which you must follow:\n\n{self.conventions.strip()}\n\n{prompt}"

    def _call(
        self,
        prompt: str,
        user: str,
        schema: type[T],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Optional[T]:
        """One model call. `model` / `temperature` default to the writer's;
        the query path passes its own (see `query_model`)."""
        self.last_failure = None
        model = model or self.model
        temperature = self.temperature if temperature is None else temperature
        system = self._system(prompt)
        # `a,b`: the first model answers, the next is tried when one fails
        # (rate limit, timeout, error) -- a free tier first, a paid one behind.
        models = [m.strip() for m in model.split(",") if m.strip()] or [model]
        # The key is taken BEFORE the schema hint is appended below, and
        # reused for the write: an earlier version keyed the read on the
        # bare prompt and the write on the hinted one, so on every model
        # without structured output the cache was written and never hit.
        key = self._cache_key(system, user, schema.__name__, model=model)
        cached = self._read_cache(key)
        if cached is not None:
            _ledger(model, schema.__name__, None, self.cache_dir, cache="disk")
            return schema.model_validate(cached)

        response = None
        last_exc: Optional[Exception] = None
        for one in models:
            kwargs: dict = {}
            prompt_user = user
            local = one.startswith(("ollama", "ollama_chat"))
            if local:
                try:
                    response = _ollama_chat(one, system, user, schema.model_json_schema(), temperature, self.timeout)
                    _ledger(one, schema.__name__, response, self.cache_dir)
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning("wiki fold: %s failed (%s: %s); trying the next model", one, type(exc).__name__, str(exc)[:100])
                    continue
            if litellm.supports_response_schema(model=one):
                kwargs["response_format"] = schema
            else:
                prompt_user = f"{user}\n\nRespond with JSON matching:\n{json.dumps(schema.model_json_schema())}"
            name = one.rsplit("/", 1)[-1].lower()
            if name.startswith("gemini-2.5"):
                kwargs["reasoning_effort"] = "disable"  # a page rewrite needs no hidden thinking
            if name.startswith(("gpt-5", "o1", "o3", "o4")):
                # The course build (2026-09-13) ran nano at the default effort
                # and paid thousands of hidden reasoning tokens per call --
                # most of its cost. "minimal" is the family's floor.
                kwargs["reasoning_effort"] = os.environ.get("MEMORY_LLM_REASONING_EFFORT", "minimal") or "minimal"
            temp = 1.0 if name.startswith(("gpt-5", "o1", "o3", "o4")) else temperature
            try:
                response = litellm.completion(
                    model=one,
                    temperature=temp,
                    timeout=self.timeout,
                    num_retries=self.num_retries,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt_user}],
                    **kwargs,
                )
                _ledger(one, schema.__name__, response, self.cache_dir)
                break
            except Exception as exc:  # the next model in the chain
                last_exc = exc
                logger.warning("wiki fold: %s failed (%s: %s); trying the next model", one, type(exc).__name__, str(exc)[:100])
        try:
            if response is None:
                raise last_exc or litellm.Timeout("no model answered", model=model, llm_provider="chain")
        except litellm.Timeout as exc:
            # Per-call content problem (one excerpt too long or slow), not
            # a systemic one -- same policy as LLMClaimExtractor. Auth and
            # rate-limit errors deliberately propagate.
            if self.on_parse_error == "raise":
                raise
            self.last_failure = f"timed out after {self.num_retries} retries"
            logger.warning("wiki fold: %s (%s) -- skipping: %s", self.last_failure, schema.__name__, exc)
            return None

        content = response.choices[0].message.content or ""
        try:
            parsed = schema.model_validate_json(_extract_json(content))
        except Exception as exc:
            # A reply cut off mid-way (a small local model stopping inside a
            # string, 2026-09-19: Gemma 3 4B, one page in ten) still holds
            # most of the page: close what is open and keep it.
            salvaged = _salvage_json(content)
            parsed = None
            if salvaged is not None:
                try:
                    parsed = schema.model_validate_json(salvaged)
                    logger.info("wiki fold: %s reply was cut off (done_reason=%s); salvaged %d of %d chars",
                                schema.__name__, getattr(response, "done_reason", "?"), len(salvaged), len(content))
                except Exception:
                    parsed = None
            if parsed is None:
                if self.on_parse_error == "raise":
                    raise
                self.last_failure = f"unparseable {schema.__name__}: {exc}"
                logger.warning("wiki fold: could not parse %s (done_reason=%s): %s -- content=%r",
                               schema.__name__, getattr(response, "done_reason", "?"), exc, content[:400])
                return None

        self._write_cache(key, parsed.model_dump(mode="json"))
        return parsed

    def _cache_key(self, system: str, user: str, schema_name: str, model: Optional[str] = None) -> str:
        from memory.eval.llm import cache_salt  # local: eval imports wiki, not the reverse
        raw = f"{model or self.model}\x00{schema_name}\x00{system}\x00{user}{cache_salt()}".encode()
        return hashlib.sha256(raw).hexdigest()

    def _read_cache(self, key: str):
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{key}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def _write_cache(self, key: str, payload) -> None:
        if self.cache_dir is None:
            return
        (self.cache_dir / f"{key}.json").write_text(json.dumps(payload))


_SIMILAR = 0.7          # same threshold slide_boundary uses for "same slide"
_INDEX_SLICE_LINES = 60  # ~3k tokens of one-line summaries


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _similar(a: str, b: str) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= _SIMILAR


def _reduced_text(episode: Episode) -> str:
    """The episode as the WRITER reads it: consecutive screen records that
    are the same window re-dumped are collapsed to the first of them.

    A screen record is a ~20 KB accessibility dump of a whole window, and
    capture emits one every few seconds; a 71-record episode measured on
    2026-09-24 was 1.15 MB of text of which ~90% was the same window again.
    Speech is never dropped. Line numbers are the ORIGINAL record indices,
    so a citation `[i]` still means the same record as in `episode.text`
    and in the claim extractor's rendering -- the records themselves are
    untouched; only what the model is shown is reduced.
    """
    records = getattr(episode, "records", None) or []
    if not records:
        return episode.text
    lines: list[str] = []
    last_screen: Optional[str] = None
    for i, r in enumerate(records):
        text = str(getattr(r, "text", "") or "")
        if getattr(r, "modality", "") == "screen":
            if last_screen is not None and _similar(text, last_screen):
                continue
            last_screen = text
        who = r.who() if hasattr(r, "who") else ""
        lines.append(f"[{i}] {who}: {text}" if who else f"[{i}] {text}")
    return "\n".join(lines)


def _env_slice_lines() -> int:
    try:
        return max(0, int(os.environ.get("MEMORY_WIKI_INDEX_SLICE_LINES", "0").strip() or 0))
    except ValueError:
        return 0


def _slice_index(index_text: str, query: str, max_lines: int = _INDEX_SLICE_LINES) -> str:
    """The index lines most related to `query`, header kept, when the index
    is too long to show whole. `index.md` was 141 KB (~35k tokens) on
    2026-09-24 and went into every special-page rewrite in full."""
    lines = index_text.splitlines()
    entries = [l for l in lines if l.lstrip().startswith("- ")]
    if len(entries) <= max_lines:
        return index_text
    head = [l for l in lines if not l.lstrip().startswith("- ")]
    q = _tokens(query)
    ranked = sorted(entries, key=lambda l: -len(q & _tokens(l)))
    keep = set(ranked[:max_lines])
    body = [l for l in entries if l in keep]   # original order, so the model sees a stable list
    return "\n".join(head + body + [f"(… {len(entries) - len(body)} more pages not shown)"])


_SLICE_STOP = frozenset("""the a an and or of to in on at for with from by is are was were be been it its this that
these those what which who whom when where why how do does did can could would should will shall may might i you he she we
they them their our your my me as if then than so not no yes about into over under again any some all more most other such
only own same too very just also there here have has had having""".split())


def _slice_index_weighted(index_text: str, query: str, max_pages: int, max_sources: int) -> str:
    """The index a search shows the model when MEMORY_WIKI_INDEX_SLICE_LINES
    is set: the pages nearest the question, and only a few sources.

    `_slice_index` counts every shared word alike, sources and pages
    together. On a real question ("the bandwidth of reading and its
    definition ...") the words "the", "its", "what" outvoted "bandwidth",
    54 of the 80 kept lines were sources, and the page that holds the
    answer was not shown (live study session, 2026-10-05). Here a word
    counts by how rare it is in the index, stop words not at all; pages --
    which are what a selection names -- are kept up to `max_pages` (the
    best-scoring first, then the rest in order while there is room), and
    sources only when they share a word, up to `max_sources`."""
    import math

    lines = index_text.splitlines()
    entries = [l for l in lines if l.lstrip().startswith("- ")]
    pages = [l for l in entries if "](sources/" not in l]
    sources = [l for l in entries if "](sources/" in l]
    if len(pages) <= max_pages and len(sources) <= max_sources:
        return index_text
    words = {l: (_tokens(l) - _SLICE_STOP) for l in entries}
    df: dict[str, int] = {}
    for ws in words.values():
        for w in ws:
            df[w] = df.get(w, 0) + 1
    q = _tokens(query) - _SLICE_STOP
    weight = {w: math.log(1.0 + len(entries) / df[w]) for w in q if w in df}
    score = {l: sum(weight.get(w, 0.0) for w in words[l]) for l in entries}
    best_pages = sorted(pages, key=lambda l: -score[l])[:max_pages]
    keep = set(best_pages) | set(sorted([l for l in sources if score[l] > 0], key=lambda l: -score[l])[:max_sources])
    out, dropped = [], 0
    for l in lines:
        if not l.lstrip().startswith("- ") or l in keep:
            out.append(l)
        else:
            dropped += 1
    return "\n".join(out + [f"(… {dropped} more pages and sources not shown)"])


def _excerpt(episode: Episode, text: Optional[str] = None, chunked: bool = False) -> str:
    speakers = ", ".join(episode.speakers) if episode.speakers else "unknown"
    when = episode.start_time.date().isoformat()
    where = f" in meeting {episode.meeting_id}" if episode.meeting_id else ""
    note = " (part of a longer excerpt; earlier or later context may be missing)" if chunked else ""
    return f"Excerpt ({when}{where}; participants: {speakers}){note}:\n{text if text is not None else episode.text}"


class _OllamaReply:
    """The bits of a litellm response the writer reads, for a direct call."""

    def __init__(self, content: str, prompt_tokens: int, completion_tokens: int, done_reason: str = "") -> None:
        class _U:  # noqa: D401 - usage shape
            pass
        self.usage = _U(); self.usage.prompt_tokens = prompt_tokens; self.usage.completion_tokens = completion_tokens
        self.usage.completion_tokens_details = None
        msg = type("M", (), {})(); msg.content = content
        self.choices = [type("C", (), {})()]; self.choices[0].message = msg
        self.done_reason = done_reason  # Ollama's: "stop", or "length" when num_predict cut it


def _ollama_chat(model: str, system: str, user: str, schema_json: dict, temperature: float, timeout: float) -> _OllamaReply:
    """Ollama's own chat API, for local models. litellm turns the JSON
    schema into plain JSON mode on this route, and a small model then
    answers `{"contradicted": false}` to a page rewrite (2026-09-17); the
    native `format` constrains decoding to the full schema, every field
    required, with the context window and thinking set explicitly."""
    import urllib.request

    base = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434").rstrip("/")
    name = model.split("/", 1)[1] if "/" in model else model
    schema_json = dict(schema_json)
    schema_json["required"] = list((schema_json.get("properties") or {}).keys())
    body = {
        "model": name, "stream": False, "think": False, "format": schema_json,
        # num_predict caps a runaway generation: under a JSON grammar a small
        # model can loop for half an hour (qwen2.5:7b, 2026-09-18). 1,500 was
        # "far above any sane answer" until three real page rewrites hit it
        # (done_reason=length, 2026-09-24) and came back as cut JSON; 3,000
        # still ends a loop in a minute or two.
        "options": {
            "num_ctx": int(os.environ.get("MEMORY_OLLAMA_NUM_CTX", "16384") or 16384),
            "temperature": temperature,
            "num_predict": int(os.environ.get("MEMORY_OLLAMA_NUM_PREDICT", "3000") or 3000),
        },
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    # Refuse rather than let ollama truncate (2026-09-24). A prompt longer
    # than the context is cut to HALF of it, silently, and the page is then
    # written from a fragment; that is worse than no page, because nothing
    # marks it. The write fails, the drain moves on, the episode is
    # quarantined after three tries -- and the file is still there.
    # Counted with the tokenizer, not chars/4: screen text is 2.5 chars a
    # token and a frame dump was passing this guard at twice its real size
    # (measured 2026-09-26; see estimate_prompt_tokens).
    approx = estimate_prompt_tokens(model, system, user)
    window = ollama_effective_window()
    if approx > window:
        raise RuntimeError(
            f"prompt of ~{approx} tokens exceeds ollama's effective window of {window} "
            f"(MEMORY_OLLAMA_NUM_CTX {body['options']['num_ctx']} less the reply cap; past the context "
            f"ollama keeps half); refusing to fold a fragment"
        )
    req = urllib.request.Request(f"{base}/api/chat", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    reply = _OllamaReply(d.get("message", {}).get("content", ""), int(d.get("prompt_eval_count") or 0), int(d.get("eval_count") or 0), str(d.get("done_reason") or ""))

    # Ollama TRUNCATES SILENTLY when the prompt is longer than the window it
    # applied ("truncating input prompt limit=8195 prompt=39111 keep=5" in
    # its own log, and nothing in ours). The call then succeeds and a page
    # is folded from a fragment, which is worse than a failure because
    # nothing anywhere says so (2026-09-23). Four characters per token is
    # crude, but an 80% cut clears any reasonable margin.
    # `_OllamaReply` mimics a litellm response, so the count lives under
    # `usage` -- reading `reply.prompt_tokens` raised AttributeError on
    # EVERY call and cost 58 episodes on 2026-09-23. Wrapped as well:
    # a diagnostic must never be the thing that fails a write.
    try:
        seen = int(getattr(reply.usage, "prompt_tokens", 0) or 0)
        if seen and approx > 1000 and seen < approx * 0.7:
            logger.warning(
                "ollama TRUNCATED the prompt: sent about %d tokens, the model saw %d "
                "(num_ctx asked for %d). This page is being written from part of the "
                "episode. Raise MEMORY_OLLAMA_NUM_CTX or send less.",
                approx, seen, body["options"]["num_ctx"],
            )
    except Exception:
        logger.debug("truncation check failed", exc_info=True)
    return reply


def ledger_line(who: str, model: str, what: str, response, cache: str = "") -> dict:
    """One ledger row. `cached_tokens` is the slice the provider served
    from its prefix cache (a tenth of the price on Azure) and `usd` is
    litellm's own figure, which already applies that discount -- without
    them a cheap run and an expensive one looked identical (2026-09-23).
    A local disk-cache hit is a row too, with no tokens and `cache=disk`,
    so a run that was cheap is distinguishable from one that did less."""
    u = getattr(response, "usage", None)
    prompt_details = getattr(u, "prompt_tokens_details", None)
    completion_details = getattr(u, "completion_tokens_details", None)
    usd = 0.0
    if response is not None and u is not None:
        try:
            usd = float(litellm.completion_cost(completion_response=response) or 0.0)
        except Exception:
            usd = 0.0
    line = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "who": who,
        "model": model,
        "what": what,
        "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
        "cached_tokens": getattr(prompt_details, "cached_tokens", 0) or 0,
        "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
        "reasoning_tokens": getattr(completion_details, "reasoning_tokens", 0) or 0,
        "usd": round(usd, 6),
    }
    if cache:
        line["cache"] = cache
    return line


def _ledger_dir(cache_dir) -> Optional[Path]:
    """Where the ledger lives. `cache_dir` is None in tests and scripts:
    they used to append to whatever `.local/cache` was relative to the
    working directory, which is how hundreds of `test/model` rows reached
    the repository's own ledger (2026-09-23). No cache dir, no ledger."""
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get("MEMORY_LLM_CACHE_DIR", "").strip()
    return Path(env) if env else None


def _ledger(model: str, what: str, response, cache_dir, cache: str = "") -> None:
    """One line per call: what it cost. Summed by scripts/cost.py, so
    spend is read, not estimated."""
    try:
        base = _ledger_dir(cache_dir)
        if base is None:
            return
        base.mkdir(parents=True, exist_ok=True)
        with open(base / "ledger.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ledger_line("memory.wiki", model, what, response, cache)) + "\n")
    except Exception:
        # Best effort, but not silent: if this fails, "Spent" stops
        # counting and nothing else would say so. Once per process.
        if not getattr(_ledger, "warned", False):
            _ledger.warned = True  # type: ignore[attr-defined]
            logger.warning("wiki: could not append to the LLM ledger; spend is no longer being counted", exc_info=True)


def _echoes_prompt(body: str) -> bool:
    text = " ".join(body.split()).strip().lower()
    return (not text) or text.startswith(("(new page)", "(previously", "current page body"))


def _close_json(text: str) -> str:
    """Close the open string and every open bracket of a JSON prefix."""
    stack: list[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]" and stack:
            stack.pop()
    return text + ('"' if in_str else "") + "".join("}" if c == "{" else "]" for c in reversed(stack))


def _salvage_json(content: str) -> Optional[str]:
    """The longest parseable object in a reply that was cut off: the open
    string and brackets closed, then, while that does not parse (a dangling
    key, a half number), the tail cut back to the previous comma. None when
    nothing parses or the reply has no object at all."""
    start = content.find("{")
    if start < 0:
        return None
    text = content[start:].rstrip()
    for _ in range(8):
        candidate = _close_json(text.rstrip().rstrip(","))
        try:
            json.loads(candidate)
            return candidate
        except ValueError:
            pass
        cut = text.rfind(",")
        if cut <= 0:
            return None
        text = text[:cut]
    return None


def _extract_json(content: str) -> str:
    fence = _JSON_FENCE_RE.search(content)
    if fence:
        return fence.group(1)
    obj = _JSON_OBJECT_RE.search(content)
    return obj.group(0) if obj else content
