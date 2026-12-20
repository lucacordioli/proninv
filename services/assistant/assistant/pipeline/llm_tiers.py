"""The **LLM APIs** box on both diagrams: "T1 small · T2 mid".

Two tiers because the diagrams say so, and the split is real work, not
labelling. T1 answers cheap yes/no and short-text questions on every
moment ("is this a past-memory cue?", "which skill fits?"). T2 does the
expensive judgement on the few moments that survive ("already said now?",
"fill from claims"). Running everything at T2 would cost more per moment
for no gain; running everything at T1 would put schema-shaped composition
on a model too small to do it.

`litellm` rather than a provider SDK, matching services/memory and
architecture.md section 10: the provider is a config string, so switching
between a hosted API and a local vLLM/Ollama deployment is configuration,
not a code change.

Every robustness behaviour below was paid for once already in
services/memory/memory/distill/llm_claim_extractor.py, against a real
Azure batch rather than a mocked test. Repeated here rather than
imported, because the assistant deliberately does not depend on the
memory package -- it reaches memory only over HTTP. See
docs/architecture/services/assistant.md for that trade.

  - `timeout`: litellm.completion() applies none of its own, so one
    stalled call blocks forever and num_retries never fires.
  - `num_retries`: for transient rate-limit/network failures.
  - `supports_response_schema()`: False for most non-OpenAI models
    (ollama/*, gemini/*, some anthropic/*), which then free-generate
    JSON with zero enforcement -- hence `_extract_json`.
  - `temperature`: 0 for reproducibility, except gpt-5-family models
    reject anything but 1 outright (UnsupportedParamsError).
"""

from __future__ import annotations

import json
import contextvars
import hashlib
import logging
from types import SimpleNamespace
from pathlib import Path
import time
import os
import re
from dataclasses import dataclass
from typing import Callable, Optional, Type, TypeVar

import litellm
from pydantic import BaseModel

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_NUM_RETRIES = 3

T = TypeVar("T", bound=BaseModel)


class _OllamaResponse:
    """The bits of a litellm response the tier reads (content, usage), for
    a call made directly to ollama."""

    def __init__(self, content: str, prompt_tokens: int, completion_tokens: int, done_reason: str = "") -> None:
        message = SimpleNamespace(content=content)
        self.choices = [SimpleNamespace(message=message, finish_reason="length" if done_reason == "length" else "stop")]
        self.usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                                     prompt_tokens_details=None, completion_tokens_details=None)
        self.model = ""


def _ollama_structured(model: str, system: str, user: str, schema: type, temperature: float, timeout: float) -> _OllamaResponse:
    """ollama's /api/chat with the JSON schema as `format`: the reply is
    decoded under the schema, every field required, thinking off. The
    context window and reply cap follow the writer's knobs."""
    import urllib.request

    base = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434").rstrip("/")
    name = model.split("/", 1)[1] if "/" in model else model
    schema_json = dict(schema.model_json_schema())
    schema_json["required"] = list((schema_json.get("properties") or {}).keys())
    body = {
        "model": name, "stream": False, "think": False, "format": schema_json,
        "options": {
            "num_ctx": int(os.environ.get("MEMORY_OLLAMA_NUM_CTX", "16384") or 16384),
            "temperature": temperature,
            "num_predict": int(os.environ.get("MEMORY_OLLAMA_NUM_PREDICT", "3000") or 3000),
        },
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    req = urllib.request.Request(f"{base}/api/chat", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    reply = _OllamaResponse((d.get("message") or {}).get("content", ""), int(d.get("prompt_eval_count") or 0),
                            int(d.get("eval_count") or 0), str(d.get("done_reason") or ""))
    # The reply is checked against what was asked (AGENTS.md): ollama cuts a
    # prompt past the context to half of it and says so only in ITS log.
    # Prose is ~5.3 characters a token, so a count under 60 % of the
    # characters/5.3 estimate means part of the prompt was never read.
    _check_reply(model, len(system) + len(user), reply.usage.prompt_tokens, reply.choices[0].finish_reason)
    return reply


def _check_reply(model: str, prompt_chars: int, prompt_tokens: int, finish_reason: Optional[str]) -> None:
    """Two things a call must not pass silently: a prompt the model did
    not read whole, and a reply the token cap cut short (a truncated JSON
    then fails to parse and looks like a model that could not answer)."""
    if prompt_tokens and prompt_chars > 4000 and prompt_tokens < (prompt_chars / 5.3) * 0.6:
        logger.warning("%s: the model read %d prompt tokens of a ~%d-token prompt -- part of it was cut; "
                       "raise the context window or send less", model, prompt_tokens, int(prompt_chars / 5.3))
    if finish_reason == "length":
        logger.warning("%s: the reply hit the token cap (finish_reason=length); the JSON is probably cut short", model)


def _extract_json(content: str) -> str:
    """Same best-effort cleanup as the claim extractor's: strip a fence,
    else take the outermost {...}, else return unchanged.
    """
    fence = _JSON_FENCE_RE.search(content)
    if fence:
        return fence.group(1)
    obj = _JSON_OBJECT_RE.search(content)
    if obj:
        return obj.group(0)
    return content


@dataclass
class Tier:
    """One configured model. `name` is only for logging and for saying in
    the thesis exactly which model produced a result.
    """

    name: str
    model: str
    temperature: float
    timeout: float
    num_retries: int
    # gpt-5-family models reason before answering by default, which costs
    # 5-25 s on a one-line classification. "minimal" keeps the model and
    # removes most of that; None sends nothing (the provider's default).
    reasoning_effort: Optional[str] = None


def _reasons(model: str) -> bool:
    """gpt-5 family and the o-series reason before answering; they take a
    reasoning effort and only accept temperature 1. Other models reject
    the effort parameter (Azure 400) and take a real temperature."""
    name = model.rsplit("/", 1)[-1].lower()
    return name.startswith(("gpt-5", "o1", "o3", "o4"))


# The user's standing instructions (16-09: "rules that configure behaviour",
# sent on top of the prompts). Two layers: what the deployment carries
# (`ASSISTANT_USER_RULES` or a file in `ASSISTANT_USER_RULES_FILE`), and what
# a press sends along for its own duration (`press_rules`, set per request).
press_rules: contextvars.ContextVar[str] = contextvars.ContextVar("press_rules", default="")


def standing_rules() -> str:
    text = os.environ.get("ASSISTANT_USER_RULES", "").strip()
    path = os.environ.get("ASSISTANT_USER_RULES_FILE", "").strip()
    if path:
        try:
            with open(path, encoding="utf-8") as f:
                text = "\n".join(t for t in (text, f.read().strip()) if t)
        except OSError:
            pass
    return text


def with_rules(system: str) -> str:
    """The system prompt with the user's rules on top. The rules come
    first and are marked as the user's own, so every stage -- the query
    drafter, the gates, slot filling, the answer -- reads them before its
    task; the stage's own instructions still say what to output."""
    rules = "\n".join(t for t in (standing_rules(), press_rules.get()) if t).strip()
    if not rules:
        return system
    return (
        "The user's own rules, which you follow in everything below. They say what matters to "
        "this user and how the assistant should behave; where they conflict with a default in "
        "the instructions, the user's rule wins.\n\n"
        f"{rules}\n\n---\n\n{system}"
    )


def _thinks_by_default(model: str) -> bool:
    """Gemini 2.5 thinks unless told not to; a one-line verdict does not
    need it (measured 2026-09-17: 945 hidden tokens and 6 s, against 1 s)."""
    return model.rsplit("/", 1)[-1].lower().startswith("gemini-2.5")


def _effort_for(model: str, effort: Optional[str]) -> dict:
    if _reasons(model) and effort:
        return {"reasoning_effort": effort}
    if _thinks_by_default(model):
        return {"reasoning_effort": "disable"}
    return {}


def _effort(tier: Tier) -> dict:
    return _effort_for(tier.model, tier.reasoning_effort)


def chain(model: str) -> list[str]:
    """`a,b,c`: the first model answers; the next is tried when one fails
    (rate limit, timeout, error). A free tier first, a paid one behind it,
    is what keeps a session at zero cost (16-09: sustainable for a
    student)."""
    return [m.strip() for m in model.split(",") if m.strip()]


def _temperature_for(model: str, configured: float) -> float:
    return 1.0 if _reasons(model) else configured


# ---- cache: the same call answered once ----------------------------
# Keyed by the model chain, the system prompt (rules included), the user
# text and the schema. A repeated press in a demo costs nothing; a live
# moment is never repeated, so it costs what it costs.

def _cache_dir() -> Optional[Path]:
    raw = os.environ.get("ASSISTANT_LLM_CACHE_DIR", "").strip()
    if not raw:
        return None
    path = Path(raw)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return path


def _ledger_path() -> Optional[Path]:
    """The one ledger both services append to. `ASSISTANT_LLM_CACHE_DIR`
    ends in "assistant" in every deployment (compose: /cache/assistant
    beside /cache; the app: cache/assistant beside cache/llm), so the file
    goes next to the memory's rather than into the assistant's own cache
    folder. The app's two dirs are siblings, so it is pointed at the
    memory's explicitly when that variable is set (2026-09-23: the two
    ledgers had drifted apart and the README described a file that did
    not exist)."""
    base = _cache_dir()
    if base is None:
        return None
    memory_dir = os.environ.get("MEMORY_LLM_CACHE_DIR", "").strip()
    if memory_dir:
        return Path(memory_dir) / "ledger.jsonl"
    return (base.parent if base.name == "assistant" else base) / "ledger.jsonl"


def _ledger(model: str, what: str, response, cache: str = "") -> None:
    """One line per call into the shared ledger.jsonl, so spend is read
    from a file, not estimated. `cached_tokens` and `usd` come straight
    from the provider through litellm (see memory.wiki.fold.ledger_line,
    which writes the same shape)."""
    path = _ledger_path()
    if path is None:
        return
    try:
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
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "who": "assistant",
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
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
    except Exception:
        # Best effort, but not silent: a ledger that stops being written
        # is a "Spent today" that silently stops counting. Once per process.
        if not getattr(_ledger, "warned", False):
            _ledger.warned = True  # type: ignore[attr-defined]
            logger.warning("could not append to the LLM ledger; spend is no longer being counted", exc_info=True)


def _cache_key(model: str, system: str, user: str, schema_name: str) -> str:
    return hashlib.sha256(f"{model}\x00{schema_name}\x00{system}\x00{user}".encode()).hexdigest()


class LLMTiers:
    """Both tiers, and the only place either is called.

    A tier defaults to `MEMORY_LLM_MODEL` when its own var is unset, so a
    repo that already has one working provider configured runs this
    service without any new configuration.
    """

    def __init__(
        self,
        t1_model: Optional[str] = None,
        t2_model: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
        num_retries: Optional[int] = None,
    ) -> None:
        fallback = os.environ.get("MEMORY_LLM_MODEL", "")
        temperature = (
            temperature
            if temperature is not None
            else float(os.environ.get("ASSISTANT_LLM_TEMPERATURE", "0.0"))
        )
        timeout = (
            timeout
            if timeout is not None
            else float(os.environ.get("ASSISTANT_LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
        )
        num_retries = (
            num_retries
            if num_retries is not None
            else int(os.environ.get("ASSISTANT_LLM_NUM_RETRIES", str(DEFAULT_NUM_RETRIES)))
        )
        # Shared default, overridable per tier: T1's calls are trivial
        # (minimal is enough); T2's are judgement calls (an uplift verdict
        # at minimal effort suppressed every action candidate).
        shared_effort = os.environ.get("ASSISTANT_LLM_REASONING_EFFORT", "").strip() or None
        t1_effort = os.environ.get("ASSISTANT_LLM_T1_REASONING_EFFORT", "").strip() or shared_effort
        t2_effort = os.environ.get("ASSISTANT_LLM_T2_REASONING_EFFORT", "").strip() or shared_effort

        self.t1 = Tier(
            name="T1",
            model=(m1 := t1_model or os.environ.get("ASSISTANT_LLM_T1_MODEL", "") or fallback),
            temperature=1.0 if _reasons(m1) else temperature,
            timeout=timeout,
            num_retries=num_retries,
            reasoning_effort=t1_effort,
        )
        self.t2 = Tier(
            name="T2",
            model=(m2 := t2_model or os.environ.get("ASSISTANT_LLM_T2_MODEL", "") or fallback),
            temperature=1.0 if _reasons(m2) else temperature,
            timeout=timeout,
            num_retries=num_retries,
            reasoning_effort=t2_effort,
        )

    def complete(self, tier: Tier, system: str, user: str) -> Optional[str]:
        """Plain text through the tier's model chain; `None` when every model fails."""
        system = with_rules(system)
        for model in chain(tier.model):
            t0 = time.perf_counter()
            try:
                response = litellm.completion(
                    model=model,
                    temperature=_temperature_for(model, tier.temperature),
                    timeout=tier.timeout,
                    num_retries=tier.num_retries,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    **_effort_for(model, tier.reasoning_effort),
                )
                logger.info("%s (%s): text in %.1fs", tier.name, model, time.perf_counter() - t0)
                _ledger(model, "text", response)
                return response.choices[0].message.content
            except Exception as exc:
                logger.warning("%s (%s): failed, trying the next model in the chain -- %s", tier.name, model, str(exc)[:120])
        return None

    def structured(
        self,
        tier: Tier,
        system: str,
        user: str,
        schema: Type[T],
        cache_if: Optional[Callable[[T], bool]] = None,
    ) -> Optional[T]:
        """Completion validated into `schema`, through the tier's model
        chain, cached on disk when a cache dir is configured.

        `cache_if` decides whether an answer is worth keeping. Some
        schemas can say "I found nothing" and still validate, and the
        reasoning models are pinned to temperature 1, so such an answer
        is one sample rather than a fact about the input -- caching it
        makes a single unlucky roll permanent for that exact question.
        2026-09-22: a press about the four error types answered "not
        found" once and then replayed it forever, while the answer sat in
        the first page it was given. Callers that can tell pass a
        predicate; everything else is cached as before.

        Uses the provider's own schema enforcement when litellm reports
        it is supported, and falls back to prompt-plus-cleanup when it is
        not. A parse failure returns `None` and is logged -- for the
        action path this is what stops a malformed proposal reaching the
        confirm gate at all.
        """
        system = with_rules(system)
        cache = _cache_dir()
        key = _cache_key(tier.model, system, user, schema.__name__)
        if cache is not None:
            hit = cache / f"{key}.json"
            if hit.exists():
                try:
                    parsed = schema.model_validate_json(hit.read_text(encoding="utf-8"))
                    # A hit is a ledger row too, with no tokens: a day that was
                    # cheap because of this cache should not look like a day
                    # that simply did less work (2026-09-23).
                    _ledger(tier.model, schema.__name__, None, cache="disk")
                    return parsed
                except Exception:
                    pass

        last_error: Optional[str] = None
        for model in chain(tier.model):
            kwargs: dict = {}
            prompt_user = user
            if model.startswith(("ollama", "ollama_chat")):
                # A local model goes to ollama's own API with the schema as
                # `format` (constrained decoding). Through litellm this route
                # has no schema support, so the schema was pasted into the
                # prompt -- and gemma3:4b answered with the SCHEMA ("properties",
                # "description"...) instead of an instance, every time, so no
                # local model could ever fill a slot or judge an uplift
                # (2026-09-27, the bundle smoke). Same fix as the wiki writer.
                t0 = time.perf_counter()
                try:
                    response = _ollama_structured(model, system, user, schema, _temperature_for(model, tier.temperature), tier.timeout)
                    logger.info("%s (%s): %s in %.1fs (ollama, schema-constrained)", tier.name, model, schema.__name__, time.perf_counter() - t0)
                    _ledger(model, schema.__name__, response)
                except Exception as exc:
                    last_error = f"{model}: {type(exc).__name__}: {str(exc)[:120]}"
                    logger.warning("%s (%s): failed, trying the next model in the chain -- %s", tier.name, model, last_error)
                    continue
                content = response.choices[0].message.content
                try:
                    parsed = schema.model_validate_json(_extract_json(content or ""))
                except Exception as exc:
                    logger.warning("%s (%s): unparseable %s: %s", tier.name, model, schema.__name__, exc)
                    return None
                if cache is not None and (cache_if is None or cache_if(parsed)):
                    try:
                        (cache / f"{key}.json").write_text(parsed.model_dump_json(), encoding="utf-8")
                    except OSError:
                        pass
                return parsed
            if litellm.supports_response_schema(model=model):
                kwargs["response_format"] = schema
            else:
                prompt_user = f"{user}\n\nRespond with JSON matching:\n{json.dumps(schema.model_json_schema())}"
            t0 = time.perf_counter()
            try:
                response = litellm.completion(
                    model=model,
                    temperature=_temperature_for(model, tier.temperature),
                    timeout=tier.timeout,
                    num_retries=tier.num_retries,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt_user},
                    ],
                    **kwargs,
                    **_effort_for(model, tier.reasoning_effort),
                )
                logger.info("%s (%s): %s in %.1fs", tier.name, model, schema.__name__, time.perf_counter() - t0)
                _ledger(model, schema.__name__, response)
                try:
                    _check_reply(model, len(system) + len(prompt_user), int(getattr(getattr(response, "usage", None), "prompt_tokens", 0) or 0),
                                 getattr(response.choices[0], "finish_reason", None))
                except Exception:
                    logger.debug("reply check failed", exc_info=True)
            except Exception as exc:  # timeout, rate limit, provider error: the next model
                last_error = f"{model}: {type(exc).__name__}: {str(exc)[:120]}"
                logger.warning("%s (%s): failed, trying the next model in the chain -- %s", tier.name, model, last_error)
                continue

            content = response.choices[0].message.content
            try:
                parsed = schema.model_validate_json(_extract_json(content or ""))
            except Exception as exc:
                logger.warning("%s (%s): unparseable %s: %s", tier.name, model, schema.__name__, exc)
                return None
            if cache is not None and (cache_if is None or cache_if(parsed)):
                try:
                    (cache / f"{key}.json").write_text(parsed.model_dump_json(), encoding="utf-8")
                except OSError:
                    pass
            return parsed

        logger.warning("%s: every model in the chain failed (%s) -- no answer", tier.name, last_error)
        return None

