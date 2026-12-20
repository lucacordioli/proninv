"""One cached, structured model call, for synthesis and judging.

The same mechanism `LLMClaimExtractor` and the wiki's `Folder` use --
`temperature` from the environment, `num_retries`, a `timeout`, a
`(model, schema, system, user)` cache key -- without the wiki's
conventions layer. Kept separate from `Folder` on purpose: a judge must
not read the wiki's schema, and the synthesis prompt must be identical
for every backend, wiki included.

`MEMORY_EVAL_SYNTH_MODEL` and `MEMORY_EVAL_JUDGE_MODEL` pick the models;
both fall back to `MEMORY_LLM_MODEL`. The plan requires the judge model
to differ from the synthesis model; `answer_eval` refuses to run the
LLM judge when they are equal unless `MEMORY_EVAL_ALLOW_SAME_JUDGE=1`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional, TypeVar

import litellm
from pydantic import BaseModel

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

T = TypeVar("T", bound=BaseModel)


class LLMCall:
    def __init__(self, model: str, cache_dir: Optional[Path] = None, temperature: Optional[float] = None,
                 num_retries: Optional[int] = None, timeout: Optional[float] = None, salted: bool = True) -> None:
        self.model = model
        # `MEMORY_LLM_CACHE_SALT` makes a build independent of the cached
        # one (three salts = three independent draws of every temperature-1
        # call). The judge is constructed unsalted: it is the instrument,
        # and its noise is measured by kappa, not by builds.
        self.salt = cache_salt() if salted else ""
        self.temperature = temperature if temperature is not None else float(os.environ.get("MEMORY_LLM_TEMPERATURE", "0.0"))
        self.num_retries = num_retries if num_retries is not None else int(os.environ.get("MEMORY_LLM_NUM_RETRIES", "3"))
        self.timeout = timeout if timeout is not None else float(os.environ.get("MEMORY_LLM_TIMEOUT_SECONDS", "60"))
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_failure: Optional[str] = None

    def __call__(self, system: str, user: str, schema: type[T]) -> Optional[T]:
        self.last_failure = None
        key = hashlib.sha256(f"{self.model}\x00{schema.__name__}\x00{system}\x00{user}{self.salt}".encode()).hexdigest()
        if self.cache_dir is not None:
            path = self.cache_dir / f"{key}.json"
            if path.exists():
                return schema.model_validate(json.loads(path.read_text()))
        kwargs: dict = {}
        if litellm.supports_response_schema(model=self.model):
            kwargs["response_format"] = schema
        else:
            user = f"{user}\n\nRespond with JSON matching:\n{json.dumps(schema.model_json_schema())}"
        try:
            response = litellm.completion(
                model=self.model, temperature=self.temperature, timeout=self.timeout, num_retries=self.num_retries,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs,
            )
        except litellm.Timeout as exc:
            self.last_failure = f"timed out after {self.num_retries} retries"
            logger.warning("eval llm: %s (%s): %s", self.last_failure, schema.__name__, exc)
            return None
        content = response.choices[0].message.content or ""
        try:
            parsed = schema.model_validate_json(_extract_json(content))
        except Exception as exc:
            self.last_failure = f"unparseable {schema.__name__}: {exc}"
            logger.warning("eval llm: %s -- content=%r", self.last_failure, content[:300])
            return None
        if self.cache_dir is not None:
            (self.cache_dir / f"{key}.json").write_text(json.dumps(parsed.model_dump(mode="json")))
        return parsed


def _extract_json(content: str) -> str:
    fence = _JSON_FENCE_RE.search(content)
    if fence:
        return fence.group(1)
    obj = _JSON_OBJECT_RE.search(content)
    return obj.group(0) if obj else content


def cache_salt() -> str:
    """'' when unset; otherwise a suffix that changes every cache key, so
    `MEMORY_LLM_CACHE_SALT=1,2,3` in turn gives three independent builds
    of the same store under the same cache directory."""
    salt = os.environ.get("MEMORY_LLM_CACHE_SALT", "").strip()
    return f"\x00salt={salt}" if salt else ""


def model_for(role: str) -> str:
    """`synth` or `judge` -> model string from the environment."""
    default = os.environ.get("MEMORY_LLM_MODEL", "openai/gpt-4o-mini")
    return os.environ.get(f"MEMORY_EVAL_{role.upper()}_MODEL") or default


def cache_dir_for(role: str) -> Optional[Path]:
    base = os.environ.get("MEMORY_LLM_CACHE_DIR")
    return Path(base) / f"eval-{role}" if base else None
