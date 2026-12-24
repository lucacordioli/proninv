"""The recording stand-in for `LLMTiers`.

It answers exactly like `FakeLLM` in tests/conftest.py (scripted per response
class, one answer or a list served one per call and the last one again,
anything unscripted is `None`, `complete()` is always `None`), and it records
every call that reaches it, in order:

    tier, effort, model, schema (class name, or "complete"), system, user,
    response_schema (the response model's JSON schema, canonical: sorted keys),
    cache_if (whether the caller passed a keep-predicate), served (the
    scripted answer handed back, canonical JSON, or None).

`system` is recorded as the real `LLMTiers.structured` would send it, that is
after `with_rules()` put the user's standing and per-press rules on top.

The call site (file:line of the `.structured(` / `.complete(` call inside the
package) is kept apart, in `self.sites`, and is not part of a record: a
refactor moves lines.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Optional, Type

from pydantic import BaseModel

from assistant.pipeline.llm_tiers import Tier, with_rules


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class RecordingLLM:
    def __init__(self, answers: Optional[dict[Type[BaseModel], Any]] = None) -> None:
        self.answers = answers or {}
        self.records: list[dict[str, Any]] = []
        self.sites: list[tuple[str, int]] = []
        self._served: dict[Type[BaseModel], int] = {}
        # Same tiers as FakeLLM. What the app reads from the LLM object: `t1`
        # and `t2` (dataclasses, copied with `dataclasses.replace` to set the
        # reasoning effort). Nothing reads `chain`, model names or any other
        # attribute (grep of assistant/ for `llm.`).
        self.t1 = Tier(name="T1", model="fake/t1", temperature=0.0, timeout=1.0, num_retries=0)
        self.t2 = Tier(name="T2", model="fake/t2", temperature=0.0, timeout=1.0, num_retries=0)

    # -- the LLMTiers surface -------------------------------------------------

    def structured(self, tier: Tier, system: str, user: str, schema: Type[BaseModel], cache_if=None):
        served = self._answer(schema)
        self._record(tier, "structured", schema.__name__, system, user,
                     canonical(schema.model_json_schema()), cache_if is not None,
                     canonical(served.model_dump(mode="json")) if served is not None else None)
        return served

    def complete(self, tier: Tier, system: str, user: str) -> Optional[str]:
        self._record(tier, "complete", "complete", system, user, None, False, None)
        return None

    # -- internals --------------------------------------------------------------

    def _answer(self, schema: Type[BaseModel]):
        answer = self.answers.get(schema)
        if isinstance(answer, list):
            if not answer:
                return None
            i = self._served.get(schema, 0)
            self._served[schema] = i + 1
            return answer[min(i, len(answer) - 1)]
        return answer

    def _record(self, tier: Tier, method: str, schema_name: str, system: str, user: str,
                response_schema: Optional[str], has_cache_if: bool, served: Optional[str]) -> None:
        frame = sys._getframe(2)   # the stage that called structured()/complete()
        self.sites.append((frame.f_code.co_filename, frame.f_lineno))
        self.records.append({
            "tier": tier.name,
            "effort": getattr(tier, "reasoning_effort", None),
            "model": getattr(tier, "model", None),
            "schema": schema_name,
            "system": with_rules(system),
            "user": user,
            "response_schema": response_schema,
            "cache_if": has_cache_if,
            "served": served,
        })
