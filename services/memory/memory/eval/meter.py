"""Calls, tokens, dollars and seconds for one run -- reported next to
every quality number (evaluation-audit.md E15).

Wraps `litellm.completion` for the duration of a `with Meter():` block.
Counts what the provider reports in `response.usage`; prices it with
litellm's own table (unknown models cost 0, as in cost_estimate.py).
Cache hits never reach `litellm.completion`, so they are not counted --
which is the point: the meter reports what a run actually paid.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import litellm


@dataclass
class Meter:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    seconds: float = 0.0
    _original: object = field(default=None, repr=False)

    def __enter__(self) -> "Meter":
        self._original = litellm.completion
        meter = self

        def counted(*args, **kwargs):
            start = time.monotonic()
            try:
                response = meter._original(*args, **kwargs)  # type: ignore[misc]
            finally:
                meter.seconds += time.monotonic() - start
            meter.calls += 1
            usage = getattr(response, "usage", None)
            if usage is not None:
                meter.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                meter.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            try:
                meter.usd += float(litellm.completion_cost(completion_response=response) or 0.0)
            except Exception:
                pass
            return response

        litellm.completion = counted
        return self

    def __exit__(self, *exc) -> None:
        litellm.completion = self._original  # type: ignore[assignment]

    def row(self) -> dict[str, float]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usd": round(self.usd, 4),
            "seconds": round(self.seconds, 1),
        }
