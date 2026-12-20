"""Picks a Segmenter by name (env var MEMORY_SEGMENTER)."""

from __future__ import annotations

from typing import Callable

from .base import Segmenter
from .event_boundary import EventBoundarySegmenter
from .fixed_window import FixedWindowSegmenter
from .slide_boundary import SlideBoundarySegmenter

_REGISTRY: dict[str, Callable[[], Segmenter]] = {
    "event_boundary": EventBoundarySegmenter,
    "fixed_window": FixedWindowSegmenter,
    "slide_boundary": SlideBoundarySegmenter,   # lectures: one episode per slide
}


def get_segmenter(name: str) -> Segmenter:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown MEMORY_SEGMENTER {name!r}; available: {available}") from None
    return factory()
