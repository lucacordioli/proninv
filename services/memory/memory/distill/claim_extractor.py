"""FIXED stage — shared across all three storage experiments (not a
config-selectable axis). memory-architecture.svg: one LLM call per
episode ("what is being stated?"). The real one is
`llm_claim_extractor.py`, and it is what `services/memory-api` runs.
StubClaimExtractor remains the default for `run_pipeline()` -- a batch
run over a corpus should be explicit about the paid calls it is about to
make -- and is what every test uses, so the pipeline can be exercised
without an API key or network access; a real provider-backed extractor implements
the same protocol later.
"""

from __future__ import annotations

from typing import Protocol

from memory.models import Claim, Episode


class ClaimExtractor(Protocol):
    def extract(self, episode: Episode) -> list[Claim]: ...


class StubClaimExtractor:
    """Deterministic, no LLM call: treats the whole episode as one claim,
    citing every record it has."""

    def extract(self, episode: Episode) -> list[Claim]:
        speaker = episode.speakers[0] if episode.speakers else None
        frame_ref = episode.frame_refs[0] if episode.frame_refs else None
        return [
            Claim(
                episode_id=episode.id,
                text=episode.text,
                speaker=speaker,
                timestamp=episode.start_time,
                frame_ref=frame_ref,
                meeting_id=episode.meeting_id,
                turn_start=episode.turn_start,
                turn_end=episode.turn_end,
                record_ids=[r.record_id for r in episode.records],
            )
        ]
