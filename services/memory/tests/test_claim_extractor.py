from __future__ import annotations

from datetime import datetime, timezone

from memory.distill import StubClaimExtractor
from memory.models import Episode

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def test_stub_extractor_copies_episode_provenance_onto_the_claim() -> None:
    episode = Episode(
        text="deploy moved to friday",
        speakers=["alice"],
        start_time=T0,
        end_time=T0,
        frame_refs=[42],
        meeting_id="meeting_a",
        turn_start=3,
        turn_end=7,
    )

    claims = StubClaimExtractor().extract(episode)

    assert len(claims) == 1
    claim = claims[0]
    assert claim.frame_ref == 42
    assert claim.meeting_id == "meeting_a"
    assert claim.turn_start == 3
    assert claim.turn_end == 7


def test_stub_extractor_leaves_provenance_none_when_episode_has_none() -> None:
    episode = Episode(text="small talk", start_time=T0, end_time=T0)

    claim = StubClaimExtractor().extract(episode)[0]

    assert claim.meeting_id is None
    assert claim.turn_start is None
    assert claim.turn_end is None
