from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from memory.models import Claim
from memory.store.conflict_resolver import blocks_supersession

T0 = datetime(2026, 8, 22, tzinfo=timezone.utc)


def _claim(role: str | None) -> Claim:
    return Claim(episode_id=uuid4(), text="irrelevant", role=role, timestamp=T0)


def test_blocks_when_existing_is_attributed_and_new_is_not() -> None:
    assert blocks_supersession(existing=_claim("PM"), new=_claim(None)) is True


def test_does_not_block_when_neither_is_attributed() -> None:
    assert blocks_supersession(existing=_claim(None), new=_claim(None)) is False


def test_does_not_block_when_both_are_attributed_even_with_different_roles() -> None:
    assert blocks_supersession(existing=_claim("PM"), new=_claim("ME")) is False


def test_does_not_block_when_both_have_the_same_role() -> None:
    assert blocks_supersession(existing=_claim("PM"), new=_claim("PM")) is False


def test_does_not_block_when_only_the_new_claim_is_attributed() -> None:
    assert blocks_supersession(existing=_claim(None), new=_claim("PM")) is False
