"""`GET /versions`: the version of each claim the assistant's lifecycle
ledger asks about (ids in, {id: version} out). No network, no model."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from memory.distill import StubClaimExtractor
from memory.episode_store import InMemoryEpisodeStore
from memory.models import Claim
from memory.store import InMemoryStore
from memory_api.app import create_app

T0 = datetime(2026, 11, 15, 9, 0, tzinfo=timezone.utc)


def _client(tmp_path, store) -> TestClient:
    return TestClient(create_app(state_dir=tmp_path, store=store, episode_store=InMemoryEpisodeStore(),
                                 claim_extractor=StubClaimExtractor()))


def _ask(client: TestClient, *ids: str) -> dict:
    response = client.get("/versions", params={"ids": ",".join(ids)})
    assert response.status_code == 200, response.text
    return response.json()


def test_the_reply_names_every_id_asked_and_nothing_else(tmp_path) -> None:
    store = InMemoryStore()
    first, second, other = (Claim(episode_id=uuid4(), text=t, timestamp=T0) for t in ("deploy on friday", "notes go out", "lunch"))
    for claim in (first, second, other):
        store.write(claim)
    client = _client(tmp_path, store)

    body = _ask(client, str(first.id), "no-such-claim", str(second.id))

    assert set(body["versions"]) == {str(first.id), str(second.id)}, "only the ids asked, never the whole store"
    assert body["missing"] == ["no-such-claim"]
    assert _ask(client) == {"versions": {}, "missing": []}


def test_a_version_is_stable_until_the_claim_changes(tmp_path) -> None:
    store = InMemoryStore()
    claim = Claim(episode_id=uuid4(), text="the deploy window is thursday", timestamp=T0)
    store.write(claim)
    client = _client(tmp_path, store)
    before = _ask(client, str(claim.id))["versions"][str(claim.id)]

    assert _ask(client, str(claim.id))["versions"][str(claim.id)] == before, "asked twice, nothing changed"

    claim.status = "superseded"     # another claim replaced it: the id stays, the claim is no longer the active one
    after = _ask(client, str(claim.id))["versions"][str(claim.id)]

    assert after != before and "superseded" in after


def test_a_wiki_page_keeps_its_id_and_changes_version_when_it_is_rewritten(tmp_path) -> None:
    from memory.store.karpathy_llm_wiki import KarpathyLLMWikiStore
    from memory.wiki.fold import Folder
    from memory.wiki.page import WikiPage

    store = KarpathyLLMWikiStore(str(tmp_path / "wiki"), folder=Folder(model="ollama_chat/gemma3:4b"))
    page = WikiPage.new("deploy window")
    page.apply("The deploy window is thursday.", [], None, now=T0)
    store._save(page)
    client = _client(tmp_path, store)
    (page_id,) = [str(c.id) for c in store.claims()]
    before = _ask(client, page_id)

    page.apply("The deploy window was moved to friday.", [], None, now=T0.replace(hour=10))
    store._save(page)
    after = _ask(client, page_id)

    assert before["missing"] == after["missing"] == []
    assert before["versions"][page_id] != after["versions"][page_id], "same page, same id, another version"
    assert T0.replace(hour=10).isoformat() in after["versions"][page_id]
