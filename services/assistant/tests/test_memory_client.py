"""MemoryClient -- the assistant's only route to the store.

All HTTP stubbed with respx, same pattern as ingest-forwarder.
"""

from __future__ import annotations

import httpx
import respx
from conftest import make_claim

from assistant.models import MemoryQuery
from assistant.pipeline import MemoryClient

BASE = "http://memory-api:8000"


@respx.mock
def test_a_query_becomes_a_search_call() -> None:
    route = respx.get(f"{BASE}/search").mock(
        return_value=httpx.Response(200, json={"results": [make_claim()]})
    )

    with MemoryClient(base_url=BASE) as client:
        results = client.search(MemoryQuery(text="the deploy window", k=3))

    assert len(results) == 1
    assert route.calls.last.request.url.params["q"] == "the deploy window"
    assert route.calls.last.request.url.params["k"] == "3"


@respx.mock
def test_filters_are_sent_even_though_search_ignores_them_today() -> None:
    """Sending them now means nothing here changes the day the endpoint
    honours them.
    """
    route = respx.get(f"{BASE}/search").mock(return_value=httpx.Response(200, json={"results": []}))

    with MemoryClient(base_url=BASE) as client:
        client.search(MemoryQuery(text="q", filters={"status": "active"}))

    assert route.calls.last.request.url.params["status"] == "active"


@respx.mock
def test_an_empty_result_is_a_normal_answer() -> None:
    respx.get(f"{BASE}/search").mock(return_value=httpx.Response(200, json={"results": []}))

    with MemoryClient(base_url=BASE) as client:
        assert client.search(MemoryQuery(text="q")) == []


@respx.mock
def test_a_memory_server_that_is_down_surfaces_nothing_rather_than_raising() -> None:
    """A recall that finds nothing is a normal outcome; a recall that
    raises through the API is not.
    """
    respx.get(f"{BASE}/search").mock(side_effect=httpx.ConnectError("refused"))

    with MemoryClient(base_url=BASE) as client:
        assert client.search(MemoryQuery(text="q")) == []


@respx.mock
def test_a_server_error_surfaces_nothing_rather_than_raising() -> None:
    respx.get(f"{BASE}/search").mock(return_value=httpx.Response(500))

    with MemoryClient(base_url=BASE) as client:
        assert client.search(MemoryQuery(text="q")) == []


def test_the_similarity_floor_is_sent_to_the_server() -> None:
    """architecture.md section 6: the floor lives in the Memory API. The
    client forwards it; it no longer applies one to a positional proxy."""
    from assistant.pipeline.memory_client import MemoryClient
    from assistant.models import MemoryQuery
    import httpx, respx

    with respx.mock(base_url=BASE) as mock:
        route = mock.get("/search").mock(return_value=httpx.Response(200, json={"results": [{"text": "x", "score": 0.9}]}))
        with MemoryClient(base_url=BASE, similarity_floor=0.4) as client:
            results = client.search(MemoryQuery(text="deploy", filters={}, k=3))

    params = dict(route.calls[0].request.url.params)
    assert params["floor"] == "0.4" and params["k"] == "3"
    assert results[0]["score"] == 0.9
