"""The bearer token screenpipe requires comes from SCREENPIPE_API_KEY."""

from turn_assembler.client import ScreenpipeClient


def test_client_sends_the_api_key_as_a_bearer_token(monkeypatch) -> None:
    monkeypatch.setenv("SCREENPIPE_API_KEY", "abc123")
    with ScreenpipeClient(base_url="http://127.0.0.1:3030") as c:
        assert c._client.headers["Authorization"] == "Bearer abc123"


def test_client_sends_no_header_without_a_key(monkeypatch) -> None:
    monkeypatch.delenv("SCREENPIPE_API_KEY", raising=False)
    with ScreenpipeClient(base_url="http://127.0.0.1:3030") as c:
        assert "Authorization" not in c._client.headers
