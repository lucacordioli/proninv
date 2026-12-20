"""The wiki's model boundary against a mocked `litellm.completion` — no
real network, same rule as `test_llm_claim_extractor.py`. What is tested
is the plumbing the scripted `FakeFolder` in `test_karpathy_llm_wiki.py`
stands in for: parsing, the failure policy, the cache, and that the
conventions really reach the model.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import litellm
import pytest

from memory.models import Episode
from memory.wiki import WikiPage
from memory.wiki.fold import Answer, Folder, PageUpdate

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def episode(text="deploy moved to friday"):
    return Episode(text=text, speakers=["PM"], start_time=T0, end_time=T0 + timedelta(minutes=5), meeting_id="EN2001a")


def _response(content: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.fixture
def calls(monkeypatch):
    """Records every completion call; `calls.reply` is what the model says."""
    record = SimpleNamespace(kwargs=[], reply=json.dumps({"pages": []}), error=None)

    def fake_completion(**kwargs):
        record.kwargs.append(kwargs)
        if record.error is not None:
            raise record.error
        return _response(record.reply)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.delenv("MEMORY_LLM_ON_PARSE_ERROR", raising=False)
    return record


def test_route_parses_subjects_and_kinds(calls) -> None:
    calls.reply = json.dumps({"pages": [{"subject": "  sarah ", "kind": "entity"},
                                        {"subject": "the deploy window"},
                                        {"subject": "Sarah", "kind": "entity"},        # duplicate, case-insensitive
                                        {"subject": "odd", "kind": "not-a-kind"}]})

    routed = Folder(model="test/model").route(episode(), [])

    assert [(r.subject, r.kind) for r in routed] == [("sarah", "entity"), ("the deploy window", "concept"), ("odd", "concept")]


def test_route_shows_the_model_the_index_and_the_conventions(calls) -> None:
    folder = Folder(model="test/model", conventions="# Conventions\n\nBe terse.")
    existing = [WikiPage.new("the deploy window"), WikiPage.new("sarah", kind="entity")]

    folder.route(episode(), existing)

    system, user = (m["content"] for m in calls.kwargs[0]["messages"])
    assert "Be terse." in system
    assert "- sarah (entity)" in user and "- the deploy window (concept)" in user
    assert "deploy moved to friday" in user


def test_json_inside_a_fence_or_prose_is_still_parsed(calls) -> None:
    calls.reply = 'Sure! Here you go:\n```json\n{"body": "Friday.", "links": ["sarah"]}\n```\nHope that helps.'

    update = Folder(model="test/model").rewrite("the deploy window", "", episode())

    assert update == PageUpdate(body="Friday.", links=["sarah"])


def test_an_unparseable_reply_is_skipped_and_explained(calls) -> None:
    calls.reply = "I cannot help with that."
    folder = Folder(model="test/model")

    assert folder.route(episode(), []) is None
    assert folder.last_failure and "unparseable AffectedPages" in folder.last_failure


def test_an_unparseable_reply_raises_under_the_raise_policy(calls) -> None:
    calls.reply = "nope"

    with pytest.raises(Exception):
        Folder(model="test/model", on_parse_error="raise").route(episode(), [])


def test_a_timeout_is_skipped_by_default_and_raised_on_request(calls) -> None:
    calls.error = litellm.Timeout("slow", model="test/model", llm_provider="test")

    folder = Folder(model="test/model", num_retries=0)
    assert folder.summarise_source(episode()) is None
    assert "timed out" in folder.last_failure

    with pytest.raises(litellm.Timeout):
        Folder(model="test/model", num_retries=0, on_parse_error="raise").summarise_source(episode())


def test_other_api_errors_propagate(calls) -> None:
    """Auth and rate-limit problems affect every later call too; masking
    them would silently produce an empty wiki."""
    calls.error = litellm.RateLimitError("slow down", model="test/model", llm_provider="test")

    with pytest.raises(litellm.RateLimitError):
        Folder(model="test/model").route(episode(), [])


def test_the_cache_makes_a_repeated_call_free(calls, tmp_path) -> None:
    calls.reply = json.dumps({"body": "Friday.", "links": []})
    folder = Folder(model="test/model", cache_dir=tmp_path / "cache")

    first = folder.rewrite("the deploy window", "", episode())
    second = folder.rewrite("the deploy window", "", episode())

    assert first == second
    assert len(calls.kwargs) == 1


def test_the_cache_key_includes_the_conventions(calls, tmp_path) -> None:
    """Edit the schema and the model must be asked again -- a cached
    answer to the old conventions is not an answer to the new ones."""
    calls.reply = json.dumps({"body": "Friday.", "links": []})
    folder = Folder(model="test/model", cache_dir=tmp_path / "cache", conventions="v1")
    folder.rewrite("the deploy window", "", episode())

    folder.conventions = "v2"
    folder.rewrite("the deploy window", "", episode())

    assert len(calls.kwargs) == 2


def test_a_failed_call_is_not_cached(calls, tmp_path) -> None:
    calls.reply = "garbage"
    folder = Folder(model="test/model", cache_dir=tmp_path / "cache")
    folder.rewrite("x", "", episode())

    calls.reply = json.dumps({"body": "Fixed.", "links": []})
    assert folder.rewrite("x", "", episode()).body == "Fixed."


def test_synthesise_shows_the_pages_and_returns_citations(calls) -> None:
    calls.reply = json.dumps({"text": "Friday at 3pm.", "cited": ["the deploy window"]})
    page = WikiPage.new("the deploy window")
    page.body = "Friday at 3pm."

    answer = Folder(model="test/model").synthesise("when is the deploy?", [page])

    assert answer == Answer(text="Friday at 3pm.", cited=["the deploy window"])
    user = calls.kwargs[0]["messages"][1]["content"]
    assert "### the deploy window" in user and "when is the deploy?" in user


def test_synthesise_with_no_pages_does_not_call_the_model(calls) -> None:
    answer = Folder(model="test/model").synthesise("anything?", [])

    assert answer.cited == [] and calls.kwargs == []


def test_model_and_policy_come_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_LLM_MODEL", "ollama/qwen2.5:7b")
    monkeypatch.delenv("MEMORY_WIKI_MODEL", raising=False)
    monkeypatch.setenv("MEMORY_LLM_ON_PARSE_ERROR", "raise")
    assert Folder().model == "ollama/qwen2.5:7b"
    assert Folder().on_parse_error == "raise"

    monkeypatch.setenv("MEMORY_WIKI_MODEL", "openai/gpt-4o-mini")
    assert Folder().model == "openai/gpt-4o-mini"

    monkeypatch.setenv("MEMORY_LLM_ON_PARSE_ERROR", "explode")
    with pytest.raises(ValueError):
        Folder()


# --- the calls added for the gist's query, special pages, lint and log ----

def test_select_reads_the_index_and_returns_subjects_in_order(calls) -> None:
    calls.reply = json.dumps({"subjects": ["the deploy window", " Release Notes ", "the deploy window", "x", "y"]})

    chosen = Folder(model="test/model").select("when?", "# Index\n- [the deploy window](pages/x.md)", k=3, recent="## [d] ingest | a")

    assert chosen == ["the deploy window", "Release Notes", "x"]
    user = calls.kwargs[0]["messages"][1]["content"]
    assert "# Index" in user and "## [d] ingest | a" in user and "Question: when?" in user


def test_route_is_shown_the_recent_log(calls) -> None:
    Folder(model="test/model").route(episode(), [], recent="## [2026-08-22] ingest | EN2001a")

    assert "## [2026-08-22] ingest | EN2001a" in calls.kwargs[0]["messages"][1]["content"]


def test_rewrite_reports_a_contradiction(calls) -> None:
    calls.reply = json.dumps({"body": "Friday. (Earlier: monday -- superseded.)", "links": [], "contradicted": True})

    update = Folder(model="test/model").rewrite("the deploy window", "Monday.", episode())

    assert update.contradicted is True


def test_special_pages_get_their_own_prompt(calls) -> None:
    calls.reply = json.dumps({"body": "Covers [[the deploy window]].", "links": []})
    folder = Folder(model="test/model")

    folder.special("overview", "", "- the deploy window (concept)", "Deploy moved.")
    folder.special("synthesis", "Old.", "- the deploy window (concept)", "Deploy moved.")

    systems = [c["messages"][0]["content"] for c in calls.kwargs]
    assert "overview.md" in systems[0] and "synthesis.md" in systems[1]
    assert "Current text:\nOld." in calls.kwargs[1]["messages"][1]["content"]


def test_suggest_parses_questions_and_sources(calls) -> None:
    calls.reply = json.dumps({"gaps": [{"subject": "x", "missing": "its owner"}],
                              "questions": ["Who signs off?"], "sources": ["the release checklist"]})

    out = Folder(model="test/model").suggest("- x (concept)", "## [d] lint | 0")

    assert out.gaps[0].subject == "x" and out.gaps[0].missing == "its owner"
    assert out.questions == ["Who signs off?"] and out.sources == ["the release checklist"]


def test_a_long_episode_is_chunked_and_the_chunks_are_unioned(calls, monkeypatch) -> None:
    """Same splitter as the claim extractor, so a whole-meeting episode
    (MeetingBank) cannot blow the context window on the wiki path."""
    import memory.wiki.fold as fold
    monkeypatch.setattr(fold, "_chunk_budget_tokens", lambda model: 12)
    monkeypatch.setattr(fold, "chunk_text", lambda text, model, budget: [text[: len(text) // 2], text[len(text) // 2 :]])
    replies = iter([
        json.dumps({"pages": [{"subject": "a"}]}),
        json.dumps({"pages": [{"subject": "b"}, {"subject": "a"}]}),
        json.dumps({"summary": "first half."}),
        json.dumps({"summary": "second half."}),
        json.dumps({"body": "after one", "links": [], "contradicted": True}),
        json.dumps({"body": "after two", "links": ["a"]}),
    ])

    def fake_completion(**kwargs):
        calls.kwargs.append(kwargs)
        return _response(next(replies))

    monkeypatch.setattr(litellm, "completion", fake_completion)
    folder = Folder(model="test/model")
    ep = episode("one two three four five six seven eight")

    assert [r.subject for r in folder.route(ep, [])] == ["a", "b"]
    assert folder.summarise_source(ep) == "first half. second half."
    update = folder.rewrite("a", "", ep)

    assert update.body == "after two" and update.links == ["a"] and update.contradicted is True
    assert "after one" in calls.kwargs[5]["messages"][1]["content"]     # second chunk saw the first's body
    assert "context may be missing" in calls.kwargs[0]["messages"][1]["content"]


def test_the_reviewers_emphasis_reaches_every_rewrite(calls) -> None:
    calls.reply = json.dumps({"body": "Friday.", "links": []})

    Folder(model="test/model").rewrite("the deploy window", "", episode(), emphasis="who owns the follow-up")

    assert "emphasise: who owns the follow-up" in calls.kwargs[0]["messages"][1]["content"]


def test_the_ollama_reply_exposes_tokens_under_usage_not_on_itself() -> None:
    """The shape that cost 58 episodes on 2026-09-23. `_OllamaReply` mimics
    a litellm response, so the counts live under `usage`; a diagnostic read
    `reply.prompt_tokens`, raised AttributeError on EVERY call, and every
    episode failed its way to being dropped."""
    from memory.wiki.fold import _OllamaReply

    reply = _OllamaReply("body", 8195, 40, "stop")

    assert reply.usage.prompt_tokens == 8195
    assert reply.usage.completion_tokens == 40
    assert not hasattr(reply, "prompt_tokens"), "reading this directly is the bug"


def test_a_prompt_that_fits_but_came_back_short_is_reported_not_failed(monkeypatch, caplog) -> None:
    """Belt and braces behind the refusal above: if ollama still reports
    far fewer prompt tokens than were sent, that is logged loudly -- and
    the diagnostic itself can never fail the write."""
    import io, json, logging
    from memory.wiki import fold

    class _Resp(io.StringIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "16384")
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: _Resp(json.dumps({
        "message": {"content": '{"ok": true}'}, "prompt_eval_count": 1200, "eval_count": 40, "done_reason": "stop",
    })))
    with caplog.at_level(logging.WARNING, logger="memory.wiki.fold"):
        # ~7k tokens of prose: inside the window, so it is sent -- and the model says it saw 1,200
        reply = fold._ollama_chat("ollama_chat/gemma3:4b", _PROSE * 60, _PROSE * 60, {"properties": {}}, 0.0, 30.0)

    assert reply.choices[0].message.content == '{"ok": true}'
    assert any("TRUNCATED" in r.message for r in caplog.records)


# --- the writer's window (2026-09-24) -----------------------------------------


def test_repeated_screen_dumps_collapse_but_indices_and_speech_survive() -> None:
    """`_reduced_text` reads only modality, text and who(); a duck-typed
    episode keeps the test about the reduction, not about building Records."""
    from types import SimpleNamespace as NS
    from memory.wiki.fold import _reduced_text
    same = "File Edit View Window Help sidebar chat cowork " * 40
    rec = lambda modality, text, who=None: NS(modality=modality, text=text, who=lambda: who)
    ep = NS(text="", records=[
        rec("speech", "the deploy moved to friday", "Sarah"),
        rec("screen", same + "a"),
        rec("screen", same + "b"),                                    # the same window, re-dumped
        rec("screen", "a completely different window about kinetic storage " * 5),
        rec("speech", "and the round trip is eighty percent", "Sarah"),
    ])
    out = _reduced_text(ep)
    assert "[0] Sarah: the deploy" in out and "[4] Sarah: and the round trip" in out, "speech never dropped"
    assert "[1]" in out and "[3]" in out, "first dump and the different window kept, ORIGINAL indices"
    assert "[2]" not in out, "the re-dump of the same window is gone"


def test_the_chunk_budget_for_an_ollama_model_is_the_runtime_window_not_the_advertised_one(monkeypatch) -> None:
    from memory.distill import llm_claim_extractor as x
    monkeypatch.setattr(x.litellm, "get_model_info", lambda m: {"max_input_tokens": 131072})
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "16384")
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_PREDICT", "3000")
    budget = x._chunk_budget_tokens("ollama_chat/gemma3:4b")
    assert budget <= x.ollama_effective_window() - x._OLLAMA_PROMPT_SURROUND_TOKENS
    assert budget > 8192 - 3000, "no longer halved: the measured window (2026-09-26), not num_ctx // 2"
    assert x._chunk_budget_tokens("azure/gpt-5-nano") > 100_000, "cloud models keep their real window"


def test_an_oversized_prompt_is_refused_before_ollama_can_truncate_it(monkeypatch) -> None:
    from memory.wiki import fold
    called = []
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: called.append(1))
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "16384")
    with pytest.raises(RuntimeError, match="refusing to fold a fragment"):
        # ~20k tokens of screen text: over any window this num_ctx allows
        fold._ollama_chat("ollama_chat/gemma3:4b", _SCREEN * 300, _SCREEN * 300, {"properties": {}}, 0.0, 30.0)
    assert not called, "no request was made"


# The two kinds of text the writer sees, measured against gemma3's own count
# on 2026-09-26: prose 5.3 characters a token, screen text 2.5.
_PROSE = ("The lecturer explained that a user interface is the point of connection between the user and the machine, "
          "and classified interfaces as graphical, touch, mobile, voice and gesture based. Input examples were pointing, "
          "text entry with a keyboard, and drawing with a pen or stylus; output displays were visual, tactile, olfactory and auditory. ")
_SCREEN = ("File Edit View Window Help  main.rs  lib.rs  Cargo.toml  fn supervise(state: &AppState) -> (bool, Vec<ProcessState>) { let plan = sup.plan(now); } "
           "12:41  proninv  memory-api  8000  8100  ollama  gemma3:4b  idle 120 s  queue 0 ")


def test_the_window_is_the_context_less_the_reply_not_half_of_it(monkeypatch) -> None:
    """Measured 2026-09-26 on the app's ollama (gemma3:4b, num_ctx 16384): 4k,
    8k, 10k, 13k and 15k-token prompts read whole, 17k cut to 8,195; num_predict
    3000 did not move the point. The old num_ctx // 2 refused prompts the
    model would have read in full and halved every chunk for nothing."""
    from memory.distill import llm_claim_extractor as x
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "16384")
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_PREDICT", "3000")
    assert x.ollama_effective_window() == 16384 - 3000 - x._OLLAMA_REPLY_MARGIN_TOKENS
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_PREDICT", "1500")
    assert x.ollama_effective_window() == 16384 - 1500 - x._OLLAMA_REPLY_MARGIN_TOKENS, "the reply cap is part of it"
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "2048")
    assert x.ollama_effective_window() == 1024, "never below the floor"


def test_prompt_tokens_are_counted_not_guessed_from_characters() -> None:
    """chars/4 called 9k characters of screen text 2.2k tokens; gemma read 3.6k.
    The estimate must come out at or above the real count for both kinds."""
    from memory.distill.llm_claim_extractor import estimate_prompt_tokens
    prose, screen = _PROSE * 40, _SCREEN * 40
    assert len(prose) == 13600 and len(screen) == 9040
    assert estimate_prompt_tokens("ollama_chat/gemma3:4b", prose) >= 2571, "gemma counted 2,571"
    assert estimate_prompt_tokens("ollama_chat/gemma3:4b", screen) >= 3611, "gemma counted 3,611; chars/4 said 2,260"
    assert estimate_prompt_tokens("ollama_chat/gemma3:4b", prose) < 2571 * 1.4, "and not absurdly over"
    assert estimate_prompt_tokens("ollama_chat/gemma3:4b", "") == 1


def test_the_index_is_sliced_to_the_relevant_lines_when_it_is_too_long() -> None:
    from memory.wiki.fold import _slice_index
    lines = ["# Index", "", "300 pages, 5 sources.", ""] + [f"- [page {i}](p{i}.md) — about topic {i}" for i in range(300)]
    lines[50] = "- [kinetic battery](kb.md) — flywheel storage and round trip efficiency"
    out = _slice_index("\n".join(lines), "what is the round trip efficiency of a flywheel", max_lines=10)
    assert "kinetic battery" in out and "# Index" in out
    assert out.count("\n- ") <= 10 and "more pages not shown" in out


# --- the writer's throughput knobs (2026-09-25) --------------------------------


def test_num_predict_is_a_knob_and_defaults_to_3000(monkeypatch) -> None:
    """1,500 cut three real page rewrites (done_reason=length, 2026-09-24)."""
    import io, json
    from memory.wiki import fold

    class _Resp(io.StringIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    sent: list[dict] = []

    def fake(req, timeout=None):
        sent.append(json.loads(req.data))
        return _Resp(json.dumps({"message": {"content": "{}"}, "prompt_eval_count": 10, "eval_count": 1, "done_reason": "stop"}))

    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.delenv("MEMORY_OLLAMA_NUM_PREDICT", raising=False)
    fold._ollama_chat("ollama_chat/gemma3:4b", "s", "u", {"properties": {}}, 0.0, 30.0)
    assert sent[-1]["options"]["num_predict"] == 3000
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_PREDICT", "4096")
    fold._ollama_chat("ollama_chat/gemma3:4b", "s", "u", {"properties": {}}, 0.0, 30.0)
    assert sent[-1]["options"]["num_predict"] == 4096


def test_an_ingest_routes_to_at_most_four_pages() -> None:
    """A three-minute slide routed to 15 pages and cost 18 calls, 6 m 47 s
    (2026-09-24). Every page is a rewrite and a takeaways call."""
    from memory.wiki.fold import MAX_PAGES_PER_INGEST, ROUTE_PROMPT, Folder
    assert MAX_PAGES_PER_INGEST == 4
    assert Folder(model="ollama_chat/x").max_pages == 4
    assert "4 is the limit, not a target" in ROUTE_PROMPT.format(max_pages=MAX_PAGES_PER_INGEST)


# --- the query path never takes a press down (2026-09-27) ---------------------


def test_select_returns_none_instead_of_raising_when_every_model_fails(monkeypatch) -> None:
    """`_call` re-raises when the whole chain fails (a write must fail and be
    retried). On the read path that was an HTTP 500 on /search for every
    press until the model came back, when the store has a keyword fallback."""
    from memory.wiki.fold import Folder
    folder = Folder(model="ollama_chat/gemma3:4b")

    def boom(self, prompt, user, schema, model=None, temperature=None):
        raise RuntimeError("prompt of ~28246 tokens exceeds ollama's effective window")

    monkeypatch.setattr(Folder, "_call", boom)
    assert folder.select("who owns the notes?", "# Index\n- [a](a.md) — a\n", 3) is None
    assert "RuntimeError" in (folder.last_failure or "")


def test_a_local_query_model_reads_an_index_sliced_to_its_window(monkeypatch) -> None:
    """The course index is ~28k tokens; gemma at num_ctx 16384 cannot read it
    whole, so it gets the lines nearest the question. A cloud model keeps
    the whole index -- the tour's 14/14 was measured that way."""
    from memory.wiki.fold import Folder, SelectedPages
    seen: dict[str, str] = {}

    def capture(self, prompt, user, schema, model=None, temperature=None):
        seen["user"] = user
        return SelectedPages(subjects=["bandwidth"])

    monkeypatch.setattr(Folder, "_call", capture)
    index = "# Index\n\n300 pages.\n\n" + "\n".join(
        f"- [page {i}](p{i}.md) — {'human information bandwidth bits per second' if i == 150 else 'something else about topic ' + str(i)}"
        for i in range(300)
    )
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_PREDICT", "500")
    local = Folder(model="ollama_chat/gemma3:4b")
    assert local.select("what is the bandwidth in bits per second?", index, 3) == ["bandwidth"]
    assert "more pages not shown" in seen["user"], "sliced"
    assert "human information bandwidth" in seen["user"], "and the relevant line survived the slice"

    monkeypatch.setenv("MEMORY_WIKI_QUERY_MODEL", "azure/gpt-5-nano")
    cloud = Folder(model="ollama_chat/gemma3:4b")
    assert cloud.query_model == "azure/gpt-5-nano"
    cloud.select("what is the bandwidth in bits per second?", index, 3)
    assert "more pages not shown" not in seen["user"] and "topic 299" in seen["user"], "a cloud model reads the whole index"


def test_a_rewrite_that_shrinks_the_page_by_more_than_half_is_said_out_loud(monkeypatch, caplog) -> None:
    """The reply is checked against what was asked: a rewrite keeps what the
    page said, so a body at under 40 % of its size has dropped facts."""
    import logging
    from memory.wiki.fold import Folder, PageUpdate
    folder = Folder(model="ollama_chat/gemma3:4b")
    monkeypatch.setattr(Folder, "_call", lambda self, prompt, user, schema, model=None, temperature=None: PageUpdate(body="Short now.", links=[], contradicted=False))
    monkeypatch.setattr(Folder, "_chunks", lambda self, episode: [("the excerpt", False)])
    from types import SimpleNamespace as NS
    from datetime import datetime, timezone
    ep = NS(text="the excerpt", speakers=["Mirna"], start_time=datetime(2026, 2, 26, tzinfo=timezone.utc), meeting_id="", records=[])
    with caplog.at_level(logging.WARNING, logger="memory.wiki.fold"):
        out = folder.rewrite("bandwidth", "A long page. " * 80, ep)
    assert out is not None and out.body == "Short now.", "not refused: a genuine consolidation exists"
    assert any("shrank the page" in r.message for r in caplog.records)


def test_select_slices_the_index_only_when_asked_to(calls, monkeypatch) -> None:
    """2026-10-05: a cloud model read the whole index (~44k tokens) on every
    search. MEMORY_WIKI_INDEX_SLICE_LINES is opt-in; unset, nothing changes."""
    index = "# Index\n\n## Concepts\n\n" + "\n".join(
        [f"- [page {i}](pages/p{i}.md) — about cooking pasta number {i}" for i in range(200)]
        + ["- [supervision meeting](pages/s.md) — the professor asks for the architecture diagram"]) + "\n\n## Sources\n\n" + "\n".join(
        f"- [2026-03-0{i % 9 + 1}](sources/s{i}.md) — what the lecture said and what its notes are about, the {i}th" for i in range(300))
    calls.reply = json.dumps({"subjects": ["supervision meeting"]})

    monkeypatch.delenv("MEMORY_WIKI_INDEX_SLICE_LINES", raising=False)
    Folder(model="test/model").select("architecture diagram for the professor", index, k=3)
    whole = calls.kwargs[-1]["messages"][1]["content"]
    assert "page 199" in whole and "not shown" not in whole, "unset: the whole index, as before"

    monkeypatch.setenv("MEMORY_WIKI_INDEX_SLICE_LINES", "40")
    chosen = Folder(model="test/model").select("what is the architecture diagram and what is its supervision about", index, k=3)
    sliced = calls.kwargs[-1]["messages"][1]["content"]
    assert chosen == ["supervision meeting"]
    assert "pages/s.md" in sliced and "not shown" in sliced and len(sliced) < len(whole) / 4
    # common words do not outvote the rare one, and sources do not crowd pages out
    assert sliced.count("](sources/") <= 10 and sliced.count("](pages/") == 40
    assert "## Sources" in sliced and "## Concepts" in sliced, "the headers stay"
