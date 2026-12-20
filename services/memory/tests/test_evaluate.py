from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

import litellm

from memory.config import MemoryConfig
from memory.datasource.evaluation import EvaluationQuery
from memory.distill import LLMClaimExtractor, StubClaimExtractor
from memory.episode_store import InMemoryEpisodeStore
from memory.evaluate import (
    _default_claim_extractor,
    _print_cost_estimate,
    evaluate,
    get_relevance_judge,
    lexical_overlap_f1,
    provenance_overlap_f1,
    run_evaluation,
)
from memory.models import Claim
from memory.store import InMemoryStore

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


# --- _default_claim_extractor -----------------------------------------------


def test_default_claim_extractor_is_stub_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_EVAL_CLAIM_EXTRACTOR", "stub")
    assert isinstance(_default_claim_extractor(), StubClaimExtractor)


def test_default_claim_extractor_is_llm_with_no_cache_dir_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_EVAL_CLAIM_EXTRACTOR", "llm")
    monkeypatch.delenv("MEMORY_LLM_CACHE_DIR", raising=False)

    extractor = _default_claim_extractor()

    assert isinstance(extractor, LLMClaimExtractor)
    assert extractor.cache_dir is None


def test_default_claim_extractor_threads_through_cache_dir_env_var(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "llm-cache"
    monkeypatch.setenv("MEMORY_EVAL_CLAIM_EXTRACTOR", "llm")
    monkeypatch.setenv("MEMORY_LLM_CACHE_DIR", str(cache_dir))

    extractor = _default_claim_extractor()

    assert isinstance(extractor, LLMClaimExtractor)
    assert extractor.cache_dir == cache_dir
    assert cache_dir.exists()  # LLMClaimExtractor creates it on construction


# --- lexical_overlap_f1 -----------------------------------------------------


def test_identical_text_scores_a_perfect_f1() -> None:
    assert lexical_overlap_f1("deploy moved to friday", "deploy moved to friday") == 1.0


def test_disjoint_text_scores_zero() -> None:
    assert lexical_overlap_f1("deploy moved to friday", "lunch plans for tomorrow") == 0.0


def test_is_case_insensitive() -> None:
    assert lexical_overlap_f1("Deploy Moved To Friday", "deploy moved to friday") == 1.0


def test_partial_overlap_is_between_zero_and_one() -> None:
    score = lexical_overlap_f1("we moved the deploy to friday", "the deploy is on friday now")
    assert 0.0 < score < 1.0


def test_either_side_empty_scores_zero() -> None:
    assert lexical_overlap_f1("", "deploy moved to friday") == 0.0
    assert lexical_overlap_f1("deploy moved to friday", "") == 0.0


def test_is_symmetric() -> None:
    a, b = "we moved the deploy to friday", "the deploy is on friday now"
    assert lexical_overlap_f1(a, b) == lexical_overlap_f1(b, a)


# --- provenance_overlap_f1 ---------------------------------------------------


def test_overlapping_turn_range_scores_between_zero_and_one() -> None:
    claim = _claim("text", meeting_id="m1", turn_start=30, turn_end=36)
    query = EvaluationQuery(query="q", relevant_text="a", meeting_id="m1", relevant_spans=[(32, 35)])

    score = provenance_overlap_f1(claim, query)
    assert 0.0 < score < 1.0


def test_identical_turn_range_scores_a_perfect_f1() -> None:
    claim = _claim("text", meeting_id="m1", turn_start=32, turn_end=35)
    query = EvaluationQuery(query="q", relevant_text="a", meeting_id="m1", relevant_spans=[(32, 35)])

    assert provenance_overlap_f1(claim, query) == 1.0


def test_disjoint_turn_range_scores_zero() -> None:
    claim = _claim("text", meeting_id="m1", turn_start=0, turn_end=5)
    query = EvaluationQuery(query="q", relevant_text="a", meeting_id="m1", relevant_spans=[(50, 60)])

    assert provenance_overlap_f1(claim, query) == 0.0


def test_mismatched_meeting_id_scores_zero_even_with_overlapping_indices() -> None:
    claim = _claim("text", meeting_id="m1", turn_start=32, turn_end=35)
    query = EvaluationQuery(query="q", relevant_text="a", meeting_id="m2", relevant_spans=[(32, 35)])

    assert provenance_overlap_f1(claim, query) == 0.0


def test_claim_with_no_provenance_scores_zero() -> None:
    claim = _claim("text")  # no meeting_id/turn_start/turn_end
    query = EvaluationQuery(query="q", relevant_text="a", meeting_id="m1", relevant_spans=[(0, 5)])

    assert provenance_overlap_f1(claim, query) == 0.0


def test_query_with_no_relevant_spans_scores_zero() -> None:
    claim = _claim("text", meeting_id="m1", turn_start=0, turn_end=5)
    query = EvaluationQuery(query="q", relevant_text="a", meeting_id="m1")  # relevant_spans defaults to []

    assert provenance_overlap_f1(claim, query) == 0.0


def test_multiple_disjoint_query_spans_are_unioned() -> None:
    # claim covers turn 3 (inside the first disjoint span) and turn 20 (outside both)
    claim = _claim("text", meeting_id="m1", turn_start=3, turn_end=20)
    query = EvaluationQuery(query="q", relevant_text="a", meeting_id="m1", relevant_spans=[(0, 5), (50, 60)])

    score = provenance_overlap_f1(claim, query)
    assert 0.0 < score < 1.0  # partial overlap via the first span only


# --- get_relevance_judge() ---------------------------------------------------


def test_get_relevance_judge_defaults_to_lexical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_EVAL_JUDGE", raising=False)
    claim = _claim("the deploy moved to friday")
    query = EvaluationQuery(query="q", relevant_text="the deploy moved to friday")

    assert get_relevance_judge()(claim, query) == 1.0


def test_get_relevance_judge_reads_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_EVAL_JUDGE", "provenance")
    claim = _claim("irrelevant text with zero shared words", meeting_id="m1", turn_start=0, turn_end=1)
    query = EvaluationQuery(query="q", relevant_text="totally different phrasing", meeting_id="m1", relevant_spans=[(0, 1)])

    # the lexical judge would score 0.0 here (no shared words); provenance scores 1.0 (identical turn range)
    assert get_relevance_judge()(claim, query) == 1.0


def test_get_relevance_judge_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown MEMORY_EVAL_JUDGE"):
        get_relevance_judge("not-a-real-judge")


# --- evaluate() against a controlled InMemoryStore fixture ------------------


def _claim(
    text: str,
    meeting_id: str | None = None,
    turn_start: int | None = None,
    turn_end: int | None = None,
) -> Claim:
    return Claim(
        episode_id=uuid4(),
        text=text,
        timestamp=T0,
        meeting_id=meeting_id,
        turn_start=turn_start,
        turn_end=turn_end,
    )


def _store_with(*texts: str) -> InMemoryStore:
    store = InMemoryStore()
    for text in texts:
        store.write(_claim(text))
    return store


def test_a_relevant_top_result_scores_perfectly() -> None:
    store = _store_with("the deploy moved to friday")
    queries = [EvaluationQuery(query="deploy", relevant_text="the deploy moved to friday")]

    result = evaluate(store, queries, k=5, relevance_threshold=0.5)

    # one relevant result out of k=5 possible slots -> 0.2, not 1.0:
    # Precision@k divides by k, not by how many results came back.
    assert result.precision_at_k == pytest.approx(0.2)
    assert result.recall_at_k == 1.0
    assert result.mrr == 1.0
    assert result.f1_at_k == pytest.approx(2 * 0.2 * 1.0 / (0.2 + 1.0))


def test_a_query_with_no_matching_result_scores_zero() -> None:
    store = _store_with("the deploy moved to friday")
    queries = [EvaluationQuery(query="lunch", relevant_text="we are having lunch tomorrow")]

    result = evaluate(store, queries, k=5, relevance_threshold=0.5)

    assert result.precision_at_k == 0.0
    assert result.recall_at_k == 0.0
    assert result.mrr == 0.0
    assert result.f1_at_k == 0.0


def test_a_retrieved_but_irrelevant_result_hurts_precision_not_recall() -> None:
    # "deploy" matches (substring search) an unrelated claim about lunch.
    store = _store_with("deploy of the lunch menu happened")
    queries = [EvaluationQuery(query="deploy", relevant_text="the pull request was reviewed")]

    result = evaluate(store, queries, k=5, relevance_threshold=0.5)

    assert result.precision_at_k == 0.0
    assert result.recall_at_k == 0.0
    assert result.mrr == 0.0


def test_relevance_threshold_changes_the_relevant_verdict() -> None:
    store = _store_with("we moved the deploy to friday afternoon")
    queries = [EvaluationQuery(query="deploy", relevant_text="the deploy is scheduled for friday")]

    lenient = evaluate(store, queries, k=5, relevance_threshold=0.1)
    strict = evaluate(store, queries, k=5, relevance_threshold=0.99)

    assert lenient.recall_at_k == 1.0
    assert strict.recall_at_k == 0.0


def test_mrr_rewards_relevant_results_ranked_earlier() -> None:
    store = InMemoryStore()
    store.write(_claim("completely unrelated filler about the weather"))
    store.write(_claim("the deploy moved to friday"))
    queries = [EvaluationQuery(query="", relevant_text="the deploy moved to friday")]

    result = evaluate(store, queries, k=5, relevance_threshold=0.5)

    # the relevant claim is second among the two results -> reciprocal rank 1/2
    assert result.mrr == pytest.approx(0.5)


def test_k_truncates_the_results_considered() -> None:
    store = InMemoryStore()
    for i in range(10):
        store.write(_claim(f"filler claim number {i}"))
    store.write(_claim("the target deploy claim"))
    queries = [EvaluationQuery(query="", relevant_text="the target deploy claim")]

    # the relevant claim is last (11th); k=5 never sees it, k=20 does
    truncated = evaluate(store, queries, k=5, relevance_threshold=0.5)
    full = evaluate(store, queries, k=20, relevance_threshold=0.5)

    assert truncated.recall_at_k == 0.0
    assert full.recall_at_k == 1.0


def test_evaluate_raises_on_empty_query_list() -> None:
    with pytest.raises(ValueError, match="no evaluation queries"):
        evaluate(InMemoryStore(), [], k=5)


def test_evaluate_with_the_provenance_judge_scores_via_turn_overlap_not_text() -> None:
    """A store's search() still matches on text (that's what's being
    retrieved), but relevance is judged purely by turn-range overlap
    here -- deliberately using claim text that shares zero words with
    the query's relevant_text, to prove the provenance judge doesn't
    fall back to lexical matching at all.
    """
    store = InMemoryStore()
    store.write(_claim("zero shared words with the ground truth", meeting_id="m1", turn_start=30, turn_end=35))
    queries = [
        EvaluationQuery(
            query="zero shared words",
            relevant_text="a completely different abstractive summary",
            meeting_id="m1",
            relevant_spans=[(32, 33)],
        )
    ]

    result = evaluate(store, queries, k=5, relevance_threshold=0.1, relevance_judge=provenance_overlap_f1)

    assert result.recall_at_k == 1.0
    assert result.mrr == 1.0


# --- run_evaluation() end-to-end wiring (QMSum -> segmenter -> store) -------

_FIXTURE_MEETING = {
    "topic_list": [],
    "general_query_list": [],
    "specific_query_list": [
        {
            "query": "What did Alice propose?",
            "answer": "Alice proposed moving the deploy to friday.",
            "relevant_text_span": [["0", "0"]],
        }
    ],
    "meeting_transcripts": [
        {"speaker": "Alice", "content": "I think we should move the deploy to friday."},
        {"speaker": "Bob", "content": "Agreed, I will review the pull request tomorrow."},
    ],
}


def _write_qmsum_fixture(root: Path) -> None:
    split_dir = root / "ALL" / "test"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "meeting_a.json").write_text(json.dumps(_FIXTURE_MEETING))


def test_run_evaluation_wires_qmsum_through_to_a_scored_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMORY_QMSUM_DIR", str(tmp_path))
    _write_qmsum_fixture(tmp_path)

    # a run directory of its own: fresh() refuses the live layout (2026-09-25)
    config = MemoryConfig(dataset="qmsum", segmenter="fixed_window", store="in_memory", data_dir=str(tmp_path / "run"))
    result = run_evaluation(
        config=config,
        k=5,
        relevance_threshold=0.1,
        claim_extractor=StubClaimExtractor(),
        episode_store=InMemoryEpisodeStore(),
    )

    assert result.num_queries == 1
    assert 0.0 <= result.precision_at_k <= 1.0
    assert 0.0 <= result.mrr <= 1.0


def test_run_evaluation_with_the_provenance_judge_uses_qmsums_turn_index_ground_truth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end: QMSumDataSource's meeting_id/turn_index -> segmenter's
    build_episode() turn range -> StubClaimExtractor's propagated claim
    provenance -> provenance_overlap_f1 against relevant_text_span
    [["0","0"]]. The query text here is deliberately a literal substring
    of the transcript (so InMemoryStore's naive substring search()
    actually retrieves it -- retrieval is orthogonal to which judge
    scores relevance) but shares no words at all with the abstractive
    `answer`, so a lexical-judge run against this exact fixture would
    score zero recall while the provenance judge, scored on turn overlap
    alone, scores a hit.
    """
    monkeypatch.setenv("MEMORY_QMSUM_DIR", str(tmp_path))
    meeting = {
        "topic_list": [],
        "general_query_list": [],
        "specific_query_list": [
            {
                "query": "move the deploy to friday",
                "answer": "a completely different abstractive summary sharing no words",
                "relevant_text_span": [["0", "0"]],
            }
        ],
        "meeting_transcripts": [
            {"speaker": "Alice", "content": "I think we should move the deploy to friday."},
            {"speaker": "Bob", "content": "Agreed, I will review the pull request tomorrow."},
        ],
    }
    split_dir = tmp_path / "ALL" / "test"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "meeting_a.json").write_text(json.dumps(meeting))

    # a run directory of its own: fresh() refuses the live layout (2026-09-25)
    config = MemoryConfig(dataset="qmsum", segmenter="fixed_window", store="in_memory", data_dir=str(tmp_path / "run"))

    lexical_result = run_evaluation(
        config=config,
        k=5,
        relevance_threshold=0.3,
        claim_extractor=StubClaimExtractor(),
        episode_store=InMemoryEpisodeStore(),
        relevance_judge=get_relevance_judge("lexical"),
    )
    provenance_result = run_evaluation(
        config=config,
        k=5,
        relevance_threshold=0.3,
        claim_extractor=StubClaimExtractor(),
        episode_store=InMemoryEpisodeStore(),
        relevance_judge=get_relevance_judge("provenance"),
    )

    assert lexical_result.recall_at_k == 0.0
    assert provenance_result.recall_at_k == 1.0
    assert provenance_result.mrr == 1.0


def test_run_evaluation_logs_progress_per_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Found the hard way: a real batch run with no progress output at
    all is indistinguishable from a hang. This is the fix.
    """
    monkeypatch.setenv("MEMORY_QMSUM_DIR", str(tmp_path))
    _write_qmsum_fixture(tmp_path)

    # a run directory of its own: fresh() refuses the live layout (2026-09-25)
    config = MemoryConfig(dataset="qmsum", segmenter="fixed_window", store="in_memory", data_dir=str(tmp_path / "run"))
    with caplog.at_level(logging.INFO):
        run_evaluation(
            config=config,
            claim_extractor=StubClaimExtractor(),
            episode_store=InMemoryEpisodeStore(),
        )

    messages = [r.message for r in caplog.records]
    assert any("episodes to process" in m for m in messages)
    assert any(m.startswith("[1/1]") and "processed in" in m for m in messages)


def test_run_evaluation_rejects_a_dataset_without_ground_truth() -> None:
    config = MemoryConfig(dataset="stub", store="in_memory")

    with pytest.raises(ValueError, match="EvaluationDataSource"):
        run_evaluation(config=config, claim_extractor=StubClaimExtractor())


# --- --estimate-cost (memory.evaluate._print_cost_estimate) -----------------


def test_print_cost_estimate_makes_no_real_llm_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def fail_if_called(**kwargs):
        raise AssertionError("estimate-cost must never call the real LLM")

    monkeypatch.setattr(litellm, "completion", fail_if_called)
    monkeypatch.setenv("MEMORY_LLM_MODEL", "openai/gpt-4o-mini")

    config = MemoryConfig(dataset="stub", store="in_memory")
    _print_cost_estimate(config)  # must not raise

    output = capsys.readouterr().out
    assert "model=openai/gpt-4o-mini" in output
    assert "estimated_cost_usd=$" in output


def test_print_cost_estimate_reflects_the_configured_dataset_and_segmenter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("MEMORY_LLM_MODEL", "openai/gpt-4o-mini")
    config = MemoryConfig(dataset="stub", segmenter="fixed_window", store="in_memory")

    _print_cost_estimate(config)

    output = capsys.readouterr().out
    assert "dataset=stub segmenter=fixed_window" in output
    assert "episodes=" in output
    assert "llm_calls=" in output
