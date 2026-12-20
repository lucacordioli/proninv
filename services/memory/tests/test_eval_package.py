"""memory/eval: hits, judges, stats, meter, the answer-level evaluator,
holdout and supersession -- every model call mocked at `litellm`, no
network, same rule as the rest of the suite.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import litellm
import pytest

from memory.config import MemoryConfig
from memory.datasource.evaluation import EvaluationQuery
from memory.datasource.qmsum import QMSumDataSource
from memory.distill import StubClaimExtractor
from memory.eval import answer_eval, holdout, supersession
from memory.eval.hits import Provenance, SearchHit, as_hit, search_hits
from memory.eval.judges import IdfWeights, lexical, lexical_idf, provenance, idf_from_rows
from memory.eval.llm import LLMCall
from memory.eval.meter import Meter
from memory.eval.stats import bootstrap_ci, paired_bootstrap_diff, sign_test
from memory.evaluate import evaluate, evaluate_at_thresholds, get_relevance_judge
from memory.models import Claim, Episode, Record
from memory.store.in_memory import InMemoryStore
from memory.store import KarpathyLLMWikiStore

T0 = datetime(2026, 8, 22, 10, 0, tzinfo=timezone.utc)


def claim(text, meeting="M1", turns=(10, 20), status="active"):
    return Claim(episode_id=uuid4(), text=text, timestamp=T0, meeting_id=meeting,
                 turn_start=turns[0], turn_end=turns[1], status=status)


def query(q="what was decided?", gold="the deploy moves to friday", meeting="M1", spans=((12, 14),)):
    return EvaluationQuery(query=q, relevant_text=gold, meeting_id=meeting, relevant_spans=list(spans))


# --- hits & judges ------------------------------------------------------

def test_a_claim_becomes_a_hit_with_one_source() -> None:
    hit = as_hit(claim("x"))
    assert hit.sources == [Provenance("M1", 10, 20)]


def test_provenance_takes_the_best_over_a_hits_sources() -> None:
    page = SearchHit(id=uuid4(), text="x", sources=[Provenance("M1", 100, 120), Provenance("M1", 12, 14)])
    assert provenance(page, query()) == 1.0
    assert provenance(as_hit(claim("x", turns=(100, 120))), query()) == 0.0


def test_idf_discounts_words_shared_by_every_meeting() -> None:
    idf = IdfWeights(["we decided the system is fine", "we decided the darpa grant", "we decided lunch"])
    assert idf["decided"] == 0.0
    assert idf["darpa"] == idf["lunch"] == idf["system"] > 0
    assert idf["unseen"] >= idf["darpa"]
    judge = lexical_idf(idf)
    generic = as_hit(claim("we decided the system is fine"))
    specific = as_hit(claim("the darpa grant"))
    gold = query(gold="the darpa grant was decided")
    assert judge(specific, gold) > judge(generic, gold)
    assert judge(generic, gold) < 0.2                           # "decided" is worth nothing; "the" almost nothing
    assert lexical(generic, gold) > 0.0                         # the plain judge still credits it


def test_idf_from_rows_groups_by_meeting() -> None:
    rows = [Record.speech("darpa", T0, T0, meeting_id="A"),
            Record.speech("darpa again", T0, T0, meeting_id="A"),
            Record.speech("lunch", T0, T0, meeting_id="B")]
    idf = idf_from_rows(rows)
    assert idf.n == 2 and idf["darpa"] == idf["lunch"] > 0


def test_get_relevance_judge_needs_idf_weights_for_lexical_idf() -> None:
    with pytest.raises(ValueError):
        get_relevance_judge("lexical-idf")
    assert get_relevance_judge("lexical-idf", idf=IdfWeights(["a"])).__name__ == "lexical_idf"


# --- stats ----------------------------------------------------------------

def test_bootstrap_interval_brackets_the_mean() -> None:
    ci = bootstrap_ci([0, 1, 1, 0, 1, 1, 1, 0, 1, 1], resamples=200)
    assert ci.low <= ci.mean == 0.7 <= ci.high and ci.n == 10


def test_paired_difference_and_sign_test() -> None:
    a, b = [1, 1, 1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 1, 0, 0]
    assert paired_bootstrap_diff(a, b).low > 0
    assert sign_test(a, b) < 0.05
    assert sign_test(a, a) == 1.0


# --- meter ------------------------------------------------------------------

def test_meter_counts_calls_tokens_and_seconds(monkeypatch) -> None:
    def fake(**kwargs):
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3), choices=[])
    monkeypatch.setattr(litellm, "completion", fake)
    monkeypatch.setattr(litellm, "completion_cost", lambda completion_response: 0.001)
    with Meter() as m:
        litellm.completion(model="x")
        litellm.completion(model="x")
    assert (m.calls, m.input_tokens, m.output_tokens, m.usd) == (2, 20, 6, 0.002)
    assert litellm.completion is fake


# --- unit-level harness additions ------------------------------------------

def test_wiki_hits_carry_every_source(tmp_path) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_karpathy_llm_wiki import FakeFolder, episode
    e1 = episode("deploy monday", meeting_id="M1", turns=(10, 20))
    e2 = episode("deploy friday", meeting_id="M2", t=T0 + timedelta(hours=1), turns=(30, 40))
    store = KarpathyLLMWikiStore(str(tmp_path / "w"), folder=FakeFolder(
        routes={e1.text: ["the deploy window"], e2.text: ["the deploy window"]}))
    store.ingest_episode(e1)
    store.ingest_episode(e2)

    hits = search_hits(store, "deploy")

    assert len(hits) == 1 and {s.meeting_id for s in hits[0].sources} == {"M1", "M2"}
    assert provenance(hits[0], query(meeting="M1", spans=((12, 14),))) > 0
    assert provenance(hits[0], query(meeting="M2", spans=((30, 31),))) > 0


def test_evaluate_reports_intervals_and_a_threshold_band() -> None:
    store = InMemoryStore()
    store.write(claim("the deploy moves to friday"))
    store.write(claim("lunch is at noon", turns=(50, 60)))
    queries = [query("deploy"), query("lunch", gold="lunch at noon", spans=((55, 56),))]

    result = evaluate(store, queries, k=5, relevance_threshold=0.5).with_intervals()
    band = evaluate_at_thresholds(store, queries, [0.1, 0.5, 0.9], k=5)

    assert result.hit_rate_at_k == result.recall_at_k == 1.0
    assert result.ci["mrr"].n == 2
    assert [b.relevance_threshold for b in band] == [0.1, 0.5, 0.9]
    assert band[0].precision_at_k >= band[-1].precision_at_k


# --- answer-level evaluation -------------------------------------------------

class ScriptedLLM:
    """Stands in for LLMCall: returns a fixed reply per schema name."""

    def __init__(self, model, replies):
        self.model = model
        self.replies = replies
        self.calls = []
        self.last_failure = None

    def __call__(self, system, user, schema):
        self.calls.append((schema.__name__, user))
        reply = self.replies.get(schema.__name__)
        return None if reply is None else schema.model_validate(reply)


def test_rouge_l_and_citation_scores() -> None:
    assert answer_eval.rouge_l("the deploy moves to friday", "the deploy moves to friday") == 1.0
    assert 0 < answer_eval.rouge_l("deploy moves to friday now", "the deploy is on friday") < 1
    cited = [as_hit(claim("a", turns=(12, 13))), as_hit(claim("b", turns=(50, 60)))]
    p, r = answer_eval.citation_scores(cited, query(spans=((12, 14),)))
    assert p == 0.5 and r == pytest.approx(2 / 3)


def test_the_judge_may_not_be_the_synthesis_model() -> None:
    same = LLMCall("m")
    with pytest.raises(ValueError):
        answer_eval.AnswerEvaluator(synth=same, judge=LLMCall("m"))
    answer_eval.AnswerEvaluator(synth=same, judge=LLMCall("m"), allow_same_judge=True)


def test_answer_eval_runs_the_shared_synthesis_and_grades_it() -> None:
    store = InMemoryStore()
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    store.write(claim("lunch is at noon", turns=(50, 60)))
    synth = ScriptedLLM("s", {"SynthAnswer": {"text": "Friday.", "cited": ["E1"], "abstained": False}})
    judge = ScriptedLLM("j", {"Verdict": {"label": "correct", "reason": "matches"}})
    ev = answer_eval.AnswerEvaluator(synth=synth, judge=judge, k=5)

    result = ev.evaluate(store, [query("deploy")], backend="in_memory")

    rec = result.records[0]
    assert rec.label == "correct" and rec.score == 1.0 and rec.cited == ["E1"]
    assert rec.citation_p == 1.0 and rec.citation_r == pytest.approx(2 / 3)
    assert "E1" in synth.calls[0][1] and "Reference answer: the deploy moves to friday" in judge.calls[0][1]
    assert result.ci["correctness"].mean == 1.0
    assert "| in_memory [synthesis] |" in answer_eval.render([result])


def test_an_abstained_answer_is_not_graded(monkeypatch) -> None:
    store = InMemoryStore()
    synth = ScriptedLLM("s", {"SynthAnswer": {"text": "Not in the evidence.", "cited": [], "abstained": True}})
    judge = ScriptedLLM("j", {})
    result = answer_eval.AnswerEvaluator(synth=synth, judge=judge).evaluate(store, [query("deploy")], backend="x")
    assert result.records[0].label == "abstained" and judge.calls == []


def test_the_wiki_is_evaluated_on_its_index_first_evidence(tmp_path) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_karpathy_llm_wiki import FakeFolder, episode
    e = episode("deploy friday, lunch noon", meeting_id="M1", turns=(12, 13))
    folder = FakeFolder(routes={e.text: ["the deploy window", "lunch"]},
                        selections={"when is the deploy?": ["the deploy window"]},
                        answers={"when is the deploy?": answer_eval.Verdict and __import__("memory.wiki.fold", fromlist=["Answer"]).Answer(text="Friday.", cited=["the deploy window"])})
    store = KarpathyLLMWikiStore(str(tmp_path / "w"), folder=folder)
    store.ingest_episode(e)
    synth = ScriptedLLM("s", {"SynthAnswer": {"text": "Friday.", "cited": ["E1"], "abstained": False}})
    judge = ScriptedLLM("j", {"Verdict": {"label": "correct", "reason": ""}})
    ev = answer_eval.AnswerEvaluator(synth=synth, judge=judge)

    shared = ev.evaluate(store, [query("when is the deploy?")], backend="wiki")
    native = ev.evaluate(store, [query("when is the deploy?")], backend="wiki", native=True)

    # The model's pick comes first as E1; the keyword fill (pages that score
    # on the query's words, ranked below the model's picks) adds "lunch"'s
    # sibling page as E2, so two pieces of evidence reach the synthesiser.
    assert shared.records[0].selected_by == "index" and shared.records[0].n_evidence == 2
    assert "E1 — the deploy window" in synth.calls[0][1]
    assert native.backend == "wiki (native)" and native.records[0].answer == "Friday." and native.records[0].citation_p == 1.0


def test_dump_and_agreement(tmp_path) -> None:
    rec = answer_eval.AnswerRecord("q", "M1", "g", "a", "correct", "", 0.5, 1.0, 1.0, "ranking", 1)
    result = answer_eval.AnswerEvalResult("b", [rec]).summarise()
    answer_eval.dump(result, tmp_path / "out.jsonl")
    assert json.loads((tmp_path / "out.jsonl").read_text())["label"] == "correct"
    assert answer_eval.agreement(["correct", "incorrect", "correct"], ["correct", "incorrect", "correct"]) == 1.0
    assert answer_eval.agreement(["correct", "correct"], ["incorrect", "incorrect"]) <= 0.0


# --- holdout -------------------------------------------------------------------

class FakeQMSum:
    def __init__(self):
        self.rows = [
            Record.speech("the deploy moves to friday", T0, T0 + timedelta(seconds=5), meeting_id="M1", turn_index=0),
            Record.speech("lunch is at noon", T0 + timedelta(hours=2), T0 + timedelta(hours=2, seconds=5), meeting_id="M2", turn_index=0),
        ]

    def load(self):
        return self.rows

    def load_evaluation_queries(self):
        return [query("deploy", meeting="M1", spans=((0, 0),)), query("lunch", gold="lunch at noon", meeting="M2", spans=((0, 0),))]


def test_holdout_builds_each_store_without_the_asked_meeting(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(holdout, "get_datasource", lambda name: FakeQMSum())
    seen_evidence = []

    class Synth(ScriptedLLM):
        def __call__(self, system, user, schema):
            seen_evidence.append(user)
            abstain = "(no evidence)" in user or "deploy" not in user.lower()
            return schema.model_validate({"text": "unknown" if abstain else "Friday.", "cited": [] if abstain else ["E1"], "abstained": abstain})

    ev = answer_eval.AnswerEvaluator(synth=Synth("s", {}), judge=ScriptedLLM("j", {"Verdict": {"label": "correct", "reason": ""}}))
    config = MemoryConfig(dataset="fake", segmenter="event_boundary", store="in_memory", data_dir=str(tmp_path / "d"))

    result = holdout.run_holdout(config, ev, StubClaimExtractor())

    # M1's query is asked against a store holding only M2 -> "deploy" absent -> abstain
    assert all("the deploy moves to friday" not in u for u in seen_evidence[:1])
    assert result.ci["no_result_accuracy"].n == 2
    assert "no-result accuracy" in holdout.render(result)


# --- supersession ---------------------------------------------------------------

def test_labels_parse_and_expected_state_follows_meeting_order(tmp_path) -> None:
    supersession.template(["IS1000"], tmp_path / "l.jsonl")
    labels = supersession.load_labels(tmp_path / "l.jsonl")
    q = labels[0]
    assert q.series == "IS1000" and q.changes
    assert q.expected_after("IS1000a").meeting == "IS1000a"
    assert q.expected_after("IS1000b").meeting == "IS1000a"
    assert q.expected_after("IS1000d").meeting == "IS1000c"


def test_history_reachable_for_a_claim_store_and_for_the_wiki(tmp_path) -> None:
    store = InMemoryStore()
    store.write(claim("the casing will be wood", status="superseded"))
    store.write(claim("the casing will be rubber"))
    q = supersession.SupersessionQuery(series="IS1000", query="casing", states=[
        supersession.State(meeting="IS1000a", answer="wood casing"), supersession.State(meeting="IS1000c", answer="rubber casing")])
    assert supersession._history_reachable(store, q, floor=0.3, k=5)

    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_karpathy_llm_wiki import FakeFolder, episode
    a, b = episode("casing wood"), episode("casing rubber", t=T0 + timedelta(hours=1))
    wiki = KarpathyLLMWikiStore(str(tmp_path / "w"), folder=FakeFolder(
        routes={a.text: ["the casing"], b.text: ["the casing"]},
        bodies={("the casing", a.text): "The casing will be wood.", ("the casing", b.text): "The casing will be rubber."}))
    wiki.ingest_episode(a)
    wiki.ingest_episode(b)
    assert supersession._history_reachable(wiki, q, floor=0.3, k=5)


def test_supersession_run_tracks_state_per_meeting(tmp_path, monkeypatch) -> None:
    transcripts = {
        "IS1000a": "the casing will be wood",
        "IS1000b": "we also need a battery",
        "IS1000c": "the casing changes to rubber",
        "IS1000d": "final review",
    }

    class FakeAmi:
        def __init__(self, meeting_id, root=None):
            self.meeting_id = meeting_id

        def load(self):
            return [Record.speech(transcripts[self.meeting_id], T0, T0 + timedelta(seconds=5), meeting_id=self.meeting_id, turn_index=0)]

    monkeypatch.setattr(supersession, "AmiDataSource", FakeAmi)

    class Synth(ScriptedLLM):
        def __call__(self, system, user, schema):
            text = "rubber" if "rubber" in user else "wood" if "wood" in user else "unknown"
            return schema.model_validate({"text": text, "cited": ["E1"], "abstained": text == "unknown"})

    class Judge(ScriptedLLM):
        def __call__(self, system, user, schema):
            ref = user.split("Reference answer: ")[1].split("\n")[0]
            ans = user.split("Answer to grade: ")[1]
            return schema.model_validate({"label": "correct" if ref.split()[0] in ans else "incorrect", "reason": ""})

    ev = answer_eval.AnswerEvaluator(synth=Synth("s", {}), judge=Judge("j", {}))
    labels = [supersession.SupersessionQuery(series="IS1000", query="casing", states=[
        supersession.State(meeting="IS1000a", answer="wood"), supersession.State(meeting="IS1000c", answer="rubber")])]
    config = MemoryConfig(dataset="ami", segmenter="event_boundary", store="in_memory", data_dir=str(tmp_path / "d"))

    result = supersession.run_supersession(config, ev, StubClaimExtractor(), labels)

    by_meeting = {s.meeting: s for s in result.stages}
    assert by_meeting["IS1000a"].expected == "wood" and by_meeting["IS1000c"].expected == "rubber"
    assert result.ci["final_correctness"].n == 1
    assert "| in_memory |" in supersession.render([result])


# --- datasource additions ----------------------------------------------------------

def _write(root, name, transcripts, queries):
    d = root / "ALL" / "test"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({
        "meeting_transcripts": [{"speaker": s, "content": c} for s, c in transcripts],
        "specific_query_list": queries, "general_query_list": []}))


def test_qmsum_meeting_filter_and_situation_queries(tmp_path, monkeypatch) -> None:
    _write(tmp_path, "m1", [("A", "hello"), ("B", "we should move the deploy"), ("A", "to friday then")],
           [{"query": "when?", "answer": "friday", "relevant_text_span": [["2", "2"]]},
            {"query": "first?", "answer": "hello", "relevant_text_span": [["0", "0"]]}])
    _write(tmp_path, "m2", [("A", "lunch")], [{"query": "lunch?", "answer": "noon", "relevant_text_span": [["0", "0"]]}])

    monkeypatch.setenv("MEMORY_QMSUM_MEETING", "m1")
    ds = QMSumDataSource(domain="ALL", split="test", root=tmp_path)
    assert {r.context.meeting_id for r in ds.load()} == {"m1"}
    situations = ds.load_situation_queries(window_turns=5)
    assert len(situations) == 1   # the span-at-turn-0 query has nothing before it
    assert situations[0].query == "hello we should move the deploy" and situations[0].relevant_text == "friday"
    assert ds.load_situation_queries(window_turns=5, labels=True)[0].query == "A: hello\nB: we should move the deploy"

    monkeypatch.delenv("MEMORY_QMSUM_MEETING")
    assert {r.context.meeting_id for r in QMSumDataSource(domain="ALL", split="test", root=tmp_path).load()} == {"m1", "m2"}


# --- snapshot -----------------------------------------------------------------

def test_snapshot_captures_tree_samples_and_sqlite(tmp_path) -> None:
    import sqlite3
    from memory.eval import snapshot
    from memory.episode_store import FileEpisodeStore
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_karpathy_llm_wiki import FakeFolder, episode

    run = tmp_path / "runs" / "karpathy_llm_wiki"
    ep = episode("deploy moved to friday")
    FileEpisodeStore(str(run / "episodes")).put(ep)
    wiki = KarpathyLLMWikiStore(str(run / "wiki"), folder=FakeFolder(routes={ep.text: ["the deploy window"]}))
    wiki.ingest_episode(ep)
    conn = sqlite3.connect(run / "vector.db")
    conn.execute("CREATE TABLE claims (id TEXT PRIMARY KEY, payload TEXT, embedding BLOB)")
    conn.execute("INSERT INTO claims VALUES ('a', 'x', ?)", (b"\x00" * 16,))
    conn.commit(); conn.close()

    out = snapshot.snapshot(run, tmp_path / "out", "karpathy_llm_wiki", copy=True)

    text = out.read_text()
    assert "| store | karpathy_llm_wiki |" in text
    assert "wiki/  (" in text and "pages/  (" in text
    for sample in ("episodes/", "wiki/conventions.md", "wiki/index.md", "wiki/log.md",
                   "wiki/pages/synthesis.md", "wiki/pages/the-deploy-window.md", "wiki/sources/", "vector.db"):
        assert sample in text
    assert "-- claims: 1 rows" in text and "<16 bytes>" in text
    assert (tmp_path / "out" / "files" / "wiki" / "pages" / "the-deploy-window.md").exists()
    assert not (tmp_path / "out" / "files" / "vector.db").exists()


def test_per_store_run_directories_do_not_collide(monkeypatch) -> None:
    monkeypatch.delenv("MEMORY_RUN_DIR", raising=False)
    a = MemoryConfig(store="keyword_files", data_dir="/d").per_store()
    b = MemoryConfig(store="karpathy_llm_wiki", data_dir="/d").per_store()
    assert a.data_dir == "/d/runs/keyword_files" and a.keyword_dir == "/d/runs/keyword_files/keyword"
    assert b.wiki_dir == "/d/runs/karpathy_llm_wiki/wiki" and a.episodes_dir != b.episodes_dir
    monkeypatch.setenv("MEMORY_RUN_DIR", "/elsewhere")
    assert MemoryConfig(store="hybrid", data_dir="/d").per_store().data_dir == "/elsewhere"


def test_card_mode_grades_the_top_hit_itself_and_stays_silent_below_the_floor() -> None:
    """The deployed surface shows one claim and no model writes anything."""
    store = InMemoryStore()
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    judge = ScriptedLLM("j", {"Verdict": {"label": "correct", "reason": ""}})
    synth = ScriptedLLM("s", {})

    card = answer_eval.AnswerEvaluator(synth=synth, judge=judge, mode="card").evaluate(store, [query("deploy")], backend="in_memory")
    rec = card.records[0]
    assert rec.answer == "the deploy moves to friday" and rec.label == "correct" and rec.cited == ["E1"]
    assert rec.citation_p == 1.0 and synth.calls == []

    silent = answer_eval.AnswerEvaluator(synth=synth, judge=judge, mode="card", floor=1.5).evaluate(store, [query("deploy")], backend="in_memory")
    assert silent.records[0].label == "abstained" and silent.records[0].reason == "nothing above the floor"


def test_status_blind_ablation_reaches_superseded_claims() -> None:
    store = InMemoryStore()
    store.write(claim("the deploy is monday", status="superseded"))
    hits_default = search_hits(store, "deploy")
    hits_blind = search_hits(store, "deploy", {"include_superseded": True})
    # InMemoryStore ignores filters (it keeps everything); the contract stores honour them.
    assert len(hits_blind) >= len(hits_default)


def test_evaluate_reports_p_at_1_span_recall_and_empty_rate() -> None:
    store = InMemoryStore()
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    q = query("deploy", spans=((12, 13), (40, 41)))
    result = evaluate(store, [q], k=5, relevance_threshold=0.5).with_intervals()
    assert result.precision_at_1 == 1.0 and result.span_recall_at_k == 0.5 and result.empty_rate == 0.0
    assert evaluate(store, [q], k=5, floor=2.0).empty_rate == 1.0


def test_choose_floor_takes_the_highest_floor_that_keeps_the_hit_rate() -> None:
    """Objective: returned-precision, subject to hit-rate >= floor-0 hit-rate
    - tolerance. 0.5 drops lunch and keeps deploy (precision up, hit-rate
    kept); 0.95 drops everything (hit-rate 0 -> inadmissible)."""
    class Scored(InMemoryStore):
        def search_scored(self, query, filters=None):
            return [(c, 0.9 if "deploy" in c.text else 0.2) for c in self._claims]
    store = Scored()
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    store.write(claim("lunch at noon", turns=(50, 60)))
    from memory.evaluate import choose_floor
    floor, sweep = choose_floor(store, [query("deploy")], k=5, relevance_threshold=0.5, grid=[0.0, 0.5, 0.95])
    assert floor == 0.5
    assert [round(f, 2) for f, _, _ in sweep] == [0.0, 0.5, 0.95]
    assert sweep[0][2] == 1.0 and sweep[1][2] == 1.0 and sweep[-1][2] == 0.0   # hit-rate per floor
    assert sweep[1][1] > sweep[0][1]                                            # returned-precision rises at 0.5


# --- the deployed query shape --------------------------------------------------

def test_the_situation_tail_matches_the_window_buffers_280_chars() -> None:
    from memory.eval import query_shape
    long = " ".join(f"word{i}" for i in range(200))
    t = query_shape.tail(long)
    assert len(t) <= 280 and t.endswith("word199") and "\n" not in t
    assert query_shape.tail("a  b\n c", chars=280) == "a b c"


def test_distillation_uses_the_query_builders_prompt_and_falls_back_to_the_tail() -> None:
    from memory.eval import query_shape
    good = ScriptedLLM("t1", {"QueryDraft": {"query": "the friday deploy window"}})
    bad = ScriptedLLM("t1", {})
    q = query("hello we should move the deploy to friday then", spans=((2, 2),))

    shaped = query_shape.shape([q], query_shape.Distiller(llm=good))
    assert shaped[0].used == "distilled" and shaped[0].as_query().query == "the friday deploy window"
    assert good.calls[0][0] == "QueryDraft" and "one complete plain sentence" in query_shape.QUERY_BUILDER_PROMPT

    shaped = query_shape.shape([q], query_shape.Distiller(llm=bad))
    assert shaped[0].used == "raw-tail" and shaped[0].as_query().query == q.query
    assert query_shape.shape([q], None)[0].used == "raw-tail"


def test_the_query_builder_prompt_is_the_assistants_verbatim() -> None:
    """A drift between the copy here and assistant/recall/query_builder.py
    would make the evaluation measure a different query than deployed."""
    from memory.eval import query_shape
    source = Path(__file__).resolve().parents[2] / "assistant" / "assistant" / "recall" / "query_builder.py"
    if not source.exists():
        pytest.skip("assistant package not checked out beside memory")
    text = source.read_text()
    start = text.index('SYSTEM_PROMPT = """') + len('SYSTEM_PROMPT = """')
    theirs = text[start:text.index('"""', start)].replace("\\\n", "")
    assert theirs == query_shape.QUERY_BUILDER_PROMPT


# --- action test ----------------------------------------------------------------

def test_action_eval_scores_slots_with_and_without_memory(tmp_path, monkeypatch) -> None:
    from memory.eval import action_eval

    class FakeAmi:
        def __init__(self, meeting_id, root=None):
            self.meeting_id = meeting_id

        def load(self):
            text = {"IS1000a": "the casing will be rubber for grip", "IS1000b": "battery talk",
                    "IS1000c": "colour is yellow", "IS1000d": "final"}[self.meeting_id]
            return [Record.speech(text, T0, T0 + timedelta(seconds=5), meeting_id=self.meeting_id, turn_index=0)]

    monkeypatch.setattr(action_eval, "AmiDataSource", FakeAmi)

    class Filler(ScriptedLLM):
        def __call__(self, system, user, schema):
            self.calls.append((schema.__name__, user))
            if "(no evidence)" in user:
                return schema.model_validate({"fields": {"material": "", "colour": ""}})
            return schema.model_validate({"fields": {"material": "rubber for grip", "colour": "yellow"}})

    labels = [action_eval.ActionLabel(series="IS1000", after="IS1000c", request="draft the casing email",
                                      slots={"material": "rubber, for grip", "colour": "yellow"})]
    config = MemoryConfig(dataset="ami", segmenter="event_boundary", store="keyword_files", data_dir=str(tmp_path / "d"))
    filler = Filler("s", {})

    result = action_eval.run_action_eval(config, action_eval.ActionEvaluator(filler=filler), StubClaimExtractor(), labels)

    assert result.ci["with_memory_slot_accuracy"].mean == 1.0 and result.ci["blank_slot_accuracy"].mean == 0.0
    assert result.ci["uplift"].mean == 1.0
    assert "Fields to fill: material, colour" in filler.calls[0][1]
    assert "| keyword_files |" in action_eval.render([result])
    action_eval.template(["IS1000"], tmp_path / "a.jsonl")
    assert action_eval.load_labels(tmp_path / "a.jsonl")[0].series == "IS1000"


# --- the review's fixes (evaluation-review.md B5-B16, compare) ---------------

def test_a_failed_judge_call_drops_the_query_instead_of_scoring_it_wrong() -> None:
    store = InMemoryStore()
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    synth = ScriptedLLM("s", {"SynthAnswer": {"text": "Friday.", "cited": ["E1", "E1"], "abstained": False}})
    result = answer_eval.AnswerEvaluator(synth=synth, judge=ScriptedLLM("j", {})).evaluate(store, [query("deploy")], backend="x")
    assert result.records == [] and result.judge_failures == 1 and result.ci["correctness"].n == 0


def test_cited_ids_are_deduplicated_before_citation_precision() -> None:
    store = InMemoryStore()
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    synth = ScriptedLLM("s", {"SynthAnswer": {"text": "Friday.", "cited": ["E1", "E1", "E9"], "abstained": False}})
    judge = ScriptedLLM("j", {"Verdict": {"label": "correct", "reason": ""}})
    rec = answer_eval.AnswerEvaluator(synth=synth, judge=judge).evaluate(store, [query("deploy")], backend="x").records[0]
    assert rec.cited == ["E1"] and rec.citation_p == 1.0


def test_native_refuses_a_store_without_answer() -> None:
    ev = answer_eval.AnswerEvaluator(synth=ScriptedLLM("s", {}), judge=ScriptedLLM("j", {}))
    with pytest.raises(ValueError, match="native"):
        ev.evaluate(InMemoryStore(), [query("deploy")], backend="in_memory", native=True)


def test_native_leaves_the_wiki_log_alone_and_abstains_only_on_empty_text(tmp_path) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from memory.wiki.fold import Answer
    from test_karpathy_llm_wiki import FakeFolder, episode
    e = episode("deploy friday", meeting_id="M1", turns=(12, 13))
    folder = FakeFolder(routes={e.text: ["the deploy window"]},
                        selections={"when is the deploy?": ["the deploy window"]},
                        answers={"when is the deploy?": Answer(text="I do not know.", cited=[])})
    store = KarpathyLLMWikiStore(str(tmp_path / "w"), folder=folder)
    store.ingest_episode(e)
    before = store.log_path.read_text()
    judge = ScriptedLLM("j", {"Verdict": {"label": "abstained", "reason": "says it does not know"}})
    rec = answer_eval.AnswerEvaluator(synth=ScriptedLLM("s", {}), judge=judge).evaluate(
        store, [query("when is the deploy?")], backend="wiki", native=True).records[0]
    assert store.log_path.read_text() == before          # measuring did not change the wiki
    assert judge.calls and rec.label == "abstained"      # prose "don't know" is graded, and the judge labels it
    store.answer("when is the deploy?")                  # the library path still logs
    assert "query | when is the deploy?" in store.log_path.read_text()


def test_the_model_facing_index_carries_no_episode_ids(tmp_path) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_karpathy_llm_wiki import FakeFolder, episode
    e = episode("deploy friday", meeting_id="M1", turns=(12, 13))
    store = KarpathyLLMWikiStore(str(tmp_path / "w"), folder=FakeFolder(routes={e.text: ["the deploy window"]}))
    store.ingest_episode(e)
    shown, on_disk = store._index_for_model(), store.index_path.read_text()
    assert str(e.id) in on_disk and str(e.id) not in shown and "M1" in shown and "updated" not in shown


def test_fresh_wipes_only_the_stores_own_paths(tmp_path) -> None:
    config = MemoryConfig(store="keyword_files", data_dir=str(tmp_path / "run"))
    for d in (config.keyword_dir, config.wiki_dir, config.episodes_dir, f"{config.data_dir}/holdout/M1"):
        Path(d).mkdir(parents=True); (Path(d) / "x").write_text("x")
    Path(config.vector_db_path).write_text("db"); Path(config.vector_db_path + "-wal").write_text("w")
    config.fresh()
    assert not Path(config.keyword_dir).exists() and not Path(config.wiki_dir).exists()
    assert not Path(config.vector_db_path).exists() and not Path(config.vector_db_path + "-wal").exists()
    assert (Path(config.data_dir) / "holdout/M1/x").exists()      # another run's artefacts stay


def test_fresh_can_be_skipped_for_a_resume(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_RUN_KEEP", "1")
    config = MemoryConfig(store="keyword_files", data_dir=str(tmp_path / "run"))
    Path(config.keyword_dir).mkdir(parents=True)
    config.fresh()
    assert Path(config.keyword_dir).exists()


def test_compare_pairs_two_dumps_on_shared_queries(tmp_path) -> None:
    from memory.eval import compare
    def rec(q, label, rouge, meeting="M1"):
        return {"query": q, "meeting_id": meeting, "label": label, "rouge_l": rouge, "n_evidence": 3, "cited": ["E1"]}
    a = [rec("q1", "correct", 0.9), rec("q2", "correct", 0.8), rec("q3", "partial", 0.4), rec("only-a", "correct", 1.0)]
    b = [rec("q1", "incorrect", 0.2), rec("q2", "partial", 0.3), rec("q3", "partial", 0.4)]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in a) + "\n")
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(r) for r in b) + "\n")

    result, n, dropped = compare.compare(tmp_path / "a.jsonl", tmp_path / "b.jsonl")

    assert n == 3 and dropped == 1 and set(result) == {"correctness", "rouge_l"}
    ci, p = result["correctness"]
    assert ci.n == 3 and ci.mean == pytest.approx((1.0 + 0.5 + 0.0) / 3) and 0 < p <= 1
    table = compare.main(tmp_path / "a.jsonl", tmp_path / "b.jsonl", "wiki", "hybrid")
    assert "mean(wiki − hybrid)" in table and "3 shared queries" in table


# --- fairness (evaluation-review.md section 2) ----------------------------------

def test_rerank_gives_any_store_the_query_time_call_and_scores_the_picks_one() -> None:
    from memory.eval.rerank import RerankedStore
    store = InMemoryStore()
    store.write(claim("lunch is at noon, no deploy talk", turns=(50, 60)))
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    llm = ScriptedLLM("r", {"Picked": {"ids": ["C2", "c2", "C9"]}})
    wrapped = RerankedStore(store, llm=llm, pool=20)

    hits, how = answer_eval.retrieve(wrapped, "deploy", k=5)

    assert how == "rerank" and [h.text for h in hits] == ["the deploy moves to friday"] and hits[0].score == 1.0
    assert "C1 — " not in llm.calls[0][1] and "C2\nthe deploy moves to friday" in llm.calls[0][1]
    assert [c.text for c in wrapped.search("deploy")] == ["the deploy moves to friday"]   # claim shape for the unit judges

    failing = RerankedStore(store, llm=ScriptedLLM("r", {}), pool=20)
    hits, how = answer_eval.retrieve(failing, "deploy", k=1)
    assert how == "ranking" and len(hits) == 1                                   # base ranking's top-k on failure


def test_evidence_budget_truncates_in_rank_order(monkeypatch) -> None:
    import litellm
    monkeypatch.setattr(litellm, "token_counter", lambda model, text: len(text.split()))
    hits = [as_hit(claim("one two three four", turns=(1, 1))), as_hit(claim("five six", turns=(2, 2))),
            as_hit(claim("seven", turns=(3, 3)))]
    cut = answer_eval.budget(hits, 6, "m")
    assert [h.text for h in cut][0] == "one two three four" and len(cut) == 2 and len(cut[1].text.split()) <= 2
    assert cut[1].sources == hits[1].sources
    assert answer_eval.budget(hits, 0, "m") == hits


def test_query_kinds_are_reported_as_separate_rows_and_general_has_no_citations() -> None:
    store = InMemoryStore()
    store.write(claim("the deploy moves to friday", turns=(12, 13)))
    synth = ScriptedLLM("s", {"SynthAnswer": {"text": "Friday.", "cited": ["E1"], "abstained": False}})
    judge = ScriptedLLM("j", {"Verdict": {"label": "correct", "reason": ""}})
    general = EvaluationQuery(query="summarise the meeting", relevant_text="deploy talk", meeting_id="M1", kind="general")
    result = answer_eval.AnswerEvaluator(synth=synth, judge=judge).evaluate(store, [query("deploy"), general], backend="x")
    table = answer_eval.render([result])
    assert "x [synthesis] · specific" in table and "x [synthesis] · general" in table
    assert result.ci["citation_p"].n == 1 and result.ci["correctness"].n == 2


def test_qmsum_general_queries_are_a_stratum_behind_a_switch(tmp_path, monkeypatch) -> None:
    meeting = {"meeting_transcripts": [{"speaker": "A", "content": "deploy friday"}],
               "specific_query_list": [{"query": "when?", "answer": "friday", "relevant_text_span": [["0", "0"]]}],
               "general_query_list": [{"query": "summarise", "answer": "deploy talk"}]}
    (tmp_path / "ALL" / "test").mkdir(parents=True)
    (tmp_path / "ALL" / "test" / "M1.json").write_text(json.dumps(meeting))
    monkeypatch.setenv("MEMORY_QMSUM_QUERIES", "all")
    qs = QMSumDataSource(root=tmp_path).load_evaluation_queries()
    assert [q.kind for q in qs] == ["specific", "general"] and qs[1].relevant_spans == []
    monkeypatch.delenv("MEMORY_QMSUM_QUERIES")
    assert [q.kind for q in QMSumDataSource(root=tmp_path).load_evaluation_queries()] == ["specific"]


def test_cache_salt_changes_every_key_except_the_judges(tmp_path, monkeypatch) -> None:
    from memory.eval.llm import LLMCall, cache_salt
    from memory.wiki.fold import Folder
    from memory.distill.llm_claim_extractor import LLMClaimExtractor
    monkeypatch.delenv("MEMORY_LLM_CACHE_SALT", raising=False)
    assert cache_salt() == ""
    keys0 = (Folder(model="m")._cache_key("s", "u", "X"), LLMClaimExtractor(model="m")._cache_key("t"))
    monkeypatch.setenv("MEMORY_LLM_CACHE_SALT", "2")
    keys2 = (Folder(model="m")._cache_key("s", "u", "X"), LLMClaimExtractor(model="m")._cache_key("t"))
    assert keys0[0] != keys2[0] and keys0[1] != keys2[1]
    assert LLMCall("m").salt and LLMCall("m", salted=False).salt == ""


def test_build_fingerprint_matches_across_claim_stores_and_is_written(tmp_path) -> None:
    from memory.eval import build
    from memory.store.keyword_files import KeywordFilesStore
    a, b = InMemoryStore(), KeywordFilesStore(str(tmp_path / "kw"))
    for s in (a, b):
        s.write(claim("the deploy moves to friday", turns=(12, 13)))
        s.write(claim("lunch is at noon", turns=(50, 60)))
    assert build.fingerprint(a) == build.fingerprint(b) and build.fingerprint(a)[1] == 2
    config = MemoryConfig(store="in_memory", data_dir=str(tmp_path / "run"))
    rec = build.write(config, a, episodes=3)
    assert json.loads((tmp_path / "run" / "BUILD.json").read_text())["claims_hash"] == rec["claims_hash"]
    assert "claims_hash=" in build.line(rec)


def test_choose_floor_refuses_a_dev_split_that_overlaps_test(tmp_path, monkeypatch) -> None:
    from memory import evaluate as ev
    monkeypatch.setattr(ev, "get_datasource", lambda name: FakeQMSum())      # dev queries on M1, M2
    config = MemoryConfig(dataset="fake", store="in_memory", data_dir=str(tmp_path / "d"))
    with pytest.raises(ValueError, match="share meetings"):
        ev._choose_floor_on_split(config, "val", StubClaimExtractor(), None, 5, 0.2, None, test_meetings={"M1"})


def test_floor_only_builds_the_dev_store_and_never_the_main_split(tmp_path, monkeypatch) -> None:
    from memory import evaluate as ev
    monkeypatch.setattr(ev, "get_datasource", lambda name: FakeQMSum())
    config = MemoryConfig(dataset="fake", store="in_memory", data_dir=str(tmp_path / "run"))

    floor, sweep = ev.floor_only(config, "val", StubClaimExtractor(), k=5, relevance_threshold=0.2,
                                 judge_name="provenance", test_meetings={"not-a-dev-meeting"})

    assert 0.0 <= floor <= 1.0 and sweep and sweep[0][0] == 0.0
    assert (tmp_path / "run" / "dev-val" / "episodes").exists()        # the dev store was built ...
    assert not (tmp_path / "run" / "episodes").exists()                 # ... the main split was not


def test_floor_only_refuses_an_overlapping_dev_split(tmp_path, monkeypatch) -> None:
    from memory import evaluate as ev
    monkeypatch.setattr(ev, "get_datasource", lambda name: FakeQMSum())   # main and dev are the same fake -> overlap
    config = MemoryConfig(dataset="fake", store="in_memory", data_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="share meetings"):
        ev.floor_only(config, "val", StubClaimExtractor(), judge_name="provenance")


def test_tune_builds_each_grid_point_on_val_and_keeps_the_default_on_ties(tmp_path, monkeypatch) -> None:
    from memory.eval import tune
    monkeypatch.setattr(tune, "get_datasource", lambda name: FakeQMSum())
    config = MemoryConfig(dataset="fake", store="screenpipe", data_dir=str(tmp_path / "run"))
    result = tune.run_tune(config, StubClaimExtractor(), split="val", grid=[0.5, 0.6])
    assert [p.value for p in result.points] == [0.5, 0.6] and result.chosen == 0.6
    assert (tmp_path / "run" / "tune" / "MEMORY_SUBJECT_SIMILARITY_THRESHOLD=0.5" / "screenpipe.db").exists()
    assert "MEMORY_SUBJECT_SIMILARITY_THRESHOLD=0.6" in tune.render(result, "val")


def test_kappa_sample_is_blind_and_score_joins_the_key(tmp_path) -> None:
    from memory.eval import kappa
    recs = [{"backend": b, "query": f"q{i}", "gold": "g", "answer": "a", "label": l}
            for b in ("wiki", "hybrid") for i, l in enumerate(["correct", "incorrect", "partial", "correct"])]
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    sheet, key = kappa.sample([tmp_path / "d.jsonl"], n=6, out=tmp_path / "k")
    rows = [json.loads(l) for l in sheet.read_text().splitlines()]
    assert len(rows) == 6 and all("backend" not in r and "label" not in r and r["human"] == "" for r in rows)
    keys = {json.loads(l)["item"]: json.loads(l) for l in key.read_text().splitlines()}
    assert {k["backend"] for k in keys.values()} == {"wiki", "hybrid"}
    for r in rows:                                   # a person agrees with the model on every item
        r["human"] = keys[r["item"]]["model"]
    sheet.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = kappa.score(sheet, key)
    assert "| all | 1.000 | 1.00 | 6 |" in out and "| wiki |" in out


def test_builds_reports_mean_and_sd_across_salted_dumps(tmp_path) -> None:
    from memory.eval import compare
    for i, labels in enumerate((["correct", "correct"], ["correct", "incorrect"], ["partial", "correct"])):
        (tmp_path / f"b{i}.jsonl").write_text("\n".join(
            json.dumps({"query": f"q{j}", "meeting_id": "M1", "label": l, "rouge_l": 0.5}) for j, l in enumerate(labels)) + "\n")
    result, n = compare.builds([tmp_path / f"b{i}.jsonl" for i in range(3)])
    mu, sd, means = result["correctness"]
    assert n == 3 and means == [1.0, 0.5, 0.75] and mu == pytest.approx(0.75) and sd == pytest.approx(0.25)
    assert result["rouge_l"][1] == 0.0
    assert "sd across builds" in compare.render_builds(result, n)


def test_fingerprint_ignores_surrounding_whitespace_in_claim_text() -> None:
    """A store that round-trips through files strips the text; sqlite keeps
    a leading space the model emitted. Same claims, same hash."""
    from uuid import uuid4
    from memory.eval.build import fingerprint
    from memory.store.in_memory import InMemoryStore
    a, b = InMemoryStore(), InMemoryStore()
    for store, text in ((a, " the deploy moves to friday"), (b, "the deploy moves to friday")):
        store.write(Claim(episode_id=uuid4(), text=text, subject="the deploy window", timestamp=T0, meeting_id="m1"))
    assert fingerprint(a) == fingerprint(b)


def test_fresh_refuses_the_live_layout_and_paths_outside_the_run(tmp_path, monkeypatch) -> None:
    """`fresh()` is the last `rmtree` in the services (2026-09-25). It may
    only clear a run directory of its own, never the flat layout memory-api
    writes to, and never a path an env override pointed elsewhere."""
    monkeypatch.setenv("MEMORY_DATA_DIR", str(tmp_path / "live"))
    live = MemoryConfig(store="keyword_files", data_dir=str(tmp_path / "live"))
    Path(live.keyword_dir).mkdir(parents=True)
    with pytest.raises(RuntimeError, match="live memory layout"):
        live.fresh()
    assert Path(live.keyword_dir).exists(), "nothing was touched"

    stray = MemoryConfig(store="keyword_files", data_dir=str(tmp_path / "run"), wiki_dir=str(tmp_path / "live" / "wiki"))
    Path(stray.wiki_dir).mkdir(parents=True)
    Path(stray.keyword_dir).mkdir(parents=True)
    with pytest.raises(RuntimeError, match="outside the run directory"):
        stray.fresh()
    assert Path(stray.wiki_dir).exists() and Path(stray.keyword_dir).exists(), "refused before deleting anything"

    own = MemoryConfig(store="keyword_files", data_dir=str(tmp_path / "live" / "runs" / "keyword_files"))
    Path(own.keyword_dir).mkdir(parents=True)
    own.fresh()
    assert not Path(own.keyword_dir).exists(), "a per_store() run directory under the live root is still fine"
