"""`python -m memory.eval <command>` -- the evaluation plan's runs.

    unit          the unit-level harness (same as `python -m memory.evaluate`)
    snapshot      write ARTEFACTS.md for this store's run directory (--copy keeps the files)
    answer        answer-level evaluation on MEMORY_DATASET's queries
                  --mode synthesis|card   representation test vs the deployed card (top-1, no model)
                  --shape question|situation   QMSum's question, or the 280-char transcript tail
                  --chars 280 --no-distil      window size; skip the QueryBuilder distillation call
                  --native                     the wiki's own answer() (its prompt on top of its selection)
                  --keywords-only              the wiki's no-model fallback (a baseline, not the deployed path)
                  --floor F --ignore-status    similarity floor; status-blind ablation
                  --partition domain           one store per QMSum domain ("one database per user")
                  --dump PATH                  every record as JSONL for hand-labelling
    holdout       leave-one-meeting-out no-result accuracy
    supersession  AMI series latest-state / history (--template writes the label skeleton)
    action        AMI series request -> slots, with memory vs blank (--template writes the skeleton)
    compare       paired test between two per-query dumps (answer --dump / unit --dump)
    builds        mean and sd over independent builds (dumps made under different MEMORY_LLM_CACHE_SALT)
    tune          choose each backend's one knob on the val split (provenance P@1); prints the .env line
    kappa         sample a blind grading sheet from dumps / score a filled sheet (judge agreement)
                  --rerank (answer, holdout, unit) gives any store the wiki's query-time model call
                  --evidence-tokens N (answer --mode synthesis) matches the evidence budget across backends

Every command reads MEMORY_STORE / MEMORY_DATASET / MEMORY_SEGMENTER and
the model settings from the environment, like `memory.evaluate`, writes
under data/memory/runs/<store>/, and prints a markdown table row plus
the run's calls, tokens, USD and seconds.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

from memory.config import MemoryConfig
from memory.datasource import get_datasource
from memory.datasource.evaluation import EvaluationDataSource
from memory.datasource.qmsum import QMSumDataSource
from memory.distill import PassthroughRoleBinder
from memory.episode_store import FileEpisodeStore
from memory.evaluate import _default_claim_extractor
from memory.pipeline import distill_episode
from memory.segmenter import get_segmenter
from memory.store import get_store

from . import action_eval, answer_eval, build, compare, holdout, kappa, query_shape, snapshot, supersession, tune
from .rerank import maybe_rerank

QMSUM_DOMAINS = ("Academic", "Product", "Committee")


def _build_store(config: MemoryConfig, claim_extractor, datasource=None):
    datasource = datasource or get_datasource(config.dataset)
    if not isinstance(datasource, EvaluationDataSource):
        raise SystemExit(f"MEMORY_DATASET={config.dataset!r} has no evaluation queries")
    rows = datasource.load()
    episodes = get_segmenter(config.segmenter).segment(rows)
    store = get_store(config.store, config.fresh())
    episode_store = FileEpisodeStore(config.episodes_dir)
    for episode in episodes:
        distill_episode(episode, claim_extractor, PassthroughRoleBinder(), store, episode_store)
    print(build.line(build.write(config, store, len(episodes))))
    return datasource, store


def _queries_for(datasource, args):
    if args.shape == "question":
        return datasource.load_evaluation_queries(), "question"
    raw = datasource.load_situation_queries(window_turns=max(20, args.chars // 5))
    distiller = None if args.no_distil else query_shape.Distiller()
    shaped = query_shape.shape(raw, distiller, chars=args.chars)
    used = {s.used for s in shaped}
    label = "situation-" + ("+".join(sorted(used)) if used else "none")
    return [s.as_query() for s in shaped], label


def _partitions(config: MemoryConfig, args):
    """(config, datasource, name) per partition. `domain` = one store per
    QMSum domain, the closest a public corpus gets to architecture.md
    section 6's one database per user."""
    if getattr(args, "partition", None) != "domain":
        yield config, None, "pooled"
        return
    if config.dataset != "qmsum":
        raise SystemExit("--partition domain needs MEMORY_DATASET=qmsum")
    for domain in QMSUM_DOMAINS:
        sub = replace(config, data_dir=f"{config.data_dir}/{domain}",
                      keyword_dir="", vector_db_path="", wiki_dir="", screenpipe_db_path="", episodes_dir="")
        sub.__post_init__()
        yield sub, QMSumDataSource(domain=domain), domain


def main(argv=None) -> None:
    logging.basicConfig(level=os.environ.get("MEMORY_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="memory.eval")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("unit", help="unit-level harness (delegates to memory.evaluate)")

    snap = sub.add_parser("snapshot", help="capture what this store put on disk")
    snap.add_argument("--out", type=Path, default=None)
    snap.add_argument("--copy", action="store_true")

    a = sub.add_parser("answer", help="answer-level evaluation")
    a.add_argument("--k", type=int, default=int(os.environ.get("MEMORY_EVAL_K", "5")))
    a.add_argument("--mode", choices=["synthesis", "card"], default="synthesis")
    a.add_argument("--shape", choices=["question", "situation"], default="question")
    a.add_argument("--chars", type=int, default=query_shape.RECALL_WINDOW_CHARS)
    a.add_argument("--no-distil", action="store_true")
    a.add_argument("--native", action="store_true")
    a.add_argument("--keywords-only", action="store_true", help="the wiki's keyword fallback instead of index-first selection")
    a.add_argument("--floor", type=float, default=float(os.environ.get("MEMORY_EVAL_FLOOR", "0")))
    a.add_argument("--ignore-status", action="store_true")
    a.add_argument("--partition", choices=["pooled", "domain"], default="pooled")
    a.add_argument("--dump", type=Path, default=None)
    a.add_argument("--rerank", action="store_true", help="the wiki's query-time model call, for any store (memory/eval/rerank.py)")
    a.add_argument("--evidence-tokens", type=int, default=int(os.environ.get("MEMORY_EVAL_EVIDENCE_TOKENS", "0")),
                   help="cut every backend's evidence to this many tokens before synthesis (0 = k-matched only)")

    h = sub.add_parser("holdout", help="leave-one-meeting-out no-result accuracy")
    h.add_argument("--k", type=int, default=int(os.environ.get("MEMORY_EVAL_K", "5")))
    h.add_argument("--mode", choices=["synthesis", "card"], default="synthesis")
    h.add_argument("--floor", type=float, default=float(os.environ.get("MEMORY_EVAL_FLOOR", "0")))
    h.add_argument("--sample", type=int, default=None)
    h.add_argument("--native", action="store_true")
    h.add_argument("--rerank", action="store_true")

    s = sub.add_parser("supersession", help="AMI series latest-state / history")
    s.add_argument("--labels", type=Path, default=supersession.DEFAULT_LABELS)
    s.add_argument("--template", action="store_true")
    s.add_argument("--series", type=str, default="IS1000,ES2002,TS3003")
    s.add_argument("--k", type=int, default=int(os.environ.get("MEMORY_EVAL_K", "5")))
    s.add_argument("--mode", choices=["synthesis", "card"], default="synthesis")
    s.add_argument("--ignore-status", action="store_true")

    ac = sub.add_parser("action", help="AMI series: request -> slots, with memory vs blank")
    ac.add_argument("--labels", type=Path, default=action_eval.DEFAULT_LABELS)
    ac.add_argument("--template", action="store_true")
    ac.add_argument("--series", type=str, default="IS1000,ES2002,TS3003")
    ac.add_argument("--k", type=int, default=int(os.environ.get("MEMORY_EVAL_K", "5")))
    ac.add_argument("--floor", type=float, default=float(os.environ.get("MEMORY_EVAL_FLOOR", "0")))

    b = sub.add_parser("builds", help="mean / sd over independent builds' dumps")
    b.add_argument("dumps", type=Path, nargs="+")

    t = sub.add_parser("tune", help="choose this backend's knob on the val split")
    t.add_argument("--split", type=str, default="val")
    t.add_argument("--k", type=int, default=int(os.environ.get("MEMORY_EVAL_K", "5")))
    t.add_argument("--grid", type=str, default=None, help="comma-separated values overriding the default grid")

    kp = sub.add_parser("kappa", help="judge agreement: blind sample sheet / score")
    kp.add_argument("what", choices=["sample", "score"])
    kp.add_argument("files", type=Path, nargs="+", help="sample: dumps; score: sheet.jsonl key.jsonl")
    kp.add_argument("--n", type=int, default=60)
    kp.add_argument("--out", type=Path, default=Path(".local/kappa"))

    cp = sub.add_parser("compare", help="paired bootstrap + sign test between two per-query dumps")
    cp.add_argument("a", type=Path)
    cp.add_argument("b", type=Path)
    cp.add_argument("--labels", type=str, default=None, help="A,B names for the table")

    args = parser.parse_args(argv)
    if args.command == "compare":
        names = (args.labels or "").split(",")
        print(compare.main(args.a, args.b, *(names if len(names) == 2 else ())))
        return
    if args.command == "builds":
        print(compare.render_builds(*compare.builds(args.dumps)))
        return
    if args.command == "kappa":
        if args.what == "sample":
            sheet, key = kappa.sample(args.files, args.n, args.out)
            print(f"grade {sheet} (fill \"human\"); key in {key}")
        else:
            print(kappa.score(args.files[0], args.files[1]))
        return

    config = MemoryConfig.from_env().per_store()
    logging.getLogger(__name__).info("run directory: %s", config.data_dir)

    if args.command == "snapshot":
        out = args.out or Path("../../docs/experiments/memory/artefacts") / config.store
        cache = os.environ.get("MEMORY_LLM_CACHE_DIR")
        target = snapshot.snapshot(Path(config.data_dir), out, config.store, copy=args.copy,
                                   cache_dir=Path(cache) if cache else None)
        print(f"wrote {target}")
        return

    if args.command == "unit":
        from memory.evaluate import main as unit_main
        sys.argv = [sys.argv[0]]
        unit_main()
        return

    series = [x.strip() for x in getattr(args, "series", "").split(",") if x.strip()]
    if args.command == "supersession" and args.template:
        supersession.template(series, args.labels)
        print(f"wrote {args.labels}")
        return
    if args.command == "action" and args.template:
        action_eval.template(series, args.labels)
        print(f"wrote {args.labels}")
        return

    claim_extractor = _default_claim_extractor()

    if args.command == "tune":
        grid = [type(tune.GRIDS[config.store][2][0])(v) for v in args.grid.split(",")] if args.grid else None
        print(tune.render(tune.run_tune(config, claim_extractor, split=args.split, k=args.k, grid=grid), args.split))
        return

    if args.command == "action":
        evaluator = action_eval.ActionEvaluator(k=args.k, floor=args.floor)
        result = action_eval.run_action_eval(config, evaluator, claim_extractor, action_eval.load_labels(args.labels))
        print(action_eval.render([result]))
        return

    evaluator = answer_eval.AnswerEvaluator(
        k=args.k, mode=args.mode,
        floor=getattr(args, "floor", 0.0),
        ignore_status=getattr(args, "ignore_status", False),
        keywords_only=getattr(args, "keywords_only", False),
        evidence_tokens=getattr(args, "evidence_tokens", 0),
    )

    if args.command == "answer":
        results = []
        for part_config, datasource, name in _partitions(config, args):
            datasource, store = _build_store(part_config, claim_extractor, datasource)
            store = maybe_rerank(store, args.rerank)
            queries, shape_label = _queries_for(datasource, args)
            backend = f"{config.store}{'+rerank' if args.rerank else ''}/{shape_label}" + (f"/{name}" if name != "pooled" else "")
            results.append(evaluator.evaluate(store, queries, backend=backend, native=args.native))
        if len(results) > 1:
            combined = answer_eval.AnswerEvalResult(backend=f"{config.store}/{results[0].backend.split('/')[1]}/all-domains",
                                                    records=[r for res in results for r in res.records])
            for res in results:
                for key, value in res.cost.items():
                    combined.cost[key] = combined.cost.get(key, 0) + value
            results.append(combined.summarise())
        if args.dump:
            answer_eval.dump(results[-1], args.dump)
        print(answer_eval.render(results))
        print(f"synth_failures={sum(r.synth_failures for r in results)} judge_failures={sum(r.judge_failures for r in results)} "
              f"synth_model={evaluator.synth.model} judge_model={evaluator.judge.model} mode={args.mode}")
    elif args.command == "holdout":
        result = holdout.run_holdout(config, evaluator, claim_extractor, sample=args.sample, native=args.native,
                                     rerank=args.rerank)
        print(holdout.render(result))
    elif args.command == "supersession":
        labels = supersession.load_labels(args.labels)
        result = supersession.run_supersession(config, evaluator, claim_extractor, labels, k=args.k)
        print(supersession.render([result]))


if __name__ == "__main__":
    main()
