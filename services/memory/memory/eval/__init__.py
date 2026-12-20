"""architecture.md section 12, made comparable across four backends.

`memory/evaluate.py` is the original unit-level harness and stays the
entry point for Precision@k / hit-rate / MRR. This package holds what a
*true* comparison needed on top of it -- see
docs/experiments/memory/evaluation-audit.md for the problems, and
evaluation-plan.md for the phases each module implements:

    hits.py          a retrieved unit with ALL its provenance (phase 1)
    judges.py        lexical · IDF-weighted lexical · provenance-over-sources
    stats.py         paired bootstrap CIs and a paired sign test
    meter.py         calls, tokens, USD and seconds per run
    llm.py           one cached model call for synthesis and judging
    answer_eval.py   answer-level evaluation, the headline (phase 2)
    holdout.py       leave-one-meeting-out no-result accuracy (phase 3)
    supersession.py  AMI series: latest state and reachable history (phase 4)
    __main__.py      `python -m memory.eval <unit|answer|holdout|supersession>`
"""
