"""`python -m memory.eval compare A.jsonl B.jsonl` -- the paired test
between two backends' per-query dumps.

Two runs over the same queries are not two independent samples: a
question that is hard is hard for both. So the difference is measured
per query, on the rows the two dumps share (matched by `query` and, when
present, `meeting_id`), and reported as

    mean(A - B) with a paired bootstrap CI   (stats.paired_bootstrap_diff)
    exact two-sided sign test p-value        (stats.sign_test)

for every numeric column both dumps carry (answer dumps: correctness
from `label`, rouge_l, citation_p, citation_r; unit dumps:
precision_at_k, precision_at_1, hit, rr, empty). Rows that one run
dropped (a failed synthesis or judge) are excluded from both, and the
count is printed, so a run that lost queries cannot look better for it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .answer_eval import SCORE
from .stats import Interval, paired_bootstrap_diff, sign_test

_SKIP = {"n_evidence"}


def _rows(path: Path) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "label" in rec and "correctness" not in rec:
            rec["correctness"] = SCORE.get(rec["label"], 0.0)
        out[(rec.get("query"), rec.get("meeting_id"))] = rec
    return out


def _metrics(a: dict, b: dict) -> list[str]:
    def numeric(rec: dict) -> set[str]:
        return {k for k, v in rec.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in _SKIP}
    def flags(rec: dict) -> set[str]:
        return {k for k, v in rec.items() if isinstance(v, bool)}
    common = (numeric(a) | flags(a)) & (numeric(b) | flags(b))
    order = ["correctness", "precision_at_1", "precision_at_k", "hit", "rr", "empty", "rouge_l", "citation_p", "citation_r"]
    return [m for m in order if m in common] + sorted(common - set(order))


def compare(path_a: Path, path_b: Path) -> tuple[dict[str, tuple[Interval, float]], int, int]:
    """{metric: (CI of mean(A-B), sign-test p)}, rows compared, rows dropped."""
    a, b = _rows(path_a), _rows(path_b)
    keys = [k for k in a if k in b]
    dropped = len(set(a) ^ set(b))
    if not keys:
        raise ValueError("the two dumps share no queries")
    sample_a, sample_b = a[keys[0]], b[keys[0]]
    out: dict[str, tuple[Interval, float]] = {}
    for metric in _metrics(sample_a, sample_b):
        xs = [float(a[k][metric]) for k in keys if a[k].get(metric) is not None and b[k].get(metric) is not None]
        ys = [float(b[k][metric]) for k in keys if a[k].get(metric) is not None and b[k].get(metric) is not None]
        if xs:
            out[metric] = (paired_bootstrap_diff(xs, ys), sign_test(xs, ys))
    return out, len(keys), dropped


def render(result: dict[str, tuple[Interval, float]], n: int, dropped: int, label_a: str, label_b: str) -> str:
    rows = [f"| metric | mean({label_a} − {label_b}) [95% CI] | sign-test p | n |", "|---|---|---|---|"]
    for metric, (ci, p) in result.items():
        rows.append(f"| {metric} | {ci.mean:+.3f} [{ci.low:+.3f}, {ci.high:+.3f}] | {p:.3f} | {ci.n} |")
    rows.append(f"\n{n} shared queries compared; {dropped} present in only one dump were excluded.")
    return "\n".join(rows) + "\n"


def main(path_a: Path, path_b: Path, label_a: Optional[str] = None, label_b: Optional[str] = None) -> str:
    result, n, dropped = compare(path_a, path_b)
    return render(result, n, dropped, label_a or path_a.stem, label_b or path_b.stem)


# --- independent builds -------------------------------------------------------

def builds(paths: list[Path]) -> tuple[dict[str, tuple[float, float, list[float]]], int]:
    """Per metric: mean over builds, sd over builds, and each build's
    mean -- `MEMORY_LLM_CACHE_SALT=1,2,3` dumps of the same backend. The
    within-build CI says how sure one build is; the sd across builds
    says how much the model's temperature moves the number, which the
    cache otherwise hides (`--repeat` re-reads the cache and measures
    nothing)."""
    import math
    runs = [_rows(p) for p in paths]
    if len(runs) < 2:
        raise ValueError("builds needs two or more dumps")
    sample = next(iter(runs[0].values()))
    out: dict[str, tuple[float, float, list[float]]] = {}
    for metric in _metrics(sample, sample):
        means = []
        for run in runs:
            xs = [float(r[metric]) for r in run.values() if r.get(metric) is not None]
            means.append(sum(xs) / len(xs) if xs else 0.0)
        mu = sum(means) / len(means)
        sd = math.sqrt(sum((m - mu) ** 2 for m in means) / (len(means) - 1))
        out[metric] = (mu, sd, means)
    return out, len(runs)


def render_builds(result: dict[str, tuple[float, float, list[float]]], n: int) -> str:
    rows = [f"| metric | mean over {n} builds | sd across builds | per build |", "|---|---|---|---|"]
    for metric, (mu, sd, means) in result.items():
        rows.append(f"| {metric} | {mu:.3f} | {sd:.3f} | {' / '.join(f'{m:.3f}' for m in means)} |")
    return "\n".join(rows) + "\n"
