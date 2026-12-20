"""`python -m memory.eval kappa` -- is the model judge trustworthy?

`sample` draws items from one or more `answer --dump` files, stratified
by backend × model label so every cell is represented, shuffles them,
and writes two files: the **sheet** (item id, question, reference
answer, answer to grade, an empty `"human"` field) with the backend and
the model's label stripped out -- the person grades blind -- and the
**key** (item id → backend, model label). `score` joins a filled sheet
with its key and reports Cohen's κ overall and per backend, plus the
confusion counts. Below ~0.6 the judge cannot carry the headline;
report the human labels instead on that sample.

    python -m memory.eval kappa sample .local/answers-*.jsonl --n 60 --out .local/kappa
    # grade .local/kappa/sheet.jsonl by hand: "human": correct|partial|incorrect|abstained
    python -m memory.eval kappa score .local/kappa/sheet.jsonl .local/kappa/key.jsonl
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .answer_eval import SCORE, agreement

LABELS = tuple(SCORE)


def sample(dumps: list[Path], n: int, out: Path, seed: int = 0) -> tuple[Path, Path]:
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in dumps:
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                cells[(rec["backend"], rec["label"])].append(rec)
    if not cells:
        raise ValueError("no records in the dumps")
    for items in cells.values():
        rng.shuffle(items)
    # round-robin over cells until n items: every backend × label cell
    # gets a turn, small cells run out and the rest fill up.
    picked: list[dict] = []
    keys = sorted(cells)
    while len(picked) < n and any(cells[k] for k in keys):
        for key in keys:
            if cells[key] and len(picked) < n:
                picked.append(cells[key].pop())
    rng.shuffle(picked)
    out.mkdir(parents=True, exist_ok=True)
    sheet, key_file = out / "sheet.jsonl", out / "key.jsonl"
    with sheet.open("w") as s, key_file.open("w") as k:
        for i, rec in enumerate(picked, start=1):
            item = f"item-{i:03d}"
            s.write(json.dumps({"item": item, "question": rec["query"], "reference": rec["gold"],
                                "answer": rec["answer"], "human": ""}, ensure_ascii=False) + "\n")
            k.write(json.dumps({"item": item, "backend": rec["backend"], "model": rec["label"]}) + "\n")
    return sheet, key_file


def score(sheet: Path, key: Path) -> str:
    human = {r["item"]: r for r in map(json.loads, filter(str.strip, sheet.read_text().splitlines()))}
    model = {r["item"]: r for r in map(json.loads, filter(str.strip, key.read_text().splitlines()))}
    pairs = [(model[i]["model"], human[i]["human"].strip().lower(), model[i]["backend"])
             for i in model if i in human and human[i]["human"].strip()]
    if not pairs:
        raise ValueError("no graded items (fill the sheet's \"human\" field)")
    bad = sorted({h for _, h, _ in pairs if h not in LABELS})
    if bad:
        raise ValueError(f"unknown human labels {bad}; use {LABELS}")
    rows = [f"| scope | κ | agreement | n |", "|---|---|---|---|"]
    rows.append(f"| all | {agreement([m for m, _, _ in pairs], [h for _, h, _ in pairs]):.3f} | "
                f"{sum(m == h for m, h, _ in pairs) / len(pairs):.2f} | {len(pairs)} |")
    for backend in sorted({b for _, _, b in pairs}):
        sub = [(m, h) for m, h, b in pairs if b == backend]
        rows.append(f"| {backend} | {agreement([m for m, _ in sub], [h for _, h in sub]):.3f} | "
                    f"{sum(m == h for m, h in sub) / len(sub):.2f} | {len(sub)} |")
    confusion = Counter((m, h) for m, h, _ in pairs)
    rows.append("\nmodel → human: " + ", ".join(f"{m}→{h}: {c}" for (m, h), c in sorted(confusion.items()) if m != h) or "no disagreements")
    return "\n".join(rows) + "\n"
