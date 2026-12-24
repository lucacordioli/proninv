#!/usr/bin/env python3
"""What the model calls cost, from the ledger both services write:
tokens per model, day and call, priced with the table below. Read, not
estimated -- and since 2026-09-23 each row also carries the provider's
own `usd` and the `cached_tokens` it served from its prefix cache, so
the `hit%` column says whether the caching is actually working.

  python3 scripts/cost.py                                   # by day and model
  python3 scripts/cost.py --since 2026-09-17 --by what      # per call type
  python3 scripts/cost.py --ledger "~/Library/Application Support/proninv/cache/llm/ledger.jsonl"
"""
import argparse, json, collections, pathlib

# $ per million tokens: input, output, cached input (a tenth of input on
# Azure). Reasoning tokens are billed as output.
PRICES = {
    "gpt-5-nano": (0.05, 0.40, 0.005), "gpt-5-mini": (0.25, 2.00, 0.025), "gpt-5": (1.25, 10.00, 0.125),
    "gpt-4.1": (2.00, 8.00, 0.50), "gpt-4.1-mini": (0.40, 1.60, 0.10), "gpt-4.1-nano": (0.10, 0.40, 0.025),
    "gpt-4o-mini": (0.15, 0.60, 0.075), "gemini-2.5-flash": (0.30, 2.50, 0.075),
}

def price(model):
    name = model.rsplit("/", 1)[-1].lower()
    for k, v in PRICES.items():
        if name.startswith(k):
            return v
    return (0.0, 0.0, 0.0)

def cost_of(row):
    """What one call cost. The provider's own figure when the ledger has
    it (it already prices the cached slice at the cheaper rate), else the
    table: fresh input, cached input, and output."""
    if row.get("usd"):
        return float(row["usd"])
    pi, po, pc = price(row["model"])
    cached = row.get("cached_tokens", 0) or 0
    fresh = max(0, (row.get("prompt_tokens", 0) or 0) - cached)
    out = row.get("completion_tokens", 0) or 0
    reasoning = row.get("reasoning_tokens", 0) or 0
    if reasoning and reasoning > out:
        out += reasoning
    return fresh * pi / 1e6 + cached * pc / 1e6 + out * po / 1e6

ap = argparse.ArgumentParser()
ap.add_argument("--ledger", default="services/memory/.local/cache/ledger.jsonl")
ap.add_argument("--since", default="")
ap.add_argument("--by", default="who", choices=["who", "what"], help="group by service or by call type")
a = ap.parse_args()
path = pathlib.Path(a.ledger).expanduser()
rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
rows = [r for r in rows if r["at"][:10] >= a.since]
by = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0.0])
for r in rows:
    k = (r["at"][:10], r["model"], r.get(a.by, "?"))
    v = by[k]
    v[0] += 1
    if r.get("cache") == "disk":
        # served from our own disk cache: no call was made at all
        v[1] += 1
        continue
    v[2] += r.get("prompt_tokens", 0) or 0
    v[3] += r.get("cached_tokens", 0) or 0
    v[4] += r.get("completion_tokens", 0) or 0
    v[5] += cost_of(r)
total = 0.0
print(f"{'day':<11}{'model':<20}{a.by:<15}{'calls':>6}{'disk':>6}{'in':>10}{'cached':>9}{'hit%':>6}{'out':>8}{'$':>9}")
for (day, model, who), (n, disk, pi, cached, po, usd) in sorted(by.items()):
    total += usd
    hit = f"{100 * cached / pi:.0f}" if pi else "—"
    print(f"{day:<11}{model.rsplit('/',1)[-1]:<20}{str(who):<15}{n:>6}{disk:>6}{pi:>10}{cached:>9}{hit:>6}{po:>8}{usd:>9.3f}")
print(f"{'total':<58}{total:>9.3f}  (hit% = prompt tokens served from the provider's cache)")
