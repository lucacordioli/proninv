"""Pre-flight cost estimate for a real `LLMClaimExtractor` run -- or,
for `MEMORY_STORE=karpathy_llm_wiki`, for the wiki's own ingest calls
(`estimate_wiki_cost`), which replace claim extraction entirely on that
backend
(part of the claim-extractor robustness work -- see
`.local/memory-status-report.md`'s DISTIL section for the full
reasoning). Uses `litellm`'s own token counter and pricing table
(`litellm.get_model_info`), not hand-rolled numbers -- if litellm's
pricing data is wrong, so is this, but it's never guessing independently
of what `LLMClaimExtractor` itself will actually be billed for.

Accounts for chunking (`distill/llm_claim_extractor.chunk_text`): a long
episode costs *multiple* calls, each paying the system-prompt token
cost again, not one call over more tokens. Reuses the exact same
chunking decision `LLMClaimExtractor.extract()` makes, so this estimate
reflects the real number of calls a run would actually make, not an
approximation of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import litellm

from .distill.llm_claim_extractor import (
    DEFAULT_MODEL,
    SYSTEM_PROMPT,
    _chunk_budget_tokens,
    chunk_text,
)
from .models import Episode
from .wiki import conventions as wiki_conventions
from .wiki.fold import REWRITE_PROMPT, ROUTE_PROMPT, SUMMARY_PROMPT

# Deliberately rough: real output size varies with how many claims an
# episode yields, which we can't know without actually calling the
# model. Only ever used for a pre-flight estimate, never for billing.
ESTIMATED_OUTPUT_TOKENS_PER_CALL = 300


@dataclass
class CostEstimate:
    model: str
    num_episodes: int
    num_calls: int  # > num_episodes once any episode needed chunking
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float


def _pricing(model: str) -> tuple[float, float]:
    try:
        info = litellm.get_model_info(model)
        return info.get("input_cost_per_token") or 0.0, info.get("output_cost_per_token") or 0.0
    except Exception:
        # Unknown to litellm (e.g. a local/unlisted model) -- zero cost
        # is the honest answer here (we have no real pricing data), not
        # a crash over a pre-flight nicety.
        return 0.0, 0.0


def estimate_cost(episodes: list[Episode], model: str = DEFAULT_MODEL) -> CostEstimate:
    input_cost_per_token, output_cost_per_token = _pricing(model)
    budget = _chunk_budget_tokens(model)
    system_prompt_tokens = litellm.token_counter(model=model, text=SYSTEM_PROMPT)

    num_calls = 0
    input_tokens = 0
    for episode in episodes:
        for chunk in chunk_text(episode.text, model, budget):
            num_calls += 1
            input_tokens += system_prompt_tokens + litellm.token_counter(model=model, text=chunk)

    output_tokens = num_calls * ESTIMATED_OUTPUT_TOKENS_PER_CALL

    return CostEstimate(
        model=model,
        num_episodes=len(episodes),
        num_calls=num_calls,
        estimated_input_tokens=input_tokens,
        estimated_output_tokens=output_tokens,
        estimated_cost_usd=input_tokens * input_cost_per_token + output_tokens * output_cost_per_token,
    )


# --- karpathy_llm_wiki ---------------------------------------------------
#
# The wiki makes 4 + P calls per episode (summary, route, one rewrite
# per routed page, then overview and synthesis). Chunking exists on the
# wiki path too, but is ignored here -- it only ever adds calls. P is the model's
# own decision and the index grows with every ingest, so this is rougher
# than the extractor's estimate -- both assumptions are named here, not
# buried.

ESTIMATED_PAGES_PER_INGEST = 3          # P: routed pages per episode
ESTIMATED_PAGE_BODY_TOKENS = 150        # a rewritten page's current body
ESTIMATED_INDEX_TOKENS_PER_PAGE = 10    # one "- subject (kind)" line
ESTIMATED_NEW_PAGES_PER_INGEST = 1.0    # how fast the index grows
ESTIMATED_WIKI_OUTPUT_TOKENS_PER_CALL = 200


@dataclass
class WikiCostEstimate:
    model: str
    num_episodes: int
    num_calls: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    pages_per_ingest: int


def estimate_wiki_cost(
    episodes: list[Episode],
    model: str = DEFAULT_MODEL,
    pages_per_ingest: int = ESTIMATED_PAGES_PER_INGEST,
) -> WikiCostEstimate:
    input_cost_per_token, output_cost_per_token = _pricing(model)
    count = lambda text: litellm.token_counter(model=model, text=text)  # noqa: E731

    conventions_tokens = count(wiki_conventions.DEFAULT_CONVENTIONS)
    summary_prompt = count(SUMMARY_PROMPT) + conventions_tokens
    route_prompt = count(ROUTE_PROMPT) + conventions_tokens
    rewrite_prompt = count(REWRITE_PROMPT) + conventions_tokens + ESTIMATED_PAGE_BODY_TOKENS

    num_calls = 0
    input_tokens = 0
    for i, episode in enumerate(episodes):
        text = count(episode.text)
        index_tokens = int(i * ESTIMATED_NEW_PAGES_PER_INGEST * ESTIMATED_INDEX_TOKENS_PER_PAGE)
        input_tokens += summary_prompt + text
        input_tokens += route_prompt + index_tokens + text
        input_tokens += pages_per_ingest * (rewrite_prompt + text)
        # overview + synthesis, rewritten after every ingest from the index
        # and the source summary (not the raw text)
        input_tokens += 2 * (rewrite_prompt + index_tokens + ESTIMATED_WIKI_OUTPUT_TOKENS_PER_CALL)
        num_calls += 4 + pages_per_ingest

    output_tokens = num_calls * ESTIMATED_WIKI_OUTPUT_TOKENS_PER_CALL
    return WikiCostEstimate(
        model=model,
        num_episodes=len(episodes),
        num_calls=num_calls,
        estimated_input_tokens=input_tokens,
        estimated_output_tokens=output_tokens,
        estimated_cost_usd=input_tokens * input_cost_per_token + output_tokens * output_cost_per_token,
        pages_per_ingest=pages_per_ingest,
    )
