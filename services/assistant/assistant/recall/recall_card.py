"""The **Recall card** box -- "one item".

architecture.md section 8: "Surface a short text card, limited to the
recalled fact, its source, and an optional proposed action. It expires on
its own rather than lingering past the moment."

`form` comes from the Form selector; `source_claim_ids` is what makes the
card inspectable, which section 9 requires for proposals and which costs
nothing to give a card too.
"""

from __future__ import annotations

from typing import Literal

from ..models import Surfaceable

RecallForm = Literal["value", "task", "frame"]


class RecallCard(Surfaceable):
    kind: Literal["recall_card"] = "recall_card"
    form: RecallForm
    text: str
    source_summary: str = ""
