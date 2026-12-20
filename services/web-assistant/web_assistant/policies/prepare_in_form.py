"""The **Prepare when the form is entered** preparation policy (scenario W-Q1
of web_validation/SCENARIOS-v2.md): one *preparation policy* of the
architectural model, the extension point that decides when unasked assistance
is prepared (the architectural model figure of the paper;
docs/architecture/services/web-assistant.md; the core's
`pipeline/preparation.py`).

A page with an empty required field is a cue, and without this policy a draft
for its form is prepared as soon as the page is seen. With it the draft is
prepared only once the person has put the cursor in a field of the form: the
host script reports `form_focus` (`POST /initiative/signals`). Most pages with
a form are left without filling it, and each draft costs a model call.

It can only defer, like every preparation policy: what the person asks for (a
press, typed words) is prepared at once, and the core never asks about it.

Imports from the core only `assistant.extension_api`, like every extension.
"""

from __future__ import annotations

from assistant.extension_api import PreparationContext, PreparationDecision


class PrepareInForm:
    name = "prepare_in_form"

    def decide(self, ctx: PreparationContext) -> PreparationDecision:
        if ctx.signals.get("form_focus") is True:
            return PreparationDecision.passes()
        return PreparationDecision.skip("the person has not entered the form")


def register(api) -> None:
    api.register_preparation_policy(PrepareInForm())
