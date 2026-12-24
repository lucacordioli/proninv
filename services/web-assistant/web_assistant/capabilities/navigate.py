"""The **Navigate** capability (scenario W-C3 of
services/web-assistant/web_validation/SCENARIOS.md): an *assistance capability* of
the architectural model (the architectural model figure of the paper, extension point
"assistance capabilities"), where ProNInv has the *Mail · Calendar · Messaging*
boxes (architecture.md section 9).

A draft is a route: the links to follow, in order, each one a link that a
visited page shows. After approval the host script follows them one page at a
time and asks before every step whether what the route rests on still stands
(`POST /execution/step`, `web_assistant/app.py`): an action of several steps
outlives the moment it was approved in.

Imports from the core only `assistant.extension_api`, like every extension.
"""

from __future__ import annotations

from typing import Any, Type

from pydantic import BaseModel, Field

from assistant.extension_api import CapabilityMeta


class RouteStep(BaseModel):
    """One link to follow."""

    label: str = Field(description="The link's own words ('Lisbon').")
    url: str = Field(description="Where it leads, a path of the site ('/trip/lisbon').")


class Route(BaseModel):
    """The Route component's props."""

    title: str = Field(description="Where the route ends, a few words ('Booking form: Lisbon').")
    steps: list[RouteStep] = Field(default_factory=list, description="The links to follow, in order; only links a visited page shows.")


class NavigateSkill:
    name = "navigate"
    component = "Route"
    description = "Go to a page of the site through the links that lead there, to be reviewed before the first link is followed."
    meta = CapabilityMeta(
        noun="a route",
        reader_gloss="going to a page of the site",
        proactive_gloss="the way to a page of the site",
        verbs=("take me to", "navigate to"),
        cues=("take me to", "navigate to"),
        fill_fields="A route: title, and one step per link to follow.",
        fill_every="A route: a title that says where it ends, and one step for each link to follow, in order, with the link's own words and its path; only links the pages show.",
        placeholders={"title": "(route)"},
        when_empty={"steps": "one step for each link to follow, in order"},
        line_fields=("title",),
        confirm_label="Go",
        head_fields=("title", "steps"),
        # v2: a route follows links inside the site and submits nothing, so an
        # authorization policy may approve it after a veto window. A filled
        # form keeps the default: only the person (capabilities/fill_form.py).
        authority="policy",
        labels={"steps.label": "Link", "steps.url": "Leads to"},
        content_keys=("title",),
    )

    @property
    def schema(self) -> Type[BaseModel]:
        return Route

    def ground(self, content: BaseModel, evidence: list[dict[str, Any]]) -> tuple[BaseModel, list[str], list[str]]:
        """The route cut at the first step no visited page shows a link for:
        (the route, the steps dropped, the regions its links were read in)."""
        assert isinstance(content, Route)
        kept: list[RouteStep] = []
        cited: list[str] = []
        for step in content.steps:
            source = next((e["id"] for e in evidence if step.url in e.get("links", ())), None)
            if source is None:
                break
            kept.append(step)
            cited += [source] if source not in cited else []
        dropped = [s.url for s in content.steps[len(kept):]]
        return content.model_copy(update={"steps": kept}), dropped, cited

    def execute(self, content: BaseModel) -> str:
        raise NotImplementedError("A route is followed in the page, by the host script, after approval.")


def register(api) -> None:
    api.register_capability(NavigateSkill())
