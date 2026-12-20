"""The **capability contract**: one suite, run on every capability in the
registry the app builds (the *Mail · Calendar · Messaging* boxes of the action
diagram and whatever `ASSISTANT_EXTENSIONS` loads; `action/skills/base.py`,
architecture.md section 9).

The pattern of `services/memory/tests/test_store_contract.py`: every
implementation passes the same assertions unmodified, and a new capability
gets no assertion of its own here. Part of the frozen core: an extension does
not edit the suite it has to pass.

    # the built-in capabilities
    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest tests/contracts -q
    # with an extension
    COMPOSE_PROJECT_NAME=val docker compose run --rm -e ASSISTANT_EXTENSIONS=extensions.<module> \\
        assistant-test python -m pytest tests/contracts -q

What a capability must be, to pass:

- **described**: a name, a component, a description, a noun the prompts call
  its draft by and what its button says; every field its metadata names is a
  field of its schema;
- **alone**: no name, component or verb shortcut of another capability;
- **shown**: `GET /capabilities` holds it with a hint for every field of its
  schema;
- **composed**: a scripted model's answer comes out of the real pipeline
  (`POST /action`) as a proposal of its component that fits its schema;
- **decided**: the proposal can be edited, is approved exactly once (one
  execution, however often it is approved) and can be rejected, through the
  lifecycle ledger.

The scripted answer is the schema's own example when it gives one (pydantic's
`model_config = ConfigDict(json_schema_extra={"examples": [{...}]})`), else a
value made from each field's type (`sample`). A schema whose validators such a
value cannot satisfy gives an example.
"""

from __future__ import annotations

import types
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin

import pytest
from conftest import FakeLLM, FakeMemory, make_claim
from fastapi.testclient import TestClient
from pydantic import BaseModel

from assistant.action import DryRunExecutor
from assistant.action.action_query_builder import QueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.skill_router import SkillChoice
from assistant.action.skills.base import CapabilityMeta, SkillRegistry, as_text, meta_of
from assistant.app import create_app

T0 = datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)
KINDS = {"text", "long", "time", "bool", "list", "email", "items"}
# What the person asks: no capability's verb, so the scripted model routes it.
REQUEST = "kindly prepare what we agreed on"


class _Unused:
    """Stands in for the memory and the model where neither is asked."""


def _built():
    """The app as the daemon builds it from the environment."""
    return create_app(memory=_Unused(), llm=_Unused())


# The capabilities under contract: read once, when the suite is collected.
NAMES = list(_built().state.registry.order())


@pytest.fixture(params=NAMES)
def skill(request):
    return _built().state.registry.get(request.param)


# --- the scripted answer -------------------------------------------------------------


def sample(annotation: Any, name: str, address: bool = False) -> Any:
    """A value of a field's type, as plain data."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return sample(next(a for a in get_args(annotation) if a is not type(None)), name, address)
    if origin is Literal:
        return get_args(annotation)[0]
    if origin in (list, tuple, set, frozenset):
        return [sample(next(iter(get_args(annotation)), str), name, address)]
    if origin is dict:
        return {}
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return example_of(annotation)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return next(iter(annotation)).value
    if annotation is bool:
        return False
    if annotation in (int, float):
        return annotation(1)
    if annotation is datetime:
        return T0.isoformat()
    if annotation is date:
        return T0.date().isoformat()
    return f"{name}@example.org" if address else f"the {name.replace('_', ' ')} agreed"


def example_of(schema: type[BaseModel], meta: CapabilityMeta = CapabilityMeta()) -> dict[str, Any]:
    given = (schema.model_config.get("json_schema_extra") or {}).get("examples") if isinstance(schema.model_config.get("json_schema_extra"), dict) else None
    if given:
        return dict(given[0])
    return {key: sample(field.annotation, key, key in meta.address_fields) for key, field in schema.model_fields.items()}


def scripted(skill) -> BaseModel:
    example = example_of(skill.schema, meta_of(skill))
    try:
        return skill.schema.model_validate(example)
    except Exception as exc:  # the suite's own limit, said as one
        pytest.fail(f"{skill.name}: no valid example of {skill.schema.__name__} could be made from its field types ({exc}); "
                    f"give the schema one: model_config = ConfigDict(json_schema_extra={{'examples': [{{...}}]}})")


def composed(skill):
    """A fresh app, the request, and the proposal the pipeline made of the
    scripted answer: (client, executor, proposal, the scripted draft)."""
    draft = scripted(skill)
    llm = FakeLLM({SkillChoice: SkillChoice(skill=skill.name), QueryDraft: QueryDraft(query="what we agreed on"),
                   UpliftVerdict: UpliftVerdict(uplift=True, what="what was agreed"), skill.schema: draft})
    executor = DryRunExecutor()

    class NoLiveSituation:
        def current(self):
            return None

    app = create_app(memory=FakeMemory([make_claim(text="what was agreed on monday")]), llm=llm, live_source=NoLiveSituation(),
                     executor=executor, similarity_floor=0.0)
    routed = app.state.registry.get(skill.name)
    assert routed is not None, f"{skill.name} is not in the registry of a second app built the same way"
    client = TestClient(app)
    # The conversation says what the draft holds, so the pipeline's checks of a
    # draft against what was said have nothing to object to.
    said = as_text(draft.model_dump(mode="json"))
    body = client.post("/action", json={"request": REQUEST, "transcript": f"you: {REQUEST}. {said}"}).json()
    assert body["proposal"] is not None, f"{skill.name}: the pipeline made no proposal ({body['trace']})"
    return client, executor, body["proposal"], draft


def confirm(client, proposal, approved=True, **more):
    return client.post("/confirm", json={"candidate_id": proposal["candidate_id"], "revision": proposal["revision"],
                                         "proposal_id": proposal["id"], "approved": approved, **more}).json()


# --- the extensions asked for are the ones under contract ------------------------------


def test_every_extension_the_environment_names_is_loaded() -> None:
    """A failing extension is left out of the app, so the suite would pass
    without ever running on it: here it fails instead."""
    state = _built().state.extensions
    failed = {row["module"]: row["reason"] for row in state.report if row["status"] != "loaded"}
    assert not failed and not state.left_out, f"not loaded: {failed}; policies left out: {state.left_out}"


# --- described --------------------------------------------------------------------------


def _field(schema: type[BaseModel], path: str) -> bool:
    """Whether `path` ("items.text" for a field of a nested list's items) is a field of the schema."""
    head, _, rest = path.partition(".")
    if head not in schema.model_fields:
        return False
    if not rest:
        return True
    item = next((a for a in get_args(schema.model_fields[head].annotation) if isinstance(a, type) and issubclass(a, BaseModel)), None)
    return item is not None and _field(item, rest)


def test_its_metadata_is_complete_and_consistent_with_its_schema(skill) -> None:
    for what in ("name", "component", "description"):
        value = getattr(skill, what)
        assert isinstance(value, str) and value.strip(), f"{skill.name}: no {what}"
    schema = skill.schema
    assert isinstance(schema, type) and issubclass(schema, BaseModel), f"{skill.name}: its schema is not a pydantic model"
    assert skill.schema is schema, "the same schema each time it is asked"
    assert schema.model_fields, f"{skill.name}: a draft with no fields"
    meta = meta_of(skill)
    assert isinstance(meta, CapabilityMeta)
    assert meta.noun.strip(), f"{skill.name}: no noun -- the prompts cannot name its draft"
    assert meta.confirm_label.strip(), f"{skill.name}: no confirm_label -- the button cannot say what approving does"
    named = {"placeholders": meta.placeholders, "prose_fields": meta.prose_fields, "address_fields": meta.address_fields,
             "when_empty": meta.when_empty, "line_fields": meta.line_fields, "head_fields": meta.head_fields,
             "labels": meta.labels, "kinds": meta.kinds,
             "when": [v for k, v in meta.when.items() if k != "label"]}
    for where, fields in named.items():
        unknown = [f for f in fields if not _field(schema, f)]
        assert not unknown, f"{skill.name}: {where} names {unknown}, not in {schema.__name__}"
    assert set(meta.kinds.values()) <= KINDS, f"{skill.name}: a field is shown as one of {sorted(KINDS)}"
    assert not meta.when or {"label", "start"} <= set(meta.when), f"{skill.name}: `when` has a label and a start"
    assert all(v == v.lower() and v.strip() for v in meta.verbs), f"{skill.name}: a verb shortcut is lower case (the request is matched lowered)"


# --- alone ------------------------------------------------------------------------------


def test_it_collides_with_no_other_capability(skill) -> None:
    registry = _built().state.registry
    for other in registry.skills():
        if other.name == skill.name:
            continue
        assert other.component != skill.component
        assert not set(meta_of(other).verbs) & set(meta_of(skill).verbs)
    # and the registry would refuse a second one like it
    with pytest.raises(ValueError, match="already"):
        SkillRegistry(registry.skills()).register(skill)


# --- shown ------------------------------------------------------------------------------


def _hinted(hints: list[dict[str, Any]], schema: type[BaseModel], where: str) -> None:
    assert [h["key"] for h in hints] == list(schema.model_fields), f"{where}: a hint for every field, in the schema's order"
    for hint in hints:
        assert isinstance(hint["label"], str) and hint["label"].strip() and hint["kind"] in KINDS, (where, hint)
        if hint["kind"] == "items":
            item = next(a for a in get_args(schema.model_fields[hint["key"]].annotation) if isinstance(a, type) and issubclass(a, BaseModel))
            _hinted(hint["fields"], item, f"{where}.{hint['key']}")


def test_it_is_described_with_a_hint_for_every_field_of_its_schema(skill) -> None:
    reply = TestClient(_built()).get("/capabilities")
    assert reply.status_code == 200
    body = reply.json()
    mine = [c for c in body["capabilities"] if c["name"] == skill.name]
    assert len(mine) == 1, f"{skill.name} is described once"
    described = mine[0]
    assert set(described) == {"name", "component", "description", "confirm", "head", "when", "fields"}
    assert (described["component"], described["description"], described["confirm"]) == (skill.component, skill.description, meta_of(skill).confirm_label)
    _hinted(described["fields"], skill.schema, skill.name)
    assert set(described["head"]) <= set(skill.schema.model_fields)
    assert body["cards"]["action_proposal"] == {"decides": True}


# --- composed ---------------------------------------------------------------------------


def test_a_scripted_model_composes_its_proposal_through_the_pipeline(skill) -> None:
    _, executor, proposal, _ = composed(skill)

    assert (proposal["skill"], proposal["component"], proposal["kind"]) == (skill.name, skill.component, "action_proposal")
    assert proposal["candidate_id"] and proposal["revision"] == 1
    skill.schema.model_validate(proposal["content"])
    assert set(proposal["placeholders"]) <= set(skill.schema.model_fields)
    assert executor.records == [], "nothing runs before a decision"


# --- decided ----------------------------------------------------------------------------


def test_its_proposal_is_approved_exactly_once(skill) -> None:
    client, executor, proposal, _ = composed(skill)

    first = confirm(client, proposal)
    again = confirm(client, proposal)

    assert first["outcome"]["outcome"] == "approved" and again["outcome"] == first["outcome"], "the same approval gets the first answer"
    assert len(executor.records) == 1 and executor.records[0].skill == skill.name
    skill.schema.model_validate(executor.records[0].content)
    attempts = [a for a in client.get("/outcomes").json()["executions"] if a["candidate_id"] == proposal["candidate_id"]]
    assert [(a["revision"]) for a in attempts] == [1], "one execution attempt, of the revision approved"
    assert client.get("/queue").json()["action"]["live"] is None, "decided is decided"


def test_its_proposal_can_be_edited_and_the_edit_is_what_runs(skill) -> None:
    client, executor, proposal, draft = composed(skill)
    edit = draft.model_dump(mode="json")

    if any(field.is_required() for field in skill.schema.model_fields.values()):
        refused = confirm(client, proposal, edited_content={})
        assert refused["outcome"]["outcome"] == "rejected" and refused["outcome"]["detail"].startswith("edit did not validate")
        assert executor.records == [], "an edit that does not fit the schema is not an approval"
    edited = confirm(client, proposal, edited_content=edit)

    assert edited["outcome"]["outcome"] == "edited" and edited["outcome"]["revision"] == 2, "an edit is the next revision"
    assert len(executor.records) == 1
    assert executor.records[0].content == skill.schema.model_validate(edit).model_dump(mode="json")
    stale = confirm(client, {**proposal, "revision": 1}, edited_content=edit)
    assert len(executor.records) == 1 and stale["outcome"] == edited["outcome"], "approved again: the first answer, nothing more runs"


def test_its_proposal_can_be_rejected_and_then_never_runs(skill) -> None:
    client, executor, proposal, _ = composed(skill)

    rejected = confirm(client, proposal, approved=False)
    after = confirm(client, proposal)

    assert rejected["outcome"]["outcome"] == "rejected"
    assert after["outcome"]["outcome"] not in ("approved", "edited") and after["execution"] is None
    assert executor.records == []
    assert client.get("/outcomes").json()["executions"] == []
