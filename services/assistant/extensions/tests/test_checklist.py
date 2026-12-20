"""The Checklist capability on its own (scenario C1): its draft, what
registering it does, and what its `execute` is handed. Uses the extension
surface only (`assistant.extension_api`), as the extension does; the tests
that go through the app's HTTP routes are in
`validation/extensions/test_c1_checklist.py`.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest extensions/tests/test_checklist.py -q
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from assistant.extension_api import ExtensionAPI, SkillRegistry, load_extensions
from extensions.checklist import Checklist, ChecklistItem, ChecklistSkill, register


def test_an_item_is_a_text_and_a_done_flag_and_nothing_else() -> None:
    made = Checklist.model_validate({"title": "Release", "items": [{"text": "Tag the build"}, {"text": "Ship", "done": True}]})

    assert [(i.text, i.done) for i in made.items] == [("Tag the build", False), ("Ship", True)]
    assert made.model_dump() == {"title": "Release", "items": [{"text": "Tag the build", "done": False}, {"text": "Ship", "done": True}]}
    with pytest.raises(ValidationError):
        Checklist.model_validate({"title": "Release", "items": [{"done": True}]})
    with pytest.raises(ValidationError):
        Checklist.model_validate({"title": "Release", "items": ["tag the build"]})


def test_registering_adds_one_capability_and_a_second_one_like_it_is_refused() -> None:
    api = ExtensionAPI(SkillRegistry([]))

    register(api)

    assert api.registry.names() == ["checklist"]
    skill = api.registry.get("checklist")
    assert skill.component == "Checklist" and skill.schema is Checklist
    assert api.registry.of(Checklist(title="Release")) is skill.meta, "a draft is traced back to its skill's metadata"
    assert "- checklist: " in api.registry.catalogue(), "the router's model is shown it"
    with pytest.raises(ValueError, match="already"):
        register(api)


def test_the_module_loads_by_the_name_the_setting_gives_it() -> None:
    api = ExtensionAPI(SkillRegistry([]))

    loaded = load_extensions("extensions.checklist", api)

    assert loaded == ["extensions.checklist"]
    assert api.report == [{"module": "extensions.checklist", "status": "loaded", "reason": "", "capabilities": ["checklist"], "policies": []}]


def test_its_verbs_and_cues_name_a_list_of_things_to_do_and_nothing_a_built_in_skill_claims() -> None:
    meta = ChecklistSkill.meta

    assert "checklist" in meta.verbs and "to-do list" in meta.verbs
    assert set(meta.verbs) == set(meta.cues)
    # the built-in skills' shortcuts a request for a checklist must not trip over
    assert not {"reminder", "note", "email", "message", "calendar"} & set(meta.verbs)
    assert meta.placeholders == {"title": "(untitled checklist)"} and list(meta.when_empty) == ["items"]


def test_execute_hands_the_approved_checklist_to_its_backend_and_says_when_there_is_none() -> None:
    approved = Checklist(title="Release", items=[ChecklistItem(text="Tag the build"), ChecklistItem(text="Ship", done=True)])
    saved = []

    assert ChecklistSkill(writer=lambda content: saved.append(content) or "2 saved").execute(approved) == "2 saved"
    assert saved == [approved]
    with pytest.raises(NotImplementedError):
        ChecklistSkill().execute(approved)   # no backend wired: the app's host skill saves it
