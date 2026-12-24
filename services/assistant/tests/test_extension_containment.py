"""What the core guarantees whatever an extension does (2026-11-15, the last
step before the core is frozen; `assistant/extension_api.py`, the *Mail ·
Calendar · Messaging* boxes' contract in `action/skills/base.py`, and the
`/confirm`, `/capabilities` and `/extensions` routes of `app.py`).

Two guarantees were already pinned and are not repeated here
(tests/test_initiative_policy.py): a policy that raises in `decide` counts as
PASS and is logged once, and no policy holds what the person asked for.

(a) An extension that raises when it is imported or in `register(api)` is
    left out: the app starts, the others load, what it had registered is
    taken back, and `GET /extensions` and the log say why. A module that does
    not exist, and a policy name nothing registered, still stop the start.
(b) A capability that collides (name, component, verb), cannot describe
    itself, or declares metadata of the wrong shape is refused when it
    registers, with an error that says which, contained as in (a).
(c) A capability whose own code raises later -- while its draft is composed,
    while an edit or the approved draft is validated, while it is described --
    fails that one request with an answer that says so, and the other
    capabilities and the next request are served.

The capability here (`fragile`) is a test double that can be told to raise,
not a feature.
"""

from __future__ import annotations

import logging
import sys

import pytest
from conftest import FakeLLM, FakeMemory, make_claim
from fastapi.testclient import TestClient

from assistant.action import DryRunExecutor
from assistant.action.action_query_builder import QueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.skill_router import SkillChoice
from assistant.action.skills import EmailDraft
from assistant.app import create_app
from assistant.extension_api import CapabilityMeta, ExtensionError

FRAGILE = '''
from pydantic import BaseModel, model_validator

from assistant.extension_api import CapabilityMeta

RAISES = set()          # what the test tells it to fail at: "schema", "validate"


class Fragile(BaseModel):
    title: str
    body: str = ""

    @model_validator(mode="after")
    def checked(self):
        if "validate" in RAISES or self.title == "boom":
            raise RuntimeError("the fragile validator fell over")
        return self


class FragileSkill:
    name = "fragile"
    component = "Fragile"
    description = "A thing that can break."
    meta = CapabilityMeta(noun="a fragile thing", verbs=("fragile",), confirm_label="Keep", line_fields=("title",))

    @property
    def schema(self):
        if "schema" in RAISES:
            raise RuntimeError("the fragile schema fell over")
        return Fragile

    def execute(self, content):
        return "kept"


def register(api):
    api.register_capability(FragileSkill())
'''

POLICY = '''
from assistant.extension_api import Decision


class Quiet:
    name = "{name}"

    def decide(self, ctx):
        return Decision.passes()


def register(api):
    api.register_policy(Quiet())
'''

TALK = "we agreed the deploy moves to friday, can you let sarah know"


@pytest.fixture
def extension(tmp_path, monkeypatch):
    """Writes a module on sys.path and returns its name; unloaded afterwards."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("ASSISTANT_INITIATIVE_POLICIES", raising=False)

    def write(name: str, source: str) -> str:
        (tmp_path / f"{name}.py").write_text(source)
        monkeypatch.delitem(sys.modules, name, raising=False)
        return name

    yield write
    for name in [m for m in sys.modules if m.startswith("val_c_")]:
        del sys.modules[name]


def app_with(monkeypatch, *modules, llm=None, **kw):
    monkeypatch.setenv("ASSISTANT_EXTENSIONS", ",".join(modules))

    class NoLiveSituation:
        def current(self):
            return None

    return create_app(memory=FakeMemory([make_claim()]), llm=llm or FakeLLM({}), live_source=NoLiveSituation(), similarity_floor=0.0, **kw)


def names(app) -> list[str]:
    return list(app.state.registry.order())


# --- (a) an extension that fails to load ----------------------------------------------------


def test_an_extension_that_raises_is_left_out_and_the_others_load(extension, monkeypatch, caplog) -> None:
    on_import = extension("val_c_import", "raise RuntimeError('no licence file')\n")
    in_register = extension("val_c_register", FRAGILE.replace("    api.register_capability(FragileSkill())",
                                                               "    api.register_capability(FragileSkill())\n    raise RuntimeError('no backend')"))
    needs = extension("val_c_needs", "import a_library_nobody_installed\n")
    exits = extension("val_c_exits", "import sys\nsys.exit(3)\n")
    good = extension("val_c_good", FRAGILE.replace('"fragile"', '"sturdy"').replace('"Fragile"', '"Sturdy"').replace('("fragile",)', '("sturdy",)'))

    with caplog.at_level(logging.ERROR, logger="assistant.extension_api"):
        app = app_with(monkeypatch, on_import, in_register, needs, exits, good)

    assert names(app) == ["email", "calendar", "messaging", "notes", "sturdy"], "what the failed one registered was taken back"
    body = TestClient(app).get("/extensions").json()
    rows = {row["module"]: row for row in body["extensions"]}
    assert [row["module"] for row in body["extensions"]] == [on_import, in_register, needs, exits, good], "in the order asked for"
    assert [rows[m]["status"] for m in (on_import, in_register, needs, exits, good)] == ["failed", "failed", "failed", "failed", "loaded"]
    assert "SystemExit(3)" in rows[exits]["reason"]
    assert "could not be imported: RuntimeError('no licence file')" in rows[on_import]["reason"]
    assert rows[in_register]["reason"] == "extension 'val_c_register' failed in register(api): no backend"
    assert "a_library_nobody_installed" in rows[needs]["reason"]
    assert rows[in_register]["capabilities"] == [] and rows[good] == {"module": good, "status": "loaded", "reason": "", "capabilities": ["sturdy"], "policies": []}
    logged = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(logged) == 4 and all("left out; the assistant starts without it" in line for line in logged)
    # and the app that started serves
    assert [c["name"] for c in TestClient(app).get("/capabilities").json()["capabilities"]][-1] == "sturdy"


def test_with_nothing_asked_for_the_report_is_empty(monkeypatch) -> None:
    assert TestClient(app_with(monkeypatch)).get("/extensions").json() == {"extensions": [], "left_out": []}


def test_a_module_that_does_not_exist_still_stops_the_start(extension, monkeypatch) -> None:
    good = extension("val_c_good", FRAGILE)
    with pytest.raises(ExtensionError, match="'val_c_nowhere' could not be imported"):
        app_with(monkeypatch, good, "val_c_nowhere")
    with pytest.raises(ExtensionError, match=r"'val_c_good\.sub' could not be imported"):
        app_with(monkeypatch, "val_c_good.sub")


def test_a_policy_name_nothing_registered_stops_the_start_unless_an_extension_failed(extension, monkeypatch) -> None:
    quiet = extension("val_c_quiet", POLICY.format(name="quiet"))
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "quiet,office_hours")
    with pytest.raises(ExtensionError, match="names 'office_hours', which no extension registered"):
        app_with(monkeypatch, quiet)

    # the same name while an extension failed: it may be that extension's, so it is left out and said
    broken = extension("val_c_broken", "raise RuntimeError('fell over')\n")
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "office_hours,quiet<office_hours")
    app = app_with(monkeypatch, broken, quiet)
    assert app.state.initiative.names() == ["study_hold", "pause", "quiet"]
    left_out = TestClient(app).get("/extensions").json()["left_out"]
    assert len(left_out) == 2 and left_out[0].startswith("office_hours: nothing registered it, and val_c_broken failed to load")
    assert left_out[1].startswith("quiet<office_hours: 'office_hours' is not in the chain")


def test_a_policy_under_a_built_in_name_is_left_out_and_the_built_in_one_kept(extension, monkeypatch) -> None:
    taken = extension("val_c_pause", POLICY.format(name="pause"))
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "pause")
    app = app_with(monkeypatch, taken)
    assert app.state.initiative.names() == ["study_hold", "pause"]
    assert type(app.state.initiative.policies()[1]).__name__ == "PausePolicy"
    assert app.state.extensions.left_out == ["pause: an extension registered it under a built-in policy's name; the built-in one is kept"]


# --- (b) a capability refused when it registers ---------------------------------------------


@pytest.mark.parametrize("change,why", [
    (('"fragile"', '"email"'), "capability 'email': the name 'email' is already registered"),
    (('"Fragile"', '"EmailDraft"'), "the component 'EmailDraft' is already registered (by 'email')"),
    (('("fragile",)', '("fragile", "mail ")'), "the verb shortcut 'mail ' already routes to 'email'"),
    (('"Fragile"', '""'), "a capability has a name, a component and a description"),
    (("return Fragile", "return dict"), "capability 'fragile' cannot describe itself"),
    (('("fragile",)', '("fragile")'), "CapabilityMeta.verbs is tuple[str, ...], not 'fragile'"),
])
def test_a_capability_that_collides_or_cannot_describe_itself_is_refused_and_contained(extension, monkeypatch, change, why) -> None:
    app = app_with(monkeypatch, extension("val_c_refused", FRAGILE.replace(*change)))

    assert names(app) == ["email", "calendar", "messaging", "notes"]
    [row] = app.state.extensions.report
    assert row["status"] == "failed" and why in row["reason"], row["reason"]


def test_metadata_of_the_wrong_shape_is_refused_where_it_is_written() -> None:
    for wrong, said in (({"verbs": "pack"}, "verbs"), ({"placeholders": ["title"]}, "placeholders"), ({"list_order": "first"}, "list_order"),
                        ({"noun": None}, "noun"), ({"prose_fields": (1,)}, "prose_fields")):
        with pytest.raises(TypeError, match=f"CapabilityMeta.{said} is "):
            CapabilityMeta(**wrong)
    assert CapabilityMeta(verbs=["pack"], draft_effort=None, kinds={"url": "text"}).verbs == ["pack"]


# --- (c) a capability whose own code raises later -------------------------------------------


@pytest.fixture
def fragile(extension, monkeypatch):
    """The app with the fragile capability loaded: (client, executor, what it is told to fail at, ask)."""
    name = extension("val_c_fragile", FRAGILE)
    llm = FakeLLM({QueryDraft: QueryDraft(query="the deploy"), UpliftVerdict: UpliftVerdict(uplift=True, what="friday"),
                   EmailDraft: EmailDraft(to=["sarah@example.org"], subject="Deploy date", body="Friday.")})
    executor = DryRunExecutor()
    app = app_with(monkeypatch, name, llm=llm, executor=executor)
    module = sys.modules[name]
    llm.answers[module.Fragile] = module.Fragile(title="Handle with care")
    client = TestClient(app, raise_server_exceptions=False)

    def ask(skill: str):
        llm.answers[SkillChoice] = SkillChoice(skill=skill)
        return client.post("/action", json={"request": f"{skill} about the deploy", "transcript": TALK}).json()

    return client, executor, module.RAISES, ask


def test_a_capability_that_raises_while_its_draft_is_composed_fails_that_request_only(fragile, caplog) -> None:
    _, _, raises, ask = fragile
    raises.add("schema")

    with caplog.at_level(logging.ERROR, logger="assistant.action.slot_filling"):
        broken = ask("fragile")

    assert broken["proposal"] is None and broken["trace"]["stopped_at"] == "composer"
    assert any("'fragile' failed while its draft was made" in r.getMessage() for r in caplog.records)
    assert ask("email")["proposal"]["component"] == "EmailDraft", "another capability, the next request"
    raises.clear()
    assert ask("fragile")["proposal"]["content"] == {"title": "Handle with care", "body": ""}, "and itself, once it works"


def test_an_edit_its_validator_raises_on_is_refused_and_the_draft_can_still_be_approved(fragile) -> None:
    client, executor, _, ask = fragile
    proposal = ask("fragile")["proposal"]
    decide = {"proposal_id": proposal["id"], "candidate_id": proposal["candidate_id"], "revision": 1, "approved": True}

    refused = client.post("/confirm", json={**decide, "edited_content": {"title": "boom"}})

    assert refused.status_code == 200 and refused.json()["outcome"]["outcome"] == "rejected"
    assert refused.json()["outcome"]["detail"] == "edit did not validate: the fragile validator fell over" and executor.records == []
    assert client.post("/confirm", json=decide).json()["outcome"]["outcome"] == "approved" and len(executor.records) == 1


def test_a_capability_that_raises_when_the_approved_draft_runs_answers_failed_and_never_runs_again(fragile) -> None:
    client, executor, raises, ask = fragile
    proposal = ask("fragile")["proposal"]
    decide = {"proposal_id": proposal["id"], "candidate_id": proposal["candidate_id"], "revision": 1, "approved": True}
    raises.add("schema")

    failed = client.post("/confirm", json=decide)

    assert failed.status_code == 500
    assert failed.json() == {"detail": "the capability failed: the fragile schema fell over",
                             "outcome": {"proposal_id": proposal["id"], "outcome": "failed", "detail": "the capability failed: the fragile schema fell over"}}
    [attempt] = client.get("/outcomes").json()["executions"]
    assert (attempt["status"], attempt["detail"]) == ("failed", "the fragile schema fell over")
    raises.clear()
    again = client.post("/confirm", json=decide)
    assert again.status_code == 200 and again.json()["execution"] is None and executor.records == [], "a failed run is not followed by another"
    # the service and the other capabilities go on
    email = ask("email")["proposal"]
    approved = client.post("/confirm", json={"proposal_id": email["id"], "approved": True}).json()
    assert approved["outcome"]["outcome"] == "approved" and [r.skill for r in executor.records] == ["email"]


def test_a_capability_that_raises_while_it_is_described_is_left_out_of_the_description_and_logged_once(fragile, caplog) -> None:
    client, _, raises, ask = fragile
    assert [c["name"] for c in client.get("/capabilities").json()["capabilities"]][-1] == "fragile"
    raises.add("schema")

    with caplog.at_level(logging.WARNING, logger="assistant.action.skills.base"):
        replies = [client.get("/capabilities") for _ in range(2)]

    assert all(r.status_code == 200 for r in replies)
    assert [c["name"] for c in replies[1].json()["capabilities"]] == ["email", "calendar", "messaging", "notes"]
    assert len([r for r in caplog.records if "'fragile' failed while it described itself" in r.getMessage()]) == 1
    assert ask("email")["proposal"]["component"] == "EmailDraft", "its schema is not read for another capability's draft"


def test_a_request_that_fails_is_answered_with_what_failed_and_the_next_one_is_served(fragile) -> None:
    client, _, _, ask = fragile

    class Down:
        def search(self, query):
            raise RuntimeError("memory is down")

    broken = TestClient(create_app(memory=Down(), llm=FakeLLM({QueryDraft: QueryDraft(query="the deploy")}), similarity_floor=0.0),
                        raise_server_exceptions=False)
    reply = broken.post("/recall", json={"transcript": TALK})

    assert reply.status_code == 500 and reply.json() == {"detail": "/recall failed: RuntimeError: memory is down"}
    assert broken.get("/health").json() == {"status": "ok"}
