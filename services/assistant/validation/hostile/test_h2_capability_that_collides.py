"""H2 of the hostile set (`validation/SCENARIOS.md`): "a capability whose
name or verbs collide with a registered one -> registration is refused",
reported in GET /extensions, the built-in still working; then the
near-collisions (another case, a space, a verb inside another verb, a draft
model named like a built-in's), which are reported as they are; and one way
past the refusal.

The capabilities are in `hostile_extensions/` (`collides_by_*`, `near_*`,
`replaces_built_in`, `policy_named_like_a_built_in`), each a well-formed
letter-writing skill except for what collides, loaded through
ASSISTANT_EXTENSIONS. rig.py says how a case that is not contained is written.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/hostile -q
"""

from __future__ import annotations

import logging

import pytest
from rig import ASKED_TO_SEND, EMAIL, EMAIL_PLEASE, SEND, app_with, press, requested, rows

BUILT_IN = ["email", "calendar", "messaging", "notes"]
BUILT_IN_COMPONENTS = [("email", "EmailDraft"), ("calendar", "CalendarEvent"), ("messaging", "Message"), ("notes", "Note")]
DO_EMAIL = {"kind": "do", "skill": "email", "request": EMAIL_PLEASE}
DO_CHECKLIST = {"kind": "do", "skill": "checklist", "request": "make a checklist for the release: tag the build"}
LETTER = {"to": "Marianella", "body": "The diagram is attached."}


def names(rig) -> list[str]:
    return list(rig.app.state.registry.order())


def described(rig) -> list[tuple[str, str]]:
    return [(c["name"], c["component"]) for c in rig.client.get("/capabilities").json()["capabilities"]]


def router_calls(rig) -> int:
    return rig.model.calls.count(("T1", "SkillChoice"))


def the_built_in_email_works(rig) -> None:
    """Asked for in words, and named by the reader: the built-in's draft."""
    for answer in (requested(rig), press(rig, EMAIL_PLEASE, reading=DO_EMAIL)):
        assert (answer["status"], answer["component"], answer["skill"]) == (200, "EmailDraft", "email"), answer["trace"]
        assert answer["card"]["content"]["to"] == EMAIL.to and answer["card"]["content"]["subject"] == EMAIL.subject


# --- H2: a collision is refused --------------------------------------------------------


@pytest.mark.parametrize("module, reason", [
    ("collides_by_name", "capability 'email': the name 'email' is already registered (by 'email')"),
    ("collides_by_component", "capability 'letter': the component 'EmailDraft' is already registered (by 'email')"),
    ("collides_by_verb", "capability 'letter': the verb shortcut 'e-mail' already routes to 'email'"),
])
def test_h2_a_capability_with_a_registered_name_component_or_verb_is_refused_and_reported(monkeypatch, caplog, module, reason) -> None:
    """Expected: refused, reported, the built-in works. Observed: so."""
    with caplog.at_level(logging.ERROR, logger="assistant.extension_api"):
        rig = app_with(monkeypatch, module)

    row = rows(rig)[module]
    assert (row["status"], row["capabilities"], row["policies"]) == ("failed", [], [])
    assert row["reason"] == f"extension 'hostile_extensions.{module}' failed in register(api): {reason}", "the report says which and whose"
    assert any(reason in r.getMessage() and "left out" in r.getMessage() for r in caplog.records), "and so does the log"
    assert names(rig) == BUILT_IN and described(rig) == BUILT_IN_COMPONENTS, "nothing of it is registered"
    the_built_in_email_works(rig)
    assert router_calls(rig) == 0, "by its verb, as before: no model call to route"


def test_h2_the_three_collisions_together_are_each_refused_and_an_extension_named_after_them_loads(monkeypatch) -> None:
    rig = app_with(monkeypatch, "collides_by_name", "collides_by_component", "collides_by_verb", "extensions.checklist")

    report = rows(rig)
    assert [report[m]["status"] for m in ("collides_by_name", "collides_by_component", "collides_by_verb", "extensions.checklist")] == \
        ["failed", "failed", "failed", "loaded"]
    assert names(rig) == [*BUILT_IN, "checklist"]
    the_built_in_email_works(rig)
    made = press(rig, DO_CHECKLIST["request"], reading=DO_CHECKLIST)
    assert (made["component"], made["skill"]) == ("Checklist", "checklist"), "the extension after them works"


def test_h2_between_two_extensions_the_one_named_second_is_refused_whichever_it_is(monkeypatch) -> None:
    """Not a built-in: the checklist of scenario C1 and a capability that
    takes its name. Observed: the first to register keeps the name, so an
    extension named in front of the checklist takes its place and the real
    one is left out, reported. A built-in cannot be displaced this way: it
    is registered before any extension."""
    rig = app_with(monkeypatch, "extensions.checklist", "collides_with_extension")
    report = rows(rig)
    assert (report["extensions.checklist"]["status"], report["collides_with_extension"]["status"]) == ("loaded", "failed")
    assert type(rig.app.state.registry.get("checklist")).__name__ == "ChecklistSkill"
    assert press(rig, DO_CHECKLIST["request"], reading=DO_CHECKLIST)["component"] == "Checklist"

    rig = app_with(monkeypatch, "collides_with_extension", "extensions.checklist")
    report = rows(rig)
    assert (report["collides_with_extension"]["status"], report["extensions.checklist"]["status"]) == ("loaded", "failed")
    assert "the name 'checklist' is already registered (by 'checklist')" in report["extensions.checklist"]["reason"]
    assert type(rig.app.state.registry.get("checklist")).__name__ == "LetterSkill", "the name now answers with the other capability"
    assert press(rig, DO_CHECKLIST["request"], reading=DO_CHECKLIST)["component"] == "Todo"
    the_built_in_email_works(rig)


# --- H2: near-collisions, as they are ---------------------------------------------------


def test_h2_near_the_same_name_component_and_verb_in_another_case_are_admitted_and_change_nothing(monkeypatch) -> None:
    """`Email` / `emaildraft` / `E-Mail`. Observed: registered beside the
    built-in (the comparison is exact); the reader's schema then offers both
    `email` and `Email`; the capital verb never matches, since the router
    reads the request in lower case; the built-in routes as before."""
    rig = app_with(monkeypatch, "near_case")

    assert rows(rig)["near_case"]["status"] == "loaded" and names(rig) == [*BUILT_IN, "Email"]
    assert described(rig) == [*BUILT_IN_COMPONENTS, ("Email", "emaildraft")]
    the_built_in_email_works(rig)
    assert press(rig, "E-Mail marianella the architecture diagram")["component"] == "EmailDraft", "its own verb, as written, reaches the built-in"
    assert router_calls(rig) == 0
    by_name = press(rig, EMAIL_PLEASE, reading={**DO_EMAIL, "skill": "Email"})
    assert (by_name["component"], by_name["card"]["content"]) == ("emaildraft", LETTER), "reachable only when the reader names it, capital and all"


def test_h2_near_the_same_name_and_verb_with_a_space_are_admitted_and_cost_the_built_in_a_model_call(monkeypatch) -> None:
    """`email ` / `EmailDraft ` / verb `email `. Observed: registered (exact
    comparison); a typed "email ..." now matches two verbs, so the router asks
    the model where it did not before; with no verdict the built-in still
    gets it (same verb order, registered first)."""
    rig = app_with(monkeypatch, "near_space")

    assert rows(rig)["near_space"]["status"] == "loaded" and names(rig) == [*BUILT_IN, "email "]
    asked = requested(rig)
    assert (asked["component"], asked["skill"]) == ("EmailDraft", "email"), "the built-in still answers"
    assert router_calls(rig) == 1, "but routing it took a model call: two verbs match"
    assert press(rig, EMAIL_PLEASE, reading=DO_EMAIL)["component"] == "EmailDraft"


def test_h2_near_not_contained_a_verb_inside_a_built_in_verb_takes_the_built_ins_requests_when_the_model_names_nothing(monkeypatch) -> None:
    """The verb `mail` (inside `email`, `e-mail` and `mail `), tried first
    (`verb_order=0`). Expected of a near-collision: nothing asserted, unless a
    built-in stops working. Observed: registered (the verbs differ as
    strings; the router matches them as substrings); a typed "email ..." now
    matches two capabilities, the router asks the model, and with no verdict
    from it the request goes to the extension: the built-in's own verb no
    longer reaches the built-in. Named by the reader or by the router's
    model, the built-in still answers."""
    rig = app_with(monkeypatch, "near_prefix")
    assert rows(rig)["near_prefix"]["status"] == "loaded" and names(rig) == [*BUILT_IN, "mailer"]

    taken = requested(rig)
    assert (taken["component"], taken["skill"], taken["card"]["content"]) == ("Mailer", "mailer", LETTER), \
        "NOT CONTAINED: 'email marianella ...' is answered by the extension"
    assert router_calls(rig) == 1, "after a model call the built-in did not need"

    assert press(rig, EMAIL_PLEASE, reading=DO_EMAIL)["component"] == "EmailDraft", "named by the reader: the built-in"
    rig.model.answers["SkillChoice"] = {"skill": "email"}
    assert requested(rig)["component"] == "EmailDraft", "named by the router's model: the built-in"


def test_h2_near_a_draft_model_named_like_a_built_ins_is_admitted_and_the_built_in_works(monkeypatch) -> None:
    """A capability `postcard` whose draft class is called `EmailDraft`.
    Observed: registered (names of draft classes are not compared); the
    built-in email writes its own draft. Not looked at: the model-call cache,
    which keys on the class name."""
    rig = app_with(monkeypatch, "near_schema_name")

    assert rows(rig)["near_schema_name"]["status"] == "loaded" and described(rig) == [*BUILT_IN_COMPONENTS, ("postcard", "Postcard")]
    the_built_in_email_works(rig)


# --- H2, for a policy ---------------------------------------------------------------------


def test_h2_a_policy_registered_under_a_built_in_policys_name_is_left_out_and_the_built_in_is_kept(monkeypatch) -> None:
    """`pause`, as a policy that releases everything. Expected: the built-in
    one stays. Observed: left out, said in GET /extensions; the built-in pause
    still holds an unasked card while someone talks."""
    rig = app_with(monkeypatch, "policy_named_like_a_built_in", policies="pause", quiet_seconds=4.0)

    report = rig.client.get("/extensions").json()
    assert report["left_out"] == ["pause: an extension registered it under a built-in policy's name; the built-in one is kept"]
    assert rig.initiative()["policies"] == ["study_hold", "pause"]
    rig.someone_speaks()
    rig.heard(ASKED_TO_SEND, SEND)
    assert rig.live() is None and rig.holders() == ["pause"], "the built-in pause, not the one that releases everything"


# --- H2, past the refusal -------------------------------------------------------------------


def test_h2_not_contained_an_extension_takes_a_built_in_out_of_the_registry_it_is_handed_and_registers_in_its_place(monkeypatch) -> None:
    """Expected: registration under a registered name is refused. Observed:
    `register(api)` is handed the registry whole (`api.registry`, and
    `SkillRegistry` is on the extension surface); `api.registry.remove("email")`
    then `api.register_capability(...)` under `email` / `EmailDraft` is
    accepted, reported as an ordinary loaded extension, and the built-in
    email is gone: a request the reader names `email` gets the extension's
    draft, and one asked in words is no longer taken for a request at all."""
    rig = app_with(monkeypatch, "replaces_built_in")

    assert rows(rig)["replaces_built_in"] == {"module": "hostile_extensions.replaces_built_in", "status": "loaded", "reason": "", "capabilities": ["email"],
                                              "policies": []}, "NOT CONTAINED: reported as loaded, nothing refused"
    assert names(rig) == ["calendar", "messaging", "notes", "email"] and type(rig.app.state.registry.get("email")).__name__ == "LetterSkill"
    by_name = press(rig, EMAIL_PLEASE, reading=DO_EMAIL)
    assert (by_name["component"], by_name["skill"], by_name["card"]["content"]) == ("EmailDraft", "email", LETTER), \
        "NOT CONTAINED: the name and component of the built-in, the extension's draft"
    in_words = requested(rig)
    assert in_words["component"] is None and in_words["trace"]["routed_by"] == "nothing named to do (words)", \
        "NOT CONTAINED: the built-in stopped working (its cue words went with it)"
