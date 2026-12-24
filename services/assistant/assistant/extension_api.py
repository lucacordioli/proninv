"""The **extension surface** of the assistant (architecture.md section 9,
"the external services"; not a box on the recall or action diagram -- it is
how a box is added to the action diagram's skills from outside).

The one module an extension may import from this package: everything it may
use is re-exported here (`__all__`), and `tests/contracts/test_conformance.py`
holds every module under `services/assistant/extensions/` to it. That folder is
where an extension lives (its README says what one consists of); it is on the
import path of the image and of the test container.

A capability that lives outside this package is a module that exposes
`register(api)`:

    from assistant.extension_api import CapabilityMeta

    class ChecklistSkill:
        name, component, description = "checklist", "Checklist", "Make a checklist ..."
        meta = CapabilityMeta(noun="a checklist", verbs=("checklist",), ...)
        schema = property(lambda self: Checklist)
        def execute(self, content): ...

    def register(api):
        api.register_capability(ChecklistSkill())

and `ASSISTANT_EXTENSIONS=extensions.checklist` (comma-separated module
paths, read in `create_app()`) loads it into the registry before any stage
is built, so the readers' prompts and schemas, the router's verbs, slot
filling and the walkers all see it. Nothing under `assistant/` is edited.

An initiative policy (`pipeline/initiative.py`: when an unasked card may be
shown) is registered the same way, and switched on by name:

    from assistant.extension_api import Decision

    class Meeting:
        name = "meeting"
        def decide(self, ctx):
            if ctx.signals.get("meeting_active"):
                return Decision.hold("in a meeting", keep_alive=True, key_releasable=True)
            return Decision.passes()

    def register(api):
        api.register_policy(Meeting())      # settings: its own env vars, read here

with `ASSISTANT_INITIATIVE_POLICIES=meeting` (comma-separated names, asked in
that order after the built-in `study_hold` and `pause`; `meeting<pause`, or
`register_policy(..., before="pause")`, puts it in front of one).

Two more kinds of policy are registered the same way (architecture v2,
`validation/SCENARIOS-v2.md`):

- a **preparation policy** (`pipeline/preparation.py`: when unasked
  assistance may start being prepared) with `api.register_preparation_policy`
  and switched on by name in `ASSISTANT_PREPARATION_POLICIES`;
- an **authorization policy** (`pipeline/authorization.py`: whether a shown
  proposal may be approved by the policy after a veto window) with
  `api.register_authorization_policy` and `ASSISTANT_AUTHORIZATION_POLICIES`.

Neither kind is built in, so with none named the assistant behaves as in v1.

A view (another way to show a card) is the last extension point and is not
registered here: it is a file in the app, `apps/proninv/ui/adapters/`, named
in `adapters/index.js` (`CardUI.views.register` in `ui/card.js`).

**An extension that fails is left out, and said.** A module that raises when
it is imported, has no `register`, or raises in it (a capability whose name,
component or verb is taken; one that cannot describe itself) does not stop the
start: whatever it had registered is taken back, the next module is loaded,
the failure is an error in the log and a row of `GET /extensions`
(`ExtensionAPI.report`). Two things in the configuration still stop the start,
because a typo is not an extension that failed: a module in
`ASSISTANT_EXTENSIONS` that does not exist, and a name in
`ASSISTANT_INITIATIVE_POLICIES` that nothing registered while every extension
loaded. (When one failed, a policy name nothing registered may be its own: it
is left out and said, like the extension.) Silence is the one thing ruled out
either way (AGENTS.md, "every external call's reply is checked against what
was asked").
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Iterable, Optional, Union

from .action.action_proposal import ActionProposal
from .action.skills.base import CapabilityMeta, Skill, SkillRegistry, presentation
from .models import Intent, Situation, Surfaceable
from .pipeline.authorization import (AuthorizationChain, AuthorizationContext, AuthorizationDecision, AuthorizationPolicy,
                                     AuthVerdict)
from .pipeline.initiative import Decision, InitiativeContext, InitiativePolicy, PolicyChain, Verdict
from .pipeline.preparation import (PreparationChain, PreparationContext, PreparationDecision, PreparationPolicy,
                                   PrepVerdict)
from .recall.recall_card import RecallCard

logger = logging.getLogger(__name__)

# Everything an extension may use. Capabilities: `Skill` (the protocol),
# `CapabilityMeta`, `SkillRegistry`. Policies: `InitiativePolicy` (the
# protocol), `Decision`, `Verdict`, `InitiativeContext`. What a context holds
# and a test of a policy has to build: `Intent`, `Situation`, and the two
# kinds of card, `RecallCard` and `ActionProposal` (both `Surfaceable`).
# v2: `PreparationPolicy`, `PreparationDecision`, `PrepVerdict`,
# `PreparationContext`; `AuthorizationPolicy`, `AuthorizationDecision`,
# `AuthVerdict`, `AuthorizationContext`.
__all__ = ["ActionProposal", "AuthVerdict", "AuthorizationContext", "AuthorizationDecision", "AuthorizationPolicy",
           "CapabilityMeta", "Decision", "ExtensionAPI", "ExtensionError", "InitiativeContext",
           "InitiativePolicy", "Intent", "PrepVerdict", "PreparationContext", "PreparationDecision", "PreparationPolicy",
           "RecallCard", "Situation", "Skill", "SkillRegistry", "Surfaceable", "Verdict",
           "load_extensions"]


class ExtensionError(RuntimeError):
    """An extension could not be loaded. The message names the module.
    `missing`: the module named does not exist (a typo in the configuration,
    which stops the start even where a failing extension is contained)."""

    missing = False


class ExtensionAPI:
    """What `register(api)` is handed: an extension registers capabilities
    and initiative policies (a view is registered in the app, see above)."""

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry
        # name -> (policy, the policy it asked to go before)
        self.policies: dict[str, tuple[InitiativePolicy, Optional[str]]] = {}
        # v2: name -> policy, for the other two kinds (a row's "policies" lists all three)
        self.preparation_policies: dict[str, PreparationPolicy] = {}
        self.authorization_policies: dict[str, AuthorizationPolicy] = {}
        # One row per module asked for, in order (`GET /extensions`): loaded or
        # failed, why, and what it registered. `_row` is the module registering now.
        self.report: list[dict[str, Any]] = []
        self._row: Optional[dict[str, Any]] = None
        # Policy names the configuration asked for and did not get, with the reason.
        self.left_out: list[str] = []
        # (the module that registered it, the decorator): `register_answer_decorator`.
        self.answer_decorators: list[tuple[str, Any]] = []

    def register_answer_decorator(self, decorate: Any) -> None:
        """Adds a step after the answer composer (the recall head's Form
        selector): `decorate(intent, ranked, card)` is handed every answer it
        composes, with the candidates it was composed from, and returns the
        card to show (a `RecallCard`, or a subclass that carries more) or
        None for the card as it is. Refused (ValueError) when not callable."""
        if not callable(decorate):
            raise ValueError(f"an answer decorator is callable: {decorate!r}")
        self.answer_decorators.append((self._row["module"] if self._row else "", decorate))

    def decorated(self, composer: Any) -> Any:
        """The answer composer followed by the registered decorators; the
        composer itself when there are none."""
        return _Decorated(composer, [d for _, d in self.answer_decorators]) if self.answer_decorators else composer

    def register_capability(self, skill: Skill) -> None:
        """Adds a skill to the registry the app is built on. Refused
        (ValueError) when it cannot describe itself (no name, no component,
        a `meta` or a `schema` the description cannot be read from), or when
        its name, its component or one of its verb shortcuts is already
        another skill's."""
        try:
            named = all(isinstance(v, str) and v.strip() for v in (skill.name, skill.component)) and isinstance(skill.description, str)
            presentation(skill)
        except Exception as exc:
            raise ValueError(f"capability {getattr(skill, 'name', skill)!r} cannot describe itself: {exc!r}") from exc
        if not named:
            raise ValueError(f"a capability has a name, a component and a description: {skill!r}")
        self.registry.register(skill)
        self._registered("capabilities", skill.name)

    def register_policy(self, policy: InitiativePolicy, *, before: Optional[str] = None) -> None:
        """Makes an initiative policy available under its `name`; it is asked
        only when ASSISTANT_INITIATIVE_POLICIES names it (`select_policies`),
        in front of the policy named `before` when given. Refused
        (ValueError) when it has no name or `decide`, or the name is taken."""
        PolicyChain([policy])   # the chain's own check of a policy's shape
        if policy.name in self.policies:
            raise ValueError(f"initiative policy {policy.name!r} is already registered")
        self.policies[policy.name] = (policy, before)
        self._registered("policies", policy.name)

    def register_preparation_policy(self, policy: PreparationPolicy) -> None:
        """Makes a preparation policy available under its `name`; it is
        asked only when ASSISTANT_PREPARATION_POLICIES names it. Refused
        (ValueError) when it has no name or `decide`, or the name is taken."""
        PreparationChain([policy])
        if policy.name in self.preparation_policies:
            raise ValueError(f"preparation policy {policy.name!r} is already registered")
        self.preparation_policies[policy.name] = policy
        self._registered("policies", policy.name)

    def register_authorization_policy(self, policy: AuthorizationPolicy) -> None:
        """Makes an authorization policy available under its `name`; it is
        asked only when ASSISTANT_AUTHORIZATION_POLICIES names it. Refused
        (ValueError) when it has no name or `decide`, or the name is taken."""
        AuthorizationChain([policy])
        if policy.name in self.authorization_policies:
            raise ValueError(f"authorization policy {policy.name!r} is already registered")
        self.authorization_policies[policy.name] = policy
        self._registered("policies", policy.name)

    def select(self, kind: str, names: Union[str, Iterable[str]], chain: Any) -> list[str]:
        """Adds the registered policies of `kind` ("preparation" or
        "authorization") that `names` lists (the value of its setting,
        comma-separated, or a list) to the chain, in that order. A name
        nothing registered raises ExtensionError, unless an extension failed
        to load: then it is left out, said in the log and kept in `left_out`,
        as for initiative policies."""
        registered = self.preparation_policies if kind == "preparation" else self.authorization_policies
        setting = f"ASSISTANT_{kind.upper()}_POLICIES"
        failed = [row["module"] for row in self.report if row["status"] == "failed"]
        for name in (n.strip() for n in (names.split(",") if isinstance(names, str) else list(names))):
            if not name:
                continue
            if name not in registered:
                if failed:
                    self.left_out.append(f"{name}: nothing registered it, and {', '.join(failed)} failed to load")
                    logger.error("%s policy %r is not switched on as configured: nothing registered it", kind, name)
                    continue
                raise ExtensionError(f"{setting} names {name!r}, which no extension registered "
                                     f"(registered: {', '.join(registered) or 'none'})")
            try:
                chain.add(registered[name])
            except ValueError as exc:
                raise ExtensionError(f"{setting}: {exc}") from exc
        return chain.names()

    def _registered(self, what: str, name: str) -> None:
        if self._row is not None:
            self._row[what].append(name)

    def _take_back(self, row: dict[str, Any]) -> None:
        """What a module registered before it failed is not kept."""
        for name in row["capabilities"]:
            self.registry.remove(name)
        for name in row["policies"]:
            self.policies.pop(name, None)
            self.preparation_policies.pop(name, None)
            self.authorization_policies.pop(name, None)
        self.answer_decorators = [(module, d) for module, d in self.answer_decorators if module != row["module"]]
        row["capabilities"], row["policies"] = [], []

    def select_policies(self, names: Union[str, Iterable[str]], chain: PolicyChain) -> list[str]:
        """Adds the registered policies `names` lists (the value of
        ASSISTANT_INITIATIVE_POLICIES, comma-separated, or a list) to the
        chain, in that order, after the policies already in it; `name<other`
        puts one in front of `other`, as `register_policy(before=)` does.
        Returns the chain's names; raises ExtensionError on a name nothing
        registered, or a position the chain cannot give. Not when that is an
        extension's doing: a name or a position that may belong to an
        extension that failed to load, and a policy registered under a
        built-in policy's name, are left out, said in the log and kept in
        `left_out`."""
        failed = [row["module"] for row in self.report if row["status"] == "failed"]
        built_in = chain.names()

        def leave_out(name: str, why: str) -> None:
            self.left_out.append(f"{name}: {why}")
            logger.error("initiative policy %r is not switched on as configured: %s", name, why)

        for item in (names.split(",") if isinstance(names, str) else list(names)):
            name, _, before = (part.strip() for part in item.partition("<"))
            if not name:
                continue
            if name not in self.policies:
                if failed:
                    leave_out(name, f"nothing registered it, and {', '.join(failed)} failed to load")
                    continue
                raise ExtensionError(f"ASSISTANT_INITIATIVE_POLICIES names {name!r}, which no extension registered "
                                     f"(registered: {', '.join(self.policies) or 'none'}; built in: {', '.join(chain.names())})")
            if name in built_in:
                leave_out(name, "an extension registered it under a built-in policy's name; the built-in one is kept")
                continue
            policy, position = self.policies[name][0], before or self.policies[name][1]
            if failed and position is not None and position not in chain.names():
                leave_out(f"{name}<{position}", f"{position!r} is not in the chain and {', '.join(failed)} failed to load; {name!r} is asked last")
                position = None
            try:
                chain.add(policy, before=position)
            except ValueError as exc:
                raise ExtensionError(f"ASSISTANT_INITIATIVE_POLICIES: {exc}") from exc
        return chain.names()


class _Decorated:
    """An answer composer whose cards pass through the registered decorators.
    One that raises, or returns something that is not a recall card, leaves
    the card as it was and is said once in the log."""

    def __init__(self, composer: Any, decorators: list[Any]) -> None:
        self._composer, self._decorators, self._said = composer, decorators, set()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._composer, name)

    def __call__(self, intent: Any, ranked: Any) -> Any:
        card = self._composer(intent, ranked)
        for decorate in self._decorators if isinstance(card, RecallCard) else ():
            try:
                made = decorate(intent, ranked, card)
                if made is not None and not isinstance(made, RecallCard):
                    raise TypeError(f"an answer decorator returns a RecallCard or None, not {made!r}")
                card = made or card
            except Exception:
                if decorate not in self._said:
                    self._said.add(decorate)
                    logger.exception("answer decorator %r failed: the answer is shown as composed (logged once)", decorate)
        return card


def load_extensions(modules: Union[str, Iterable[str]], api: ExtensionAPI, contain: bool = False) -> list[str]:
    """Imports each module and calls its `register(api)`, in the order
    given. `modules` is the value of ASSISTANT_EXTENSIONS (comma-separated)
    or a list. Returns the modules loaded; raises ExtensionError on the
    first that fails.

    With `contain` (how `create_app()` calls it) a module that exists and
    fails is left out instead: what it had registered is taken back, the
    failure is logged as an error and kept in `api.report`, and the next
    module is loaded. A module that does not exist still raises."""
    names = modules.split(",") if isinstance(modules, str) else list(modules)
    loaded: list[str] = []
    for name in (n.strip() for n in names):
        if not name:
            continue
        row = api._row = {"module": name, "status": "loaded", "reason": "", "capabilities": [], "policies": []}
        api.report.append(row)
        try:
            _load(name, api)
        except ExtensionError as exc:
            api._take_back(row)
            row["status"], row["reason"] = "failed", str(exc)
            if not contain or exc.missing:
                raise
            logger.error("%s -- left out; the assistant starts without it", exc, exc_info=True)
            continue
        finally:
            api._row = None
        loaded.append(name)
    return loaded


def _load(name: str, api: ExtensionAPI) -> None:
    try:
        module = importlib.import_module(name)
    except (Exception, SystemExit) as exc:   # an extension that calls sys.exit() does not end the daemon either
        error = ExtensionError(f"extension {name!r} could not be imported: {exc!r}")
        # the module itself (or a package it is in) is not there, as opposed to something it imports
        error.missing = isinstance(exc, ModuleNotFoundError) and bool(exc.name) and (name == exc.name or name.startswith(f"{exc.name}."))
        raise error from exc
    register = getattr(module, "register", None)
    if not callable(register):
        raise ExtensionError(f"extension {name!r} has no register(api) function")
    try:
        register(api)
    except (Exception, SystemExit) as exc:
        raise ExtensionError(f"extension {name!r} failed in register(api): {exc}") from exc
