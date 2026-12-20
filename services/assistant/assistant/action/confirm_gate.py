"""The **Confirm-first** box -- "never auto".

Mandatory across every case, and the reason the rest of the path is
allowed to be imperfect. architecture.md section 9 makes three demands of
it, all implemented here:

  - **Editable, not yes/no.** "A draft that is wrong in one detail is
    worse than none, since a user who confirms quickly will send it.
    Solved by making the confirm step editable rather than a yes/no, and
    by returning the edited version so the outcome is recorded as
    edited."
  - **Every outcome recorded.** "A silent action path is indistinguishable
    from a broken one. Solved by recording every proposal and its outcome
    -- approved, rejected, edited, expired."
  - **Expiry.** A proposal for a moment that has passed is withdrawn
    rather than acted on. An expired proposal cannot be approved, only
    recorded as expired.

It is also where section 9's unsolved problem is absorbed: a commitment
said sarcastically is identical as text, "and anything that slips through
costs one dismissal at the confirm gate. This is the clearest argument
for keeping that gate mandatory."

An edit is re-validated against the skill's schema, so the edited version
cannot be a shape execution does not expect.

What is pending, what was decided and whether a decision may still execute
are kept by the lifecycle ledger (pipeline/lifecycle.py, 2026-11-15): until
then this gate never forgot an approved proposal, and a second approval ran
it again. The gate is the way in: it registers a proposal, checks an edit,
and asks the ledger for the decision.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from ..pipeline.lifecycle import Decided, LifecycleLedger
from .action_proposal import ActionProposal, ProposalOutcome
from .skills.base import SkillRegistry, meta_of


class ConfirmGate:
    """Registers proposals and decides them, through the ledger.

    In-memory: a proposal outlives a single request but not the process,
    which matches its TTL -- a proposal that survived a restart would be
    a proposal for a moment that has certainly passed. The outcome log is
    the part worth persisting, and is the natural next step.
    """

    def __init__(self, registry: SkillRegistry, ledger: Optional[LifecycleLedger] = None) -> None:
        self.registry = registry
        self.ledger = ledger or LifecycleLedger()

    @property
    def outcomes(self) -> list[ProposalOutcome]:
        return self.ledger.outcomes

    def register(self, proposal: ActionProposal) -> None:
        self.ledger.prepare(proposal, decidable=True)

    def get(self, proposal_id: str) -> Optional[ActionProposal]:
        return self.ledger.card(proposal_id)  # type: ignore[return-value]

    def decide(
        self,
        proposal_id: str,
        approved: bool,
        edited_content: Optional[dict[str, Any]] = None,
    ) -> ProposalOutcome:
        return self.confirm(proposal_id, approved, edited_content).outcome

    def confirm(self, proposal_id: str = "", approved: bool = True, edited_content: Optional[dict[str, Any]] = None,
                candidate_id: Optional[str] = None, revision: Optional[int] = None,
                execute: Optional[Callable[[ActionProposal, ProposalOutcome], Any]] = None, by: str = "") -> Decided:
        """The decision with everything the ledger answers: the outcome, the
        proposal it named and, when `execute` is given and the approval
        stands, what the execution returned (run by the ledger, once). `by`:
        the authorization policy approving after its veto window (architecture
        v2); refused here, before the ledger is asked, when the capability's
        authority is the person's alone."""
        if by and approved:
            card = self.ledger.card(proposal_id, candidate_id, revision)
            skill = getattr(card, "skill", "")
            if card is None or skill not in self.registry.names() or meta_of(self.registry.get(skill)).authority != "policy":
                # Not a decision: nothing is recorded, the proposal waits for the person.
                return Decided(ProposalOutcome(proposal_id=proposal_id or str(candidate_id or ""), outcome="pending",
                                               detail=f"only the person may approve {skill or 'it'}: {by!r} was refused"))
        return self.ledger.decide(proposal_id, approved, edited_content, candidate_id=candidate_id, revision=revision,
                                  validate=self._validated, execute=execute, by=by)

    def _validated(self, proposal: ActionProposal, edited: dict[str, Any]) -> dict[str, Any]:
        # Execution must never see a shape it does not expect.
        return self.registry.get(proposal.skill).schema.model_validate(edited).model_dump(mode="json")
