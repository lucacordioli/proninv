"""The **Execution** box -- what runs after, and only after, approval.

Two properties, both deliberate.

**Nothing is executed that was not approved.** `execute()` takes an
outcome, not a proposal, and refuses anything that is not `approved` or
`edited`. Making the approval record the input rather than a flag means
there is no call shape that skips the gate.

**`DryRunExecutor` is the default.** No skill has a real backend wired,
and the executor records rather than sends. The action path can therefore
be run, demonstrated and measured end to end without the possibility of
sending anything -- which matters given the 08-20 trial, where a real
send went out containing invented content. Turning that off is a
deliberate, separate act.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from pydantic import BaseModel

from .action_proposal import ActionProposal, ProposalOutcome
from .skills.base import SkillRegistry

logger = logging.getLogger(__name__)


class ExecutionRecord(BaseModel):
    proposal_id: str
    skill: str
    content: dict[str, Any]
    executed: bool
    detail: str = ""


class DryRunExecutor:
    """Records what would have happened. The default everywhere."""

    def __init__(self) -> None:
        self.records: list[ExecutionRecord] = []

    def __call__(self, proposal: ActionProposal, content: BaseModel) -> ExecutionRecord:
        record = ExecutionRecord(
            proposal_id=str(proposal.id),
            skill=proposal.skill,
            content=content.model_dump(mode="json"),
            executed=False,
            detail="dry run -- nothing was sent",
        )
        self.records.append(record)
        return record


class SkillExecutor:
    """Calls the skill for real. Requires a backend to be wired into that
    skill, which none has today.
    """

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    def __call__(self, proposal: ActionProposal, content: BaseModel) -> ExecutionRecord:
        skill = self.registry.get(proposal.skill)
        detail = skill.execute(content)
        return ExecutionRecord(
            proposal_id=str(proposal.id),
            skill=proposal.skill,
            content=content.model_dump(mode="json"),
            executed=True,
            detail=detail,
        )


class Execution:
    def __init__(self, registry: SkillRegistry, executor: Optional[Any] = None) -> None:
        self.registry = registry
        self.executor = executor or DryRunExecutor()

    def __call__(
        self, proposal: ActionProposal, outcome: ProposalOutcome
    ) -> Optional[ExecutionRecord]:
        if outcome.outcome not in ("approved", "edited"):
            logger.info(
                "Execution: not running %s -- outcome was %s", outcome.proposal_id, outcome.outcome
            )
            return None

        content = outcome.edited_content or proposal.content
        skill = self.registry.get(proposal.skill)
        if skill is None:
            return None

        # Re-validate at the boundary. The confirm gate already validated
        # an edit, but execution is the last place anything can be caught
        # and it must never call a skill with a shape it does not expect.
        validated = skill.schema.model_validate(content)
        return self.executor(proposal, validated)
