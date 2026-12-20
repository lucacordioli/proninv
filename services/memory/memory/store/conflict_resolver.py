"""The **Conflict resolver** box -- "role first · then recency"
(memory-architecture.svg).

One module for one box. The decision used to live in three copies, one
inside each backend's `write()`, kept honest only by the shared contract
suite -- which tested that three implementations agreed rather than that
one was right.

**What is shared and what is not.** The *search* stays with each backend,
deliberately: the diagram's Subject matcher says "compare with index",
and each backend has a different index (see `subject_matcher.py` for the
lexical one, `vector_only.py` for the BGE one). What every backend does
identically is the decision that follows -- given a candidate match, is
this claim allowed to supersede it? That is here.

**Role first, and deliberately with no role hierarchy at all.** No basis
for one was found anywhere: architecture.md never specifies the rule
beyond four words on the diagram, and even AMI's four fixed scenario
roles have no obvious universal order -- a Project Manager's claim is not
inherently more authoritative than a Marketing Expert's about the *same*
subject; it depends what the subject is. Guessing a ranking risks
silently hiding a correct claim.

So the rule stays narrow: a supersession is blocked only where the
existing claim is attributed and the new one is not. Two differently
attributed claims, or two unattributed ones, fall through to recency
exactly as before. When blocked, **both claims stay active** rather than
the new one being hidden -- recall-architecture.svg's own Candidate
ranking step is where disambiguating between live candidates belongs,
not here at write time. `services/assistant`'s
`pipeline/candidate_ranking.py` is what picks that up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from memory.models import Claim


@dataclass
class Resolution:
    """What the backend should now persist.

    `superseded` is the claim to mark superseded, or `None` if nothing is
    superseded -- either because no candidate matched, or because the
    role rule blocked it.
    """

    superseded: Optional[Claim] = None


def blocks_supersession(existing: Claim, new: Claim) -> bool:
    """"Role first": an attributed claim is not silently overridden by an
    unattributed one. Everything else falls through to recency.
    """
    return bool(existing.role) and not bool(new.role)


def resolve(claim: Claim, candidate: Optional[Claim]) -> Resolution:
    """Decide whether `claim` supersedes `candidate`, and record it.

    `candidate` is whatever the backend's own index found for this
    claim's subject -- the one step that legitimately differs between
    backends. Mutates `claim.supersedes` when the answer is yes, so the
    link is set before the backend persists it.
    """
    if candidate is None or not claim.subject:
        return Resolution()

    if blocks_supersession(candidate, claim):
        return Resolution()

    claim.supersedes = candidate.id
    return Resolution(superseded=candidate)
