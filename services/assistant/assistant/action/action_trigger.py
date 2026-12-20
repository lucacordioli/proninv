"""Not a box -- the composition of three.

The action diagram's INTENT stage is three boxes (Commitment detector ->
Intent filter -> Skill router) where the recall diagram's is one (Recall
trigger). The shared spine has a single Trigger slot, so the three
compose into it here.

This is the one structural asymmetry between the paths that is real
rather than a gap in a drawing, and keeping it visible in its own named
module is better than hiding it inside one of the three boxes or
scattering it through `app.py`. Everything downstream of this point is
the same pipeline for both heads.
"""

from __future__ import annotations

from typing import Optional

from ..models import Intent, Situation
from .intent_filter import IntentFilter
from .skill_router import SkillRouter


class ActionTrigger:
    def __init__(self, detector, intent_filter: IntentFilter, router: SkillRouter) -> None:
        self.detector = detector
        self.intent_filter = intent_filter
        self.router = router

    def __call__(self, situation: Situation) -> Optional[Intent]:
        return self.router(self.intent_filter(self.detector(situation)))
