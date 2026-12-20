"""The **When addressed** initiative policy (scenario P3 of
`validation/SCENARIOS.md`): one policy of the *Queue + pause gate* box
(assistant-architecture.svg; architecture.md section 8, "one at a time").

A card nobody asked for is shown only when the words it was made for name
the person. A card for a moment that does not is held until its lifetime ends
and is then dropped by the queue as any expired card: it is not kept alive,
and no key brings it up.

**What "addressed by name" is here, and its limits.** One of the person's
names as a whole word, any case, in a line that is not the person's own (a
transcript line is `you: ...` for their microphone; anything else was heard
or seen). So a mention ("Leonardo said ...") counts as being addressed, and a
name the transcriber misheard ("Gianardo") does not.

**The words the card was made for** are its intent's: `payload["heard"]`
when the core kept what was heard beside a rewritten question, else the
intent's transcript.

Setting, read in `register`: `ASSISTANT_ADDRESSED_NAMES`, the names the
person is addressed by, comma-separated ("Leonardo, Leo"). Empty: there is
nobody to listen for, the policy holds nothing and says so once.

Asked first (`before="study_hold"`): its answer about a card never changes,
so a card it will never let through is not kept alive by a policy after it.
"""

from __future__ import annotations

import logging
import os
import re

from assistant.extension_api import Decision, InitiativeContext

logger = logging.getLogger(__name__)

_OWN_LINE = re.compile(r"^\s*you\s*:", re.IGNORECASE)


class WhenAddressed:
    name = "when_addressed"

    def __init__(self, names: list[str]) -> None:
        self.names = [name for name in (n.strip() for n in names) if name]
        self._named = re.compile(r"\b(?:" + "|".join(re.escape(name) for name in self.names) + r")\b", re.IGNORECASE) if self.names else None

    def addressed(self, words: str) -> bool:
        """Whether a line someone else said, or one on the screen, names the person."""
        return any(self._named.search(line) for line in (words or "").splitlines() if not _OWN_LINE.match(line))

    def decide(self, ctx: InitiativeContext) -> Decision:
        if self._named is None:
            return Decision.passes()
        words = ctx.intent.payload.get("heard") or ctx.intent.situation.recent_transcript
        if self.addressed(words):
            return Decision.passes()
        return Decision.hold("the person was not addressed by name")


def register(api) -> None:
    policy = WhenAddressed(os.environ.get("ASSISTANT_ADDRESSED_NAMES", "").split(","))
    if not policy.names:
        logger.warning("when_addressed: ASSISTANT_ADDRESSED_NAMES is empty; there is no name to listen for and the policy holds nothing")
    api.register_policy(policy, before="study_hold")
