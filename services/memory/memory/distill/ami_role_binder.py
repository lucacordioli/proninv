"""Real RoleBinder #1: AMI's own project-role data
(`corpusResources/meetings.xml`), architecture.md section 5's
"speaker -> project role" step, finally with real data behind it for
AMI-sourced experiments. QMSum has no comparable field (only free-text
speaker names, e.g. "Kirsty Williams AM" -- no structured role), so this
stays AMI-specific.

AMI's four scenario-meeting roles -- PM (Project Manager), ME (Marketing
Expert), UI (User Interface), ID (Industrial Designer) -- are declared
per `<meeting observation="...">` element, keyed by the same
single-letter agent code (`nxt_agent`) `AmiDataSource` already parses
from segment filenames. Only *scenario*-type meetings (observation ids
starting `IS`/`ES`/`TS`) carry `role=` at all -- AMI's non-scenario
("naturally occurring") meetings, like the `EN2001a` used elsewhere in
this codebase's tests, have speaker entries with no `role` attribute,
since there was no assigned project role to record.

The letter-to-role mapping is not fixed globally -- the same person's
role stays consistent across their meetings, but which letter/channel
they're recorded under can differ meeting to meeting (verified directly
against `meetings.xml`: `global_name="MIO016"` keeps `role="ID"` across
several meetings while its `nxt_agent` letter shifts). So this binder is
deliberately scoped to one `meeting_id`, the same way `AmiDataSource`
itself is constructed with a single `meeting_id` rather than aggregating
across meetings.

Requires data/download.sh to have been run -- data/raw is gitignored and
not part of this repo.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from memory.models import Claim


class AmiRoleBinder:
    def __init__(self, meeting_id: str, root: Optional[Path] = None) -> None:
        self.meeting_id = meeting_id
        self.root = root or Path(os.environ.get("MEMORY_AMI_DIR", "/data/raw/ami"))
        self._role_by_agent = self._load_role_map()

    def bind(self, claim: Claim) -> Claim:
        if claim.speaker and claim.speaker in self._role_by_agent:
            claim.role = self._role_by_agent[claim.speaker]
        return claim

    def _load_role_map(self) -> dict[str, str]:
        path = self.root / "corpusResources" / "meetings.xml"
        if not path.exists():
            return {}

        for meeting in ET.parse(path).getroot():
            if meeting.tag != "meeting" or meeting.attrib.get("observation") != self.meeting_id:
                continue
            roles: dict[str, str] = {}
            for speaker in meeting:
                if speaker.tag != "speaker":
                    continue
                agent = speaker.attrib.get("nxt_agent")
                role = speaker.attrib.get("role")
                if agent and role:
                    roles[agent] = role
            return roles

        return {}
