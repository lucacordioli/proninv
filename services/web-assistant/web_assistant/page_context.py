"""**Context and memory access**, responsibility 1 of the architectural model
(the architectural model figure of the paper; docs/architecture/services/web-assistant.md),
for the web instance: what ProNInv does with captured speech, screen text and
the wiki (architecture.md sections 5 to 7), done here with pages and a profile.

An *observation* is one page as the host script saw it: its URL, its named
regions (an element with `data-region`), its form fields, and when. Each keeps
its source and time. Personal memory is the person's profile.

*Evidence* is a region or a profile entry, named by an id that stays
("/policy#cancellation", "profile:email"); its *version* is the hash of its
text. `versions(ids)` is what the core's lifecycle ledger asks before a
candidate is presented as valid and before an approval executes, where ProNInv
answers with the versions of memory claims.
"""

from __future__ import annotations

import hashlib
import threading
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, Field


class Link(BaseModel):
    label: str
    url: str


class Region(BaseModel):
    """A named part of a page: `id` is its `data-region`, unique in the page.
    Its links are part of what it says: a link that leads elsewhere is a
    changed region."""

    id: str
    text: str
    links: list[Link] = []

    def said(self) -> str:
        return self.text + "".join(f"\n[{link.label}]({link.url})" for link in self.links)


class FormField(BaseModel):
    name: str
    label: str = ""
    value: str = ""
    required: bool = False


class PageObservation(BaseModel):
    """One page, as loaded or as it changed."""

    url: str
    title: str = ""
    regions: list[Region] = []
    fields: list[FormField] = []
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def path(self) -> str:
        return urlsplit(self.url).path or "/"

    def text(self) -> str:
        """Everything read on the page, as one text."""
        return "\n".join(r.said() for r in self.regions)


def version_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class PageContext:
    """The pages seen in this session, the latest state of each, and the profile."""

    def __init__(self, profile: Optional[dict[str, str]] = None) -> None:
        self._lock = threading.Lock()
        self._pages: dict[str, PageObservation] = {}     # path -> its latest observation
        self._order: list[str] = []                      # paths in the order first visited
        self.profile: dict[str, str] = dict(profile or {})
        self.current: Optional[PageObservation] = None
        self.searches = 0

    def observe(self, observation: PageObservation) -> bool:
        """Keeps the observation. True when what is read on that page changed
        (or the page is new): the moment the 'page settled' timer starts from."""
        with self._lock:
            before = self._pages.get(observation.path)
            changed = before is None or before.text() != observation.text() or before.fields != observation.fields
            if before is None:
                self._order.append(observation.path)
            self._pages[observation.path] = observation
            self.current = observation
            return changed

    def page(self, path: str) -> Optional[PageObservation]:
        return self._pages.get(path)

    def _evidence(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for path in self._order:
            page = self._pages[path]
            for region in page.regions:
                found[f"{path}#{region.id}"] = {"id": f"{path}#{region.id}", "text": region.text, "subject": page.title,
                                                "type": "page", "url": page.url, "timestamp": page.at.isoformat(),
                                                "links": [link.url for link in region.links], "said": region.said()}
        for key, value in self.profile.items():
            found[f"profile:{key}"] = {"id": f"profile:{key}", "text": value, "subject": key, "type": "profile"}
        return found

    def evidence(self, evidence_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._evidence().get(evidence_id)

    def search(self, words: str = "") -> list[dict[str, Any]]:
        """Every region of every visited page and every profile entry, the
        ones sharing most words with `words` first. No model call."""
        asked = {w for w in words.lower().split() if len(w) > 2}
        with self._lock:
            self.searches += 1
            found = list(self._evidence().values())
        return sorted(found, key=lambda e: -len(asked & set(str(e["text"]).lower().split())))

    def versions(self, ids: list[str]) -> dict[str, str]:
        """The version each named piece of evidence has now; one that is gone
        (the region is no longer on its page) is left out, which the ledger
        reads as changed."""
        with self._lock:
            held = self._evidence()
        return {i: version_of(str(held[i].get("said", held[i]["text"]))) for i in ids if i in held}
