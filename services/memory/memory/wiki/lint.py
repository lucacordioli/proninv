"""**Lint** — the gist's third operation.

    "Look for: contradictions between pages, stale claims that newer
     sources have superseded, orphan pages with no inbound links,
     important concepts mentioned but lacking their own page, missing
     cross-references, data gaps."

Deterministic where it can be, so a lint result is a property of the
wiki rather than of a model's mood on a given run.

| Gist                                  | Check here                                         |
|---------------------------------------|----------------------------------------------------|
| contradictions between pages          | `contradiction` — **LLM-judged**, opt-in           |
| stale claims superseded by newer      | `stale` — a newer source mentions the subject, page does not cite it |
| orphan pages with no inbound links    | `orphan` — nothing links to it                     |
| concepts mentioned, lacking a page    | `dangling` — a link with no page                   |
| missing cross-references              | `missing-link` — body names another page's subject, no link to it; `unlinked` — links to nothing at all |
| data gaps                             | `gap` — **LLM-judged**: a page refers to something no source has told the wiki; `sourceless` — page cites nothing (mechanical) |

Five of the six are decided mechanically, and that is not a compromise:
whether a link resolves, or a page has inbound links or sources, is a
fact about the graph. An LLM asked those questions would only be a less
reliable way of reading the same files.

**Staleness is about sources, not clocks.** An earlier version flagged
any page untouched for thirty days, which is a fact about the calendar
and not about the wiki. The gist's check is whether a *newer source*
says something about the subject the page has not absorbed. That is
computable: a source page ingested after the page was last updated,
whose summary shares the page's subject vocabulary, that the page does
not cite. Usually it means routing missed the page; either way the page
may now be wrong.

**Contradictions are the exception, and need the model.** Whether two
pages assert incompatible things cannot be decided from structure. That
call is cached at `temperature=0` like every other one here, so a lint
run over an unchanged wiki reports the same findings. Only pairs that
plausibly relate are compared, and only up to `max_pairs` of them -- the
report says how many candidates were left unchecked, so a clean
contradiction section is never mistaken for a complete one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Optional

from .page import SourcePage, WikiPage, keywords, mentions

Kind = Literal["contradiction", "gap", "stale", "orphan", "dangling", "missing-link", "unlinked", "sourceless"]
KINDS: tuple[Kind, ...] = ("contradiction", "gap", "stale", "dangling", "missing-link", "orphan", "unlinked", "sourceless")

# Comparing every pair is quadratic; most pairs share nothing. Only pages
# that link to each other or share subject vocabulary are candidates.
DEFAULT_MAX_PAIRS = 40
# Overlap as a RATIO of the shorter subject, not an absolute count.
# Subjects are short phrases — "the deploy window" and "the deploy
# schedule" share exactly one non-stopword, and requiring two meant the
# two pages most likely to contradict were never compared.
_MIN_SUBJECT_OVERLAP = 0.5


@dataclass
class Finding:
    kind: Kind
    slug: str
    subject: str
    detail: str


@dataclass
class LintReport:
    findings: list[Finding] = field(default_factory=list)
    pages_checked: int = 0
    sources_checked: int = 0
    pairs_compared: int = 0
    pairs_skipped: int = 0   # candidate pairs beyond max_pairs -- unchecked, not clean
    contradictions_checked: bool = False
    # The gist's second lint job: "suggesting new questions to
    # investigate and new sources to look for". Filled by the store when
    # a folder is available; None when the model was not asked.
    suggested_questions: Optional[list[str]] = None
    suggested_sources: Optional[list[str]] = None

    def of_kind(self, kind: Kind) -> list[Finding]:
        return [f for f in self.findings if f.kind == kind]

    def counts(self) -> dict[str, int]:
        return {kind: len(self.of_kind(kind)) for kind in KINDS if self.of_kind(kind)}

    def __len__(self) -> int:
        return len(self.findings)


def lint(
    pages: list[WikiPage],
    sources: Optional[list[SourcePage]] = None,
    now: Optional[datetime] = None,
    folder=None,
    max_pairs: int = DEFAULT_MAX_PAIRS,
) -> LintReport:
    now = now or datetime.now(timezone.utc)
    sources = sources or []
    report = LintReport(pages_checked=len(pages), sources_checked=len(sources))

    if folder is not None:
        report.contradictions_checked = True
        candidates = _candidate_pairs(pages)
        checked, skipped = candidates[:max_pairs], candidates[max_pairs:]
        report.pairs_compared, report.pairs_skipped = len(checked), len(skipped)
        report.findings.extend(_contradictions(checked, folder))

    by_slug = {p.slug: p for p in pages}
    inbound: dict[str, int] = {p.slug: 0 for p in pages}
    for page in pages:
        for slug in page.links:
            if slug in inbound:
                inbound[slug] += 1

    for page in pages:
        report.findings.extend(_stale(page, sources))
        missing = _missing_links(page, pages)
        report.findings.extend(missing)

        for slug in page.links:
            if slug not in by_slug:
                report.findings.append(
                    Finding(
                        "dangling",
                        page.slug,
                        page.subject,
                        f"links to `{slug}`, which has no page — a concept mentioned "
                        f"but never written up",
                    )
                )

        if len(pages) > 1 and inbound.get(page.slug, 0) == 0:
            report.findings.append(
                Finding("orphan", page.slug, page.subject, "no other page links here")
            )

        # `unlinked` is the weak signal; when the strong one already names
        # what the page should link to, repeating it is noise.
        if len(pages) > 1 and not page.links and not missing:
            report.findings.append(
                Finding("unlinked", page.slug, page.subject, "links to nothing")
            )

        if not page.sources:
            report.findings.append(
                Finding("sourceless", page.slug, page.subject, "cites no source"),
            )

    return report


def _stale(page: WikiPage, sources: list[SourcePage]) -> list[Finding]:
    """A newer source mentions this page's subject and the page does not
    cite it: the page may state something that source has superseded."""
    subject_keys = keywords(page.subject)
    if not subject_keys:
        return []
    out: list[Finding] = []
    for source in sources:
        if page.cites(source.episode_id):
            continue
        when = source.ingested or source.start
        if page.updated is None or when is None or when <= page.updated:
            continue
        if mentions(subject_keys, keywords(source.summary)):
            out.append(
                Finding(
                    "stale",
                    page.slug,
                    page.subject,
                    f"newer source `{source.label}` ({source.episode_id}) mentions this "
                    f"subject but the page does not cite it",
                )
            )
    return out


def _missing_links(page: WikiPage, pages: list[WikiPage]) -> list[Finding]:
    """The gist's "missing cross-references": this page's body names
    another page's subject and does not link to it. Mechanical -- the
    same keyword-overlap test the staleness check uses -- so it needs no
    model call and is a property of the wiki, not of a run."""
    body_keys = keywords(page.body)
    if not body_keys:
        return []
    out: list[Finding] = []
    for other in pages:
        if other.slug == page.slug or other.slug in page.links:
            continue
        if mentions(keywords(other.subject), body_keys):
            out.append(
                Finding(
                    "missing-link",
                    page.slug,
                    page.subject,
                    f"mentions **{other.subject}** (`{other.slug}`) but does not link to it",
                )
            )
    return out


def _candidate_pairs(pages: list[WikiPage]) -> list[tuple[WikiPage, WikiPage]]:
    """Pages worth comparing: linked to each other, or sharing enough
    subject vocabulary that they are plausibly about the same thing."""
    pairs: list[tuple[WikiPage, WikiPage]] = []
    seen: set[tuple[str, str]] = set()

    for i, a in enumerate(pages):
        for b in pages[i + 1 :]:
            key = tuple(sorted((a.slug, b.slug)))
            if key in seen:
                continue
            linked = b.slug in a.links or a.slug in b.links
            ka, kb = keywords(a.subject), keywords(b.subject)
            smaller = min(len(ka), len(kb)) or 1
            overlap = len(ka & kb) / smaller
            if linked or overlap >= _MIN_SUBJECT_OVERLAP:
                seen.add(key)  # type: ignore[arg-type]
                pairs.append((a, b))
    return pairs


def _contradictions(pairs: list[tuple[WikiPage, WikiPage]], folder) -> list[Finding]:
    findings: list[Finding] = []
    for a, b in pairs:
        verdict = folder.contradiction(a.subject, a.body, b.subject, b.body)
        if verdict is None or not verdict.contradicts:
            continue
        findings.append(
            Finding(
                "contradiction",
                a.slug,
                a.subject,
                f"disagrees with **{b.subject}** (`{b.slug}`): {verdict.detail}",
            )
        )
    return findings


def render(report: LintReport) -> str:
    head = f"{report.pages_checked} pages, {report.sources_checked} sources checked"
    if report.contradictions_checked:
        head += f"; {report.pairs_compared} page pairs compared for contradictions"
        if report.pairs_skipped:
            head += f", **{report.pairs_skipped} candidate pairs left unchecked** (over the pair cap)"
    else:
        head += "; contradictions not checked"
    if not report.findings:
        lines = ["# Lint", "", f"{head}. Nothing to report.", ""]
    else:
        lines = ["# Lint", "", f"{head}. {len(report)} finding(s).", ""]
        for kind in KINDS:
            group = report.of_kind(kind)
            if not group:
                continue
            lines += [f"## {kind}", ""]
            lines += [f"- **{f.subject}** (`{f.slug}`) — {f.detail}" for f in group]
            lines.append("")
    if report.suggested_questions is not None or report.suggested_sources is not None:
        lines += ["## suggestions", ""]
        lines += [f"- question: {q}" for q in report.suggested_questions or []]
        lines += [f"- source: {q}" for q in report.suggested_sources or []]
        if not (report.suggested_questions or report.suggested_sources):
            lines.append("- (none)")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
