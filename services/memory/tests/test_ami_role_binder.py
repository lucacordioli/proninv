from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from memory.distill.ami_role_binder import AmiRoleBinder
from memory.models import Claim

T0 = datetime(2026, 8, 22, tzinfo=timezone.utc)

_FIXTURE_MEETINGS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<nite:root nite:id="meet.00" xmlns:nite="http://nite.sourceforge.net/">
   <meeting nite:id="meet_1" type="scenario" observation="IS1000a" name="AMI scenario meeting">
      <speaker nite:id="IS1000a_4" nxt_agent="D" global_name="MIO016" role="ID"/>
      <speaker nite:id="IS1000a_2" nxt_agent="B" global_name="MIO082" role="PM"/>
      <speaker nite:id="IS1000a_1" nxt_agent="A" global_name="FIE081" role="ME"/>
      <speaker nite:id="IS1000a_3" nxt_agent="C" global_name="MIO050" role="UI"/>
   </meeting>
   <meeting nite:id="meet_188" type="nonscenario" observation="EN2001a" name="AMI hub non-scenario meeting">
      <speaker nite:id="EN2001a_4" nxt_agent="A" global_name="MEE068"/>
      <speaker nite:id="EN2001a_2" nxt_agent="B" global_name="FEO066"/>
   </meeting>
</nite:root>
"""


def _write_fixture(tmp_path: Path) -> Path:
    resources = tmp_path / "corpusResources"
    resources.mkdir(parents=True)
    (resources / "meetings.xml").write_text(_FIXTURE_MEETINGS_XML)
    return tmp_path


def _claim(speaker: str | None) -> Claim:
    return Claim(episode_id=uuid4(), text="irrelevant", speaker=speaker, timestamp=T0)


def test_binds_the_correct_role_for_a_known_scenario_speaker(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    binder = AmiRoleBinder(meeting_id="IS1000a", root=root)

    claim = binder.bind(_claim("B"))

    assert claim.role == "PM"


def test_binds_different_speakers_to_different_roles(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    binder = AmiRoleBinder(meeting_id="IS1000a", root=root)

    assert binder.bind(_claim("A")).role == "ME"
    assert binder.bind(_claim("C")).role == "UI"
    assert binder.bind(_claim("D")).role == "ID"


def test_a_nonscenario_meetings_speakers_have_no_role_data(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    binder = AmiRoleBinder(meeting_id="EN2001a", root=root)

    claim = binder.bind(_claim("A"))

    assert claim.role is None


def test_an_unknown_speaker_code_is_left_unbound(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    binder = AmiRoleBinder(meeting_id="IS1000a", root=root)

    claim = binder.bind(_claim("Z"))

    assert claim.role is None


def test_a_claim_with_no_speaker_is_left_unbound(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    binder = AmiRoleBinder(meeting_id="IS1000a", root=root)

    claim = binder.bind(_claim(None))

    assert claim.role is None


def test_an_unknown_meeting_id_has_no_roles_at_all(tmp_path: Path) -> None:
    root = _write_fixture(tmp_path)
    binder = AmiRoleBinder(meeting_id="does-not-exist", root=root)

    assert binder.bind(_claim("B")).role is None


def test_a_missing_meetings_xml_degrades_gracefully(tmp_path: Path) -> None:
    binder = AmiRoleBinder(meeting_id="IS1000a", root=tmp_path)  # no corpusResources/ at all
    assert binder.bind(_claim("B")).role is None


_REAL_AMI_ROOT = Path("/data/raw/ami")

pytestmark_real = pytest.mark.skipif(
    not _REAL_AMI_ROOT.exists(),
    reason="data/raw/ami not present -- run data/download.sh first",
)


@pytestmark_real
def test_real_corpus_binds_a_known_scenario_meetings_real_roles() -> None:
    binder = AmiRoleBinder(meeting_id="IS1000a", root=_REAL_AMI_ROOT)

    roles = {letter: binder.bind(_claim(letter)).role for letter in ["A", "B", "C", "D"]}

    assert set(roles.values()) == {"PM", "ME", "UI", "ID"}
