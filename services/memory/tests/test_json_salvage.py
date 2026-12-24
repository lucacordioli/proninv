"""A local model's reply cut off mid-way (2026-09-19, Gemma 3 4B stopping
inside a string) is salvaged: the open string and brackets are closed, a
dangling key or half value is dropped, and the page keeps what was said."""

import json

from memory.wiki.fold import Folder, _salvage_json
from test_wiki_fold import calls, episode  # noqa: F401 - fixtures


def test_an_open_string_is_closed_and_the_text_kept() -> None:
    out = _salvage_json('{\n  "summary": "The lecture covered Asphalt 8, the Gauntlet mode and')
    assert json.loads(out) == {"summary": "The lecture covered Asphalt 8, the Gauntlet mode and"}


def test_a_dangling_key_and_a_half_value_are_dropped() -> None:
    assert json.loads(_salvage_json('{"body": "the page", "kind": "conc')) == {"body": "the page", "kind": "conc"}
    assert json.loads(_salvage_json('{"body": "the page", "kind"')) == {"body": "the page"}
    assert json.loads(_salvage_json('{"body": "the page", "n": 1')) == {"body": "the page", "n": 1}
    assert json.loads(_salvage_json('{"pages": [{"subject": "a"}, {"subject": "b')) == {"pages": [{"subject": "a"}, {"subject": "b"}]}


def test_escaped_quotes_inside_the_open_string_are_understood() -> None:
    out = _salvage_json('{"summary": "she said \\"hello')
    assert json.loads(out) == {"summary": 'she said "hello'}


def test_no_object_means_nothing() -> None:
    assert _salvage_json("no json here") is None
    assert _salvage_json("{") is not None  # an empty object is the least it can be


def test_the_fold_keeps_a_summary_that_was_cut_off(calls) -> None:  # noqa: F811
    calls.reply = '{\n  "summary": "This excerpt presents a series of notifications about a race in Asphalt 8, with lap times and'
    summary = Folder(model="test/model").summarise_source(episode())
    assert summary is not None and summary.startswith("This excerpt presents a series of notifications about a race in Asphalt 8")
