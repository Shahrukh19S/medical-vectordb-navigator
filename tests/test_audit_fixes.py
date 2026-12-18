"""Error paths fixed at the pre-publish code review, one test each.

Each test feeds the failure the fix is for and checks the outcome a reader sees:
- a Space build that stops part-way leaves no half-written folder that could be uploaded;
- the two analysis tabs turn ANY failure to read their records into a message, so the local page still starts;
- a passage-splitting error in the chunk commands ends in the documented `STOP:` line and exit status 2;
- the probe reads an article whose journal field is null without crashing.
"""

# json: a malformed record for the dashboard; pytest: raises and monkeypatch
import json

import pytest

# The Space test reuses the minimal fake project of the Space-bundle tests (the tests folder is on the import path).
from test_ui_space_bundle import TEST_URL, fake_project

from navigator.chunks import __main__ as chunks_cli
from navigator.chunks.split import SplitError
from navigator.corpus import probe
from navigator.corpus.fetch import FetchError
from navigator.evaluation import results_tab
from navigator.operations import dashboard
from navigator.ui import space_bundle as sb


def test_a_space_build_that_stops_part_way_leaves_no_folder(tmp_path):
    root = fake_project(tmp_path)
    # The last file in the build order, so several files are already written when the build stops.
    (root / "results/retrieval_scores_main.json").unlink()
    out = tmp_path / "out"
    with pytest.raises(sb.BundleError, match="retrieval_scores_main.json is missing"):
        sb.build(out, root, TEST_URL)
    assert not out.exists()


class UnexpectedFailure(Exception):
    """A failure kind the tab guards do not name (as the key loader's refusal is)."""


def test_the_results_tab_turns_any_failure_into_a_message():
    def build() -> str:
        raise UnexpectedFailure("the passages differ from the frozen ones")

    text = results_tab._safe(build, "answers")
    assert text.startswith("The answers section could not be read") and "UnexpectedFailure" in text


def test_the_cost_tab_turns_a_record_that_is_not_a_dict_into_a_message(tmp_path):
    path = tmp_path / dashboard.RECORD_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(["not", "a", "record"]), encoding="utf-8")
    shown = dashboard.sections(tmp_path)
    assert len(shown) == 1 and shown[0].startswith("The measurement record could not be read")


def test_a_splitting_error_in_the_chunk_commands_is_a_stop_line(monkeypatch, capsys):
    def window(context, overwrite):
        raise SplitError("one word is over the budget")

    monkeypatch.setattr(chunks_cli, "load_context", lambda: None)
    monkeypatch.setattr(chunks_cli, "window", window)
    assert chunks_cli.main(["window"]) == 2
    assert "STOP: one word is over the budget" in capsys.readouterr().out


def test_the_probe_reads_an_article_with_a_null_journal(monkeypatch):
    def no_versions(fetcher, pmcid):
        raise FetchError("offline and not cached")

    monkeypatch.setattr(probe.sources, "list_versions", no_versions)
    entry = probe.probe_article(None, "PMC1", {"journalInfo": {"journal": None}, "pubYear": "2020"})
    assert entry["core"]["journal"] is None and "versions_error" in entry
