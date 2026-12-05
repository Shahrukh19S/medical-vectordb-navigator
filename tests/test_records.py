"""Offline tests for the shared record helpers and the git-ignore rules that keep corpus data private."""

# subprocess: ask git itself whether a path is ignored (the real rule, not a re-reading of .gitignore)
import subprocess

# pytest: parametrised planted-leak cases
import pytest

# navigator: PROJECT_ROOT for the git checks
import navigator

# the module under test
from navigator import records


@pytest.mark.parametrize(
    "planted, leak",
    [
        ("contact: someone@example.org", "email"),
        ("0000-0002-1825-0097", "orcid"),
        ("https://orcid.org/0000-0002-1825-0097", "orcid"),
        ("C:\\Users\\someone\\project", "local path"),
        ("pcsk_secret", "api key"),
    ],
)
def test_leak_scan_catches_each_planted_pattern(planted, leak):
    assert leak in records.scan_for_leaks(planted)


@pytest.mark.parametrize(
    "clean",
    [
        "10.1371/journal.pbio.0000005",  # a DOI
        "https://creativecommons.org/licenses/by/4.0/",  # a licence URL
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC176545/",  # a PMC link
        "ISSN 1544-9173",  # an ISSN is two groups, not an ORCID
        "Smith J, Doe A",  # author names are allowed (CC attribution needs them)
    ],
)
def test_manifest_values_are_not_false_leaks(clean):
    assert records.scan_for_leaks(clean) == []


def test_write_refuses_to_overwrite_without_flag(tmp_path):
    path = tmp_path / "m.json"
    records.write_record({"a": 1}, path, overwrite=False)
    with pytest.raises(records.RecordError):
        records.write_record({"a": 2}, path, overwrite=False)
    records.write_record({"a": 2}, path, overwrite=True)
    assert '"a": 2' in path.read_text(encoding="utf-8")


def test_leaking_record_is_not_written(tmp_path):
    path = tmp_path / "m.json"
    with pytest.raises(records.RecordError):
        records.write_record({"email": "someone@example.org"}, path, overwrite=False)
    assert not path.exists()


def test_same_data_gives_identical_bytes_whatever_the_key_order(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    records.write_record({"b": 1, "a": [1, 2]}, first, overwrite=False)
    records.write_record({"a": [1, 2], "b": 1}, second, overwrite=False)
    assert first.read_bytes() == second.read_bytes()
    assert b"\r\n" not in first.read_bytes()  # LF on every platform


def test_custom_error_class_is_raised(tmp_path):
    class MyError(Exception):
        pass

    path = tmp_path / "m.json"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(MyError):
        records.write_record({}, path, overwrite=False, error_cls=MyError)


@pytest.mark.parametrize(
    "path",
    [
        "data/pool/x.json",
        "data/raw/PMC1.xml",
        "data/cache/host/a.bin",
        "data/runs/gate_run1.json",
        # article text and chunks carry full article text, so they must never be committable
        "data/text/articles.jsonl",
        "data/chunks/chunks.jsonl",
        "data/evaluation/blind_labels.json",
        "data/evaluation/audition_ledger.jsonl",
    ],
)
def test_corpus_data_folders_are_git_ignored(path):
    # check=False: exit code 0 means "ignored", 1 means "not ignored"; we assert on it ourselves.
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=navigator.PROJECT_ROOT, check=False)
    assert result.returncode == 0, f"{path} is not git-ignored"


def test_manifest_folder_is_not_ignored():
    result = subprocess.run(
        ["git", "check-ignore", "-q", "manifest/manifest.json"], cwd=navigator.PROJECT_ROOT, check=False
    )
    assert result.returncode == 1  # the manifest must be committable


def test_allowlisted_study_name_passes_but_a_real_email_beside_it_is_caught():
    # "Di@bet.es" is a study name in article titles, not an address; a real email in the same text still fails.
    assert records.scan_for_leaks("The Di@bet.es Study; the di@bet.es cohort") == []
    assert records.scan_for_leaks("The Di@bet.es Study, contact someone@example.org") == ["email"]


def test_a_write_once_record_is_refused_without_advising_a_flag(tmp_path):
    """A sealed or chained record is never replaced, so its refusal must not suggest --overwrite."""
    import pytest

    from navigator.records import RecordError, write_once, write_record

    path = tmp_path / "seal.json"
    write_once({"a": 1}, path)
    with pytest.raises(RecordError) as refused:
        write_once({"a": 2}, path)
    assert "written once and never replaced" in str(refused.value) and "--overwrite" not in str(refused.value)
    assert path.read_text(encoding="utf-8") == '{\n  "a": 1\n}\n'
    # a re-measurable record keeps its advice: there the flag is real
    with pytest.raises(RecordError, match="--overwrite"):
        write_record({"a": 2}, path, False)


def test_answer_key_commands_write_once_except_the_sample():
    """Every answer-key writer that can never replace its file uses write_once (only `sample` has --overwrite)."""
    import re
    from pathlib import Path

    import navigator.answer_key.__main__ as cli

    source = Path(cli.__file__).read_text(encoding="utf-8")
    calls = re.findall(r"write_record\(([^()]*(?:\([^()]*\)[^()]*)*)\)", source)
    assert calls and all("overwrite" in args for args in calls)
    # the rule, not a count: every overwritable write is the sample's (the only command with a real --overwrite)
    assert len(calls) == 2 and all("sample_file" in args or "plant_file" in args for args in calls)
    assert "write_once(" in source
