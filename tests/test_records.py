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
