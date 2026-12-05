"""Shared helpers for every committed record: a leak scan and a write that never overwrites a measurement.

Two rules protect anything this project writes into `results/` or `manifest/`:
- No secrets or personal data: a record is scanned for API keys, service hosts, local paths, email
  addresses and ORCID identifiers BEFORE it is written; any hit aborts the write.
- No silent overwrite: an existing record is a measurement; replacing it needs an explicit `overwrite`, and a
  write-once record (`write_once`) can never be replaced at all.

Both the Pinecone smoke script and the corpus pipeline import these, so the rules live in one place.
"""

# json: serialise records deterministically (sorted keys, fixed indent) so identical data gives identical bytes
import json

# re: the leak patterns below are regular expressions
import re

# pathlib.Path: type of the destination path
from pathlib import Path

# Patterns that must NOT appear in a finished record. Checked before writing; any hit aborts the write.
LEAK_PATTERNS = {
    # Pinecone keys start "pcsk_"; the judge's provider keys start with "sk", a dash and "ant", a dash. The second
    # prefix is joined from pieces so this file never holds the literal a secrets scan looks for.
    "api key": re.compile("pcsk_|" + "sk" + "-ant-"),
    "pinecone host": re.compile(r"pinecone\.io"),
    "service host": re.compile(r"\bsvc\."),
    # A drive letter not preceded by another letter: "C:\..." is a path, but the "s:/" inside "https://" is not.
    "local path": re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|/(?:Users|home)/"),
    # Authors' emails appear inside article XML; a manifest or fixture must never carry one.
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    # ORCID iDs (four groups of four, last character may be X) identify individual researchers.
    "orcid": re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b|orcid\.org", re.IGNORECASE),
}


class RecordError(Exception):
    """A record was not written: it already exists (no overwrite) or it contains a leak."""


# Exact strings that look like a leak but are public names, removed before scanning. Each entry is a reviewed
# exception with its evidence; the list stays short and never holds a pattern, only literal text.
# - "Di@bet.es": the name of a Spanish national diabetes cohort study, written that way in article titles
#   (5 type 2 diabetes pool titles on 2026-11-04, for example PMC4076325). It is not an email address.
LEAK_ALLOWLIST = ("Di@bet.es", "di@bet.es")


def scan_for_leaks(serialised: str) -> list[str]:
    """Return the names of every leak pattern found in serialised text (empty list = clean)."""
    for allowed in LEAK_ALLOWLIST:
        serialised = serialised.replace(allowed, "")
    return [name for name, pattern in LEAK_PATTERNS.items() if pattern.search(serialised)]


def serialise(record: dict | list) -> str:
    """Serialise a record the one way every writer uses: sorted keys, 2-space indent, trailing newline.

    Sorting the keys makes the bytes depend only on the data, never on insertion order, which is what lets a
    re-run be compared byte for byte.
    """
    return json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_text(text: str, path: Path, overwrite: bool, error_cls: type[Exception] = RecordError) -> None:
    """Write `text` to `path` after the leak scan, refusing to replace an existing file unless `overwrite`.

    `error_cls` lets a caller keep its own exception type (the smoke script raises `SmokeError`), so moving
    these helpers here changed no caller's behaviour.
    """
    if path.exists() and not overwrite:
        raise error_cls(f"{path.name} already exists; pass --overwrite to replace this measurement")
    leaks = scan_for_leaks(text)
    if leaks:
        raise error_cls(f"{path.name} not written: it contains {', '.join(leaks)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": the same bytes on Windows and Linux, so checksums and byte comparisons agree everywhere
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_record(record: dict | list, path: Path, overwrite: bool, error_cls: type[Exception] = RecordError) -> None:
    """Serialise `record` as JSON and write it through `write_text` (leak scan + overwrite refusal)."""
    write_text(serialise(record), path, overwrite, error_cls)


def write_once(record: dict | list, path: Path, error_cls: type[Exception] = RecordError) -> None:
    """Write a record that no command may ever replace (a seal, a chained record, a reviewer file).

    `write_record` with overwrite=False refuses too, but its message advises "--overwrite", a flag that
    exists only on commands allowed to re-measure. For a write-once record that advice is wrong twice over:
    no such flag works, and replacing a sealed record is exactly what must not happen. So the refusal here
    says what is true and names no flag.
    """
    if path.exists():
        raise error_cls(f"{path.name} already exists: this record is written once and never replaced")
    write_record(record, path, False, error_cls)
