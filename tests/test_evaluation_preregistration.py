"""Tests for docs/EVALUATION-PREREGISTRATION.md: every pinned value equals what the code and data really hold, and the
file is clean public copy (no dashes, section signs, framing words or internal decision ids).

Values that need git-ignored data (the plant set, the blind labels) are checked only where that data exists; in a fresh
clone those two tests skip, and every code value is still checked."""

import hashlib
import re
from pathlib import Path

import pytest

from navigator.embeddings.build import framing_words
from navigator.evaluation import __main__ as m
from navigator.evaluation import controls, judge, judge_selection

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "EVALUATION-PREREGISTRATION.md"
PINNED = re.compile(r"^- (.+?): `([^`]+)`$", re.MULTILINE)


def part1() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("## Part 1")
    end = text.find("## Part 2", start)
    return text[start : end if end != -1 else None]


def pinned() -> dict[str, str]:
    values = PINNED.findall(part1())
    names = [name for name, _ in values]
    assert len(names) == len(set(names)), "a pinned name appears twice"
    return dict(values)


def lf_sha256(relative: str) -> str:
    """SHA-256 of a file with CRLF normalised to LF, so a Windows working copy and a clone agree."""
    return hashlib.sha256((ROOT / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_the_pinned_code_values_equal_the_code():
    values = pinned()
    sonnet, opus = (judge.PRICES_PER_MILLION[k] for k in ("claude-sonnet-5-5", "claude-opus-5-5"))
    expected = {
        "judge prompt version": judge.JUDGE_PROMPT_VERSION,
        "judge prompt fingerprint": judge.JUDGE_FINGERPRINT,
        "judge code sha256": lf_sha256("navigator/evaluation/judge.py"),
        "plant code sha256": lf_sha256("navigator/evaluation/controls.py"),
        "selection code sha256": lf_sha256("navigator/evaluation/judge_selection.py"),
        "effort": judge.EFFORT,
        "effort for the re-run": judge.EFFORT_HIGH,
        "output bound in tokens": str(m.JUDGE_MAX_TOKENS),
        "plant seed": str(controls.PLANT_SEED),
        "plants per metric": str(controls.PER_METRIC),
        "audition call cap": str(m.AUDITION_CAP),
        "audition dollar stop": f"{m.AUDITION_STOP:.2f}",
        "re-run call cap": str(m.AUDITION_CAP),
        "re-run dollar stop": f"{m.EFFORT_HIGH_STOP:.2f}",
        "price of claude-sonnet-5-5 per million tokens, input and output": f"{sonnet['input']:.2f} / {sonnet['output']:.2f}",
        "price of claude-opus-5-5 per million tokens, input and output": f"{opus['input']:.2f} / {opus['output']:.2f}",
    }
    assert {k: values.get(k) for k in expected} == expected
    assert set(values) == set(expected) | {"plant set fingerprint", "blind labels sha256"}


def test_the_plant_set_fingerprint_equals_the_plants_built_from_the_data():
    if not (ROOT / "data" / "chunks").exists():
        pytest.skip("frozen chunks not present (fresh clone)")
    _, plants = m.audition_items()
    assert pinned()["plant set fingerprint"] == controls.plant_set_fingerprint(plants)


def test_the_labels_sha256_equals_the_saved_labels():
    if not judge_selection.LABELS_FILE.exists():
        pytest.skip("the private labels file is not present (fresh clone)")
    assert pinned()["blind labels sha256"] == hashlib.sha256(judge_selection.LABELS_FILE.read_bytes()).hexdigest()


def test_the_document_is_clean_public_copy():
    text = DOC.read_text(encoding="utf-8")
    for character in (chr(0x2014), chr(0x2013), chr(0xA7)):
        assert character not in text
    assert framing_words(text) == []
    assert not re.search(r"\b(?:[MPSRD]\d*|RV\d)-[A-Z0-9]\b", text), "an internal decision id"
