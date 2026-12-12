"""Tests for docs/EVALUATION-PREREGISTRATION.md: every pinned value equals what the code and data really hold, part 1
is byte for byte the text first committed, and the file is clean public copy (no dashes, section signs, framing words or
internal decision ids).

Values that need git-ignored data (the plant set, the blind labels) are checked only where that data exists; in a fresh
clone those two tests skip, and every code value is still checked. The key fingerprints are read from the committed key
report, so no test opens either key (the held-out key is opened only by its one gated load)."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from navigator.answer_key.key_loader import CHUNKS_FINGERPRINT
from navigator.embeddings.build import framing_words
from navigator.embeddings.significance import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
from navigator.evaluation import __main__ as m
from navigator.evaluation import answers, controls, judge, judge_selection, review
from navigator.generation import prompt, providers
from navigator.generation.__main__ import CHOSEN_SETUP

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "EVALUATION-PREREGISTRATION.md"
PINNED = re.compile(r"^- (.+?): `([^`]+)`$", re.MULTILINE)

# The file as first committed, before the audition: its length in bytes and SHA-256 (line endings normalised to LF).
# Part 2 is only ever appended, so the current file must begin with exactly these bytes.
FIRST_COMMIT_LENGTH = 9905
FIRST_COMMIT_SHA256 = "749a8c2a7ff86a73068b4648b276ae7914267e26ffa528d76370a9dec7e596e5"


def lf_text() -> bytes:
    """The document's bytes with CRLF normalised to LF (a Windows working copy and a clone agree)."""
    return DOC.read_bytes().replace(b"\r\n", b"\n")


def part1() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("## Part 1")
    end = text.find("## Part 2", start)
    return text[start : end if end != -1 else None]


def part2() -> str:
    text = DOC.read_text(encoding="utf-8")
    return text[text.index("## Part 2") :]


def pinned_in(section: str) -> dict[str, str]:
    values = PINNED.findall(section)
    names = [name for name, _ in values]
    assert len(names) == len(set(names)), "a pinned name appears twice"
    return dict(values)


def pinned() -> dict[str, str]:
    return pinned_in(part1())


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


def test_part_1_is_unchanged_since_it_was_first_committed():
    text = lf_text()
    assert len(text) > FIRST_COMMIT_LENGTH, "part 2 must be appended after part 1"
    assert hashlib.sha256(text[:FIRST_COMMIT_LENGTH]).hexdigest() == FIRST_COMMIT_SHA256
    # What follows the first commit's bytes is the appended part 2, after one blank line.
    assert text[FIRST_COMMIT_LENGTH:].startswith(b"\n## Part 2")


def test_the_part_2_pinned_values_equal_the_code_and_the_committed_records():
    def record(name: str) -> dict:
        return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))

    key_files = record("key_report.json")["key_files"]
    expected = {
        "locked judge": record("evaluation_judge_selection.json")["winner"],
        "judge prompt fingerprint in use": judge.JUDGE_FINGERPRINT,
        "gradings per answer": str(m.GRADINGS_PER_ANSWER),
        "main grading call cap": str(m.GRADING_CAP),
        "main grading dollar stop": f"{m.GRADING_STOP:.2f}",
        "held-out grading call cap": str(m.HELDOUT_GRADING_CAP),
        "held-out grading dollar stop": f"{m.HELDOUT_GRADING_STOP:.2f}",
        "main key fingerprint": key_files["main"]["fingerprint"],
        "held-out key fingerprint": key_files["heldout"]["fingerprint"],
        "chunks fingerprint": CHUNKS_FINGERPRINT,
        "retrieval seal sha256": record("retrieval_seal.json")["body_sha256"],
        "search setup": CHOSEN_SETUP,
        "answer model": providers.VERTEX.model,
        "answer model temperature": str(providers.VERTEX.settings["temperature"]),
        "answer model thinking level": providers.VERTEX.settings["thinking_level"],
        "answer prompt version": prompt.PROMPT_VERSION,
        "answer prompt fingerprint": prompt.PROMPT_FINGERPRINT,
        "main answer call cap": str(answers.MAIN_CALL_CAP),
        "bootstrap resamples": str(BOOTSTRAP_RESAMPLES),
        "bootstrap seed": str(BOOTSTRAP_SEED),
        "flagged answers reviewed, at most": str(review.FLAGGED_CAP),
        "flagged answers reviewed when more than 10 are flagged, at most": str(review.FLAGGED_CAP_RAISED),
        "fine answers reviewed": str(review.FINE_COUNT),
        "review order seed": str(review.REVIEW_SEED),
        "review display seed": str(review.DISPLAY_SEED),
        "review pass share": f"{review.PASS_AT:.2f}",
        "review stop share": f"{review.STOP_BELOW:.2f}",
    }
    values = pinned_in(part2())
    assert values == expected
    # The judge prompt in use is the one part 1 froze, and the search setup is the one the retrieval scores chose.
    assert values["judge prompt fingerprint in use"] == pinned()["judge prompt fingerprint"]
    assert record("retrieval_scores_main.json")["winner"]["winner"] == values["search setup"]
    # The pinned names quote the cap they are raised above, and the amendment's chance figures follow from FINE_COUNT.
    assert f"more than {review.FLAGGED_CAP} are flagged" in "".join(values)
    text = " ".join(part2().split())
    assert f"at most {review.FLAGGED_CAP_RAISED + review.FINE_COUNT} answers are reviewed" in text
    for count, percent in ((review.FINE_COUNT, 41), (10, 65)):
        assert round(100 * (1 - 0.9**count)) == percent and f"about {percent} percent" in text
    # The held-out answers are graded the same number of times as the main answers; each cap leaves a tenth spare.
    assert m.GRADING_CAP == 85 * m.GRADINGS_PER_ANSWER * 11 // 10
    assert m.HELDOUT_GRADING_CAP == 20 * m.GRADINGS_PER_ANSWER * 11 // 10


def test_the_audition_numbers_quoted_in_part_2_equal_the_selection_record():
    selection = json.loads((ROOT / "results" / "evaluation_judge_selection.json").read_text(encoding="utf-8"))
    winner, other = selection["ranking"]
    w, o = selection["candidates"][winner], selection["candidates"][other]
    # Both candidates hold every figure the text quotes for "both", so one sentence describes them truthfully.
    for c in (w, o):
        assert (c["rung1_caught"]["count"], c["rung1_caught"]["of"]) == (20, 20)
        assert (c["rung2_blanks"]["count"], c["rung2_blanks"]["of"]) == (0, 80)
        assert (c["rung3_unstable"]["count"], c["rung3_unstable"]["of"]) == (0, 20)
        assert (c["rung4_agreement"]["matches"], c["rung4_agreement"]["of"]) == (74, 76)
    text = " ".join(part2().split())
    assert "caught all 20 planted faults" in text
    assert "no blank gradings out of 80 and no unstable real answers out of 20" in text
    assert "matched the blind labels on 74 of 76 comparisons" in text
    assert selection["decided_by"] == "rung 5: faster" and "reached its fifth step" in text
    quoted = f"median {w['rung5_median_seconds']:.2f} seconds per call against {o['rung5_median_seconds']:.2f}"
    assert quoted in text


def test_the_document_is_clean_public_copy():
    text = DOC.read_text(encoding="utf-8")
    for character in (chr(0x2014), chr(0x2013), chr(0xA7)):
        assert character not in text
    assert framing_words(text) == []
    assert not re.search(r"\b(?:[MPSRD]\d*|RV\d)-[A-Z0-9]\b", text), "an internal decision id"


def test_the_closing_section_quotes_the_numbers_the_records_hold():
    # The section added after every run quotes measured figures; each is compared with the committed record it comes
    # from, so a later edit of either cannot drift unseen. Skipped only when a record is absent (it is committed).
    text = DOC.read_text(encoding="utf-8")
    assert "## Departures and plain-word notes" in text
    closing = text[text.index("## Departures and plain-word notes") :]
    held_path, main_path = (
        ROOT / "results" / "evaluation_heldout.json",
        ROOT / "results" / "evaluation_grades_main.json",
    )
    if not (held_path.exists() and main_path.exists()):
        pytest.skip("the main grading or held-out record is absent")
    held = json.loads(held_path.read_text(encoding="utf-8"))
    main = json.loads(main_path.read_text(encoding="utf-8"))
    flat = " ".join(closing.split())  # the quoted phrases may wrap across lines
    assert f"main {main['spend']['sends']} gradings, {main['spend']['dollars']:.2f} dollars" in flat
    assert f"held-out {held['grading']['spend']['sends']} gradings, {held['grading']['spend']['dollars']:.2f}" in flat
    cap = held["answers"]["call_cap"]
    assert f"Four of the {cap['cap']} answer calls" in flat and cap["sent"] == cap["cap"]
    assert cap["sent"] - len(held["answers"]["rows"]) == 4  # the calls that went to failed or repeated calls
    assert f"each whole cap was under its stop (main about 15.03 dollars against {m.GRADING_STOP:g}" in flat
    assert f"held-out about 3.55 against {m.HELDOUT_GRADING_STOP:g})" in flat
