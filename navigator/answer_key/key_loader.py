"""The key loader (step 8(e)): the only way the evaluation reads the answer key.

    from navigator.answer_key.key_loader import load_key
    questions = load_key()                                        # the 85 main questions
    questions = load_key("heldout", reason="final held-out run, every choice fixed on main")

Main is the default, and it is the key the evaluation tunes on: the metric, k, the keyword settings and the prompts are all
chosen on it. The held-out and extension keys open only by name AND with a stated reason, and every opening
writes a numbered, write-once opening record (results/key_opened_<group>_NN.json: the reason, the date, the
key's fingerprint). So a held-out score can never be looked at quietly while choices are still being made; if
it was opened early, the record shows it.

Every load re-checks the file: its fingerprint must match its questions and its chunk fingerprint the frozen
chunks, so a hand-edited or stale key is refused instead of scored.
"""

# datetime: the date written into an opening record (UTC, so the same on every machine)
import datetime

# json: the key files
import json

# pathlib.Path: the results folder (a test passes its own temporary folder)
from pathlib import Path

from navigator.answer_key import CHUNKS_FINGERPRINT, RESULTS_DIR
from navigator.answer_key.freeze import FILE_NAMES, fingerprint
from navigator.records import write_once

GATED = ("heldout", "extension")  # groups that open only by name, with a reason, leaving a record
MIN_REASON_WORDS = 3  # a reason is a sentence, not "test" or "x"


class KeyLoadError(Exception):
    """The key was not loaded: an unknown group, a missing reason, or a file that fails its fingerprint."""


def opening_file(group: str, number: int, results_dir: Path) -> Path:
    return results_dir / f"key_opened_{group}_{number:02d}.json"


def openings(group: str, results_dir: Path = RESULTS_DIR) -> list[Path]:
    """Every opening record a gated group has, in order."""
    return sorted(results_dir.glob(f"key_opened_{group}_*.json"))


def load_key(group: str = "main", reason: str | None = None, results_dir: Path = RESULTS_DIR) -> list[dict]:
    """The questions of one key group, after checking the file; a gated group also writes its opening record."""
    if group not in FILE_NAMES:
        raise KeyLoadError(f"no key group {group!r}: choose one of {', '.join(FILE_NAMES)}")
    if group in GATED and len((reason or "").split()) < MIN_REASON_WORDS:
        raise KeyLoadError(f"the {group} key opens only with a reason of at least {MIN_REASON_WORDS} words")
    if group not in GATED and reason is not None:
        raise KeyLoadError("the main key needs no reason; a reason is only for opening held-out or extension")
    record = json.loads((results_dir / FILE_NAMES[group]).read_text(encoding="utf-8"))
    if record["chunks_fingerprint"] != CHUNKS_FINGERPRINT:
        raise KeyLoadError(f"{FILE_NAMES[group]} was frozen against other chunks than the frozen chunks")
    if fingerprint(record["questions"]) != record["fingerprint"] or record["count"] != len(record["questions"]):
        raise KeyLoadError(f"{FILE_NAMES[group]} does not match its fingerprint: it changed after the freeze")
    if group in GATED:
        number = len(openings(group, results_dir)) + 1
        opening = {
            "group": group,
            "number": number,
            "reason": reason.strip(),
            "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
            "key_fingerprint": record["fingerprint"],
            "earlier_openings": number - 1,
        }
        write_once(opening, opening_file(group, number, results_dir), KeyLoadError)
    return record["questions"]
