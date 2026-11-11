"""The lenient number filter: candidates that cannot hold the answer's number are not sent to the reviewer.

When the number in an answer IS what the question asks for ("How many trials...?" -> "205"), another passage
can only answer the question if it states that number. The reviewer is told a passage with a different number
does not count, so a candidate that holds the number in no form at all cannot qualify. Leaving such
candidates out saves reading without changing what can be found, PROVIDED the match is lenient: a passage may
round the figure, write it as a word, or give a percent as a decimal. So a number matches in any of:
- as written, with thousands separators and thin spaces removed ("1,000" = "1000");
- rounded to 0, 1 or 2 decimals ("0.927" -> "0.93", "0.9", "1");
- percent <-> decimal ("49" <-> "0.49" or ".49"; "0.4" <-> "40");
- as a word for whole numbers up to twenty ("18" -> "eighteen").
A candidate is kept if it holds ANY number of the answer in any of those forms.

The filter applies only to items whose number is the answer. Items whose number is incidental (the question
asks for a name, method or group, and the number is a detail: "sodium citrate buffer (pH 6.0)") keep every
candidate. That class is decided per item by a separate blind classification over all numbered items alike,
real and planted, so no group is treated differently. Items without any number are never filtered.
Every item still goes to a reviewer, even if no candidate is left, because the reviewer also checks the
question itself.
"""

# re: whole-number and whole-word matching
import re

NUMBER_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]


def forms(number: str) -> set[str]:
    """Every written form a passage might use for `number` (a plain decimal string such as '0.927' or '18')."""
    value = float(number)
    found = {number}
    for places in (0, 1, 2):
        found.add(f"{round(value, places):.{places}f}")
    if value < 1:
        found.add(f"{value * 100:g}")  # a decimal share as a percent
    elif value <= 100:
        found.add(f"{value / 100:.2f}")  # a percent as a decimal
        found.add(f"{value / 100:.2f}"[1:])  # ... and without its leading zero
    if value == int(value) and int(value) < len(NUMBER_WORDS):
        found.add(NUMBER_WORDS[int(value)])
    return {form for form in found if form not in ("", ".")}


def normalise(text: str) -> str:
    """Lowercase, thousands separators and thin or no-break spaces removed, so '1,000' and '1 000' read '1000'."""
    for mark in (",", chr(0x2009), chr(0x202F), chr(0x00A0)):
        text = text.replace(mark, "")
    return text.lower()


def holds(text: str, numbers: set[str]) -> bool:
    """Whether `text` states any of `numbers` in any form (digits not glued to other digits; words whole)."""
    text = normalise(text)
    for number in numbers:
        for form in forms(number):
            if form.isalpha():
                if re.search(r"\b" + form + r"\b", text):
                    return True
            # not glued to digits on either side, and not the whole part of a longer decimal ("18" in "18.5")
            elif re.search(r"(?<![\d.])" + re.escape(form) + r"(?![\d]|\.\d)", text):
                return True
    return False


def filter_item(review: dict, numbers: set[str], number_class: str | None) -> tuple[dict, int]:
    """The reviewer file with non-qualifying candidates left out, and how many were left out."""
    if not numbers or number_class != "ANSWER":
        return review, 0
    kept = [c for c in review["candidates"] if holds(c["text"], numbers)]
    return {**review, "candidates": kept}, len(review["candidates"]) - len(kept)
