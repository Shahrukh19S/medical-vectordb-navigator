"""The approved keep or drop rules for clean text: which sections and which boxes are dropped, and why.

These lists were drafted from the measured inventory (`results/text_inventory.json`), applied read-only to all
500 articles, and approved before the extractor was written. Default is KEEP: a section is dropped only if its
`sec-type` is in `DROP_SEC_TYPES` or its WHOLE title matches one of `DROP_TITLES` (never a word inside a title,
so "Data" or "Supplementation" in a real results section is safe). The box patterns are a separate list, used
on `<boxed-text>` only: a body section titled "Strengths and limitations" is Discussion text and is kept, while a
box of that name is a summary of the article and is dropped.

Each title pattern is grouped under the reason the report counts it by.
"""

# re: the title patterns (compiled once at import)
import re

# the matching form: case folded, curly apostrophes made straight
from navigator.text.normalise import title_key

# Leading numbering stripped before matching only ("2.4. ", "4 ", "II. "). A Roman numeral needs its dot, so
# the "I" of "Introduction" or a word such as "Limitations" is never eaten. Stored paths keep the numbering.
_NUMBERING = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[ivxlc]+\.)\s+")

# Back-matter section types: dropped wherever they appear, whatever the title says.
DROP_SEC_TYPES = frozenset({
    "supplementary-material", "COI-statement", "data-availability", "disclaimer", "author-contributions",
    "funding-information", "ethics-statement", "acknowledgement",
})  # fmt: skip

# Whole-title patterns per reason, matched with `fullmatch` on `match_key(title)`.
DROP_TITLES = {
    "authorship": [
        r"authors?'? contributions?", r"credit authorship contribution statement", r"authors?'? information",
        r"statement of authorship", r"guarantor",
    ],
    "interests": [
        r"conflicts? of interests?(?: statement| disclosure)?", r"competing interests?(?: statement)?",
        r"declarations? of (?:competing )?interests?", r"disclosures?", r"financial disclosures?",
    ],
    "funding": [r"funding(?: information| sources?)?", r"sources? of funding", r"role of the funding source"],
    "data and supplements": [
        r"data(?: and resource)? availability(?: statement)?", r"supplementary (?:information|materials?|data)",
        r"supplemental (?:materials?|data|information)", r"supporting information",
        r"electronic supplementary material", r"additional files?", r"data sharing(?: statement)?",
    ],
    "ethics and consent": [
        r"ethics(?: statements?| approval| declarations)?", r"ethic statement", r"statement of ethics",
        r"ethical (?:approval|statement|considerations?|aspects)", r"ethical approval and informed consent",
        r"ethical approval, data availability and reporting", r"ethical considerations and trial registration",
        r"informed consent", r"consent(?: for publication)?", r"ethics and other related issues",
        r"considerations and ethical aspects",
        r"standard protocol approvals, registrations, and (?:patient|participant) consents",
    ],
    "publishing notes": [
        r"acknowledge?ments?(?:/disclaimers)?", r"disclaimers?", r"publisher's note", r"(?:list of )?abbreviations",
        r"pre-publication history", r"article information", r"provenance and peer review", r"reporting summary",
        r"declaration of generative ai and ai-assisted technologies in the writing process",
        r"transparency statement", r"impact statements?", r"impact and implications",
    ],
    "registration and involvement": [
        r"clinical trial registration", r"research registration unique identifying number \(uin\)",
        r"patient and public involvement",
    ],
    # Body sections that restate the findings as a lay or bullet summary.
    "summaries": [r"highlights", r"popular scientific summary"],
}  # fmt: skip
_COMPILED_TITLES = [(reason, re.compile(p)) for reason, patterns in DROP_TITLES.items() for p in patterns]

# Summary boxes: matched at the START of the box's title, or of its opening words when untitled.
BOX_PATTERNS = [
    r"what'?s (?:known|new)", r"what is (?:known|new)", r"research in context", r"highlights", r"clinical perspective",
    r"main points", r"strengths and limitations of this study", r"key (?:messages|points|findings)",
]  # fmt: skip
_BOX = re.compile(r"^(?:" + "|".join(BOX_PATTERNS) + r")\b")


def match_key(title: str) -> str:
    """The form a title is compared in: `title_key`, numbering removed, trailing ". : " removed."""
    return _NUMBERING.sub("", title_key(title)).rstrip(".: ")


def section_drop_reason(sec_type: str | None, title: str) -> str | None:
    """Why a section is dropped ("sec-type <type>" or a `DROP_TITLES` reason), or None when it is kept."""
    if sec_type in DROP_SEC_TYPES:
        return f"sec-type {sec_type}"
    key = match_key(title) if title else ""
    if key:
        for reason, pattern in _COMPILED_TITLES:
            if pattern.fullmatch(key):
                return reason
    return None


def is_summary_box(label: str) -> bool:
    """True when a box's title (or, for an untitled box, its opening words) starts like a summary box."""
    return bool(_BOX.match(title_key(label)))
