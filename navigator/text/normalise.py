"""Text normalisation shared by every clean-text step, and the looser form used only to MATCH section titles.

`normalise_text` is what clean text and section paths are stored as:
- Unicode NFC, so the same visible character always has the same bytes (an "e" plus a combining accent and a
  precomposed "e-acute" become one form);
- no-break spaces become ordinary spaces, and every run of whitespace becomes one space;
- soft hyphens and zero-width characters are removed (invisible, but they split words for a tokenizer);
- quotes and dashes are kept as written.

`title_key` is stricter and is used only to compare a title with a drop-list or box pattern: it also folds case
and turns curly apostrophes into a straight one, so "What\u2019s new?" and "WHAT'S NEW?" compare equal. It is never
stored as text.
"""

# re: collapse whitespace runs
import re

# unicodedata: Unicode normalisation (NFC)
import unicodedata

# Invisible characters removed from text: soft hyphen, zero-width space / non-joiner / joiner, word joiner, BOM.
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
# Apostrophe look-alikes folded to "'" when matching titles: right and left single quotes, prime, modifier letter.
_APOSTROPHES = dict.fromkeys(map(ord, "\u2019\u2018\u2032\u02bc"), "'")
_WHITESPACE = re.compile(r"\s+")


def normalise_text(text: str) -> str:
    """NFC, invisible characters removed, whitespace (including no-break spaces) collapsed to single spaces."""
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    # In Python's regex, \s already matches the no-break space (U+00A0), so it is collapsed with the rest.
    return _WHITESPACE.sub(" ", text).strip()


def title_key(title: str) -> str:
    """The form used only to match titles: normalised, apostrophes unified, case folded."""
    return normalise_text(title).translate(_APOSTROPHES).casefold()
