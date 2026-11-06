"""Each chunk's header: the short label that says where a passage comes from.

A chunk body is only article text, so on its own it cannot say "this is the Methods section of a paper about
liver fat". The header carries that, in two lines:

    <article title>
    <top-level section> > <first sub-section>; <next sub-section the chunk spans>; ...; +N more

for example:

    TXNIP Regulates Peripheral Glucose Metabolism in Humans
    Methods > Participants; Statistical analysis

Rules:
- The header is built AFTER the body is cut and is never an input to the cut or to the chunk ID, so changing a
  title can never move a chunk boundary or change an ID (a test runs this end to end).
- It has its own slot (64 tokens, of which 2 are the model's special tokens), so a long header never takes
  room from the body. When everything does not fit, parts are dropped in a fixed order, least useful first:
  the later spanned sub-sections go first (replaced by "+N more"), then the first sub-section, then the
  top-level section; the title stays. The title itself is cut (at a word end) only when it alone is over.
- Every shortened header is counted in the report, so the cost of the slot is measured, not assumed.
"""

# collections.abc.Callable: the counting rule arrives as a function text -> tokens
from collections.abc import Callable

# dataclasses: the header and what was left out of it, as one small frozen record
from dataclasses import dataclass

from navigator.chunks import HEADER_TOKENS, SECTION_SEPARATOR
from navigator.chunks.tokens import fit_words

LINE_BREAK = "\n"  # between the title line and the section line
SPAN_SEPARATOR = "; "  # between the sub-sections a chunk spans
MORE = "+{n} more"  # stands in for the sub-sections that did not fit


@dataclass(frozen=True)
class Header:
    """A built header and what it had to leave out (all of it goes into the report)."""

    text: str
    omitted: int = 0  # how many section parts were left out (top-level section and sub-sections)
    title_cut: bool = False  # the title alone was over the slot and was cut at a word end

    @property
    def shortened(self) -> bool:
        return bool(self.omitted) or self.title_cut


def relative(path: str) -> str:
    """A section path without its top-level part: "Methods > Study design > Sites" -> "Study design > Sites"."""
    parts = path.split(SECTION_SEPARATOR)
    return SECTION_SEPARATOR.join(parts[1:])


def build_header(
    title: str,
    path: str,
    spanned: list[str],
    measure: Callable[[str], int],
    budget: int = HEADER_TOKENS,
) -> Header:
    """The header for a chunk whose first block sits at `path` and that also spans the `spanned` paths.

    `measure` is the counting rule (highest count among the binding tokenizers, no special tokens) and `budget`
    the header's token limit. Spanned paths that are the top-level section itself add nothing to the label.
    """
    top = path.split(SECTION_SEPARATOR)[0]
    # Each sub-section with the separator that goes before it: the first block's own sub-section continues the
    # path ("Methods > Design"); every other one is listed after it ("; Sites"). When the first block sits
    # directly under the top-level section, the first listed sub-section is a spanned one, so it is listed too.
    first = relative(path)
    subs = [(SECTION_SEPARATOR, first)] if first else []
    subs += [(SPAN_SEPARATOR, part) for part in (relative(p) for p in spanned) if part]

    if measure(title) > budget:  # only an over-long title is ever cut, and then nothing else fits beside it
        return Header(title[: fit_words(title, budget, measure)], omitted=1 + len(subs), title_cut=True)

    def with_title(section_line: str) -> str:
        return f"{title}{LINE_BREAK}{section_line}" if title else section_line

    def section_line(kept: int) -> str:
        """The section line with the first `kept` sub-sections and, if any are left out, "+N more"."""
        line = top + "".join(separator + part for separator, part in subs[:kept])
        if kept < len(subs):
            line += SPAN_SEPARATOR + MORE.format(n=len(subs) - kept)
        return line

    for kept in range(len(subs), -1, -1):  # as many sub-sections as fit, dropping from the end
        text = with_title(section_line(kept))
        if measure(text) <= budget:
            return Header(text, omitted=len(subs) - kept)
    # Not even "<top>; +N more" fits beside the title: try the top-level section alone, then the title alone.
    if measure(with_title(top)) <= budget:
        return Header(with_title(top), omitted=len(subs))
    return Header(title, omitted=1 + len(subs))
