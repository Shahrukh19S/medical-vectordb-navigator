"""Cut one article's clean text into chunk bodies that fit every candidate model, and give each chunk its ID.

How an article is cut, in order:
1. Into top-level sections (Abstract, Introduction, Methods, ...). A chunk never crosses from one into the next,
   so Methods text never shares a passage with Results text. Sub-sections inside one top-level section may share
   a chunk; the header names every one a chunk spans.
2. Into pieces. A block (paragraph, list or quote) that fits the body budget is one piece. A block over it is
   broken at its line ends first (list items), then any line still over at sentence ends, then any sentence
   still over at a token window: the longest run of whole words that fits. Each finer cut is used only where
   the coarser one is not enough, so text is broken as little and as naturally as possible.
3. Into chunks: pieces are packed in order, greedily, while the joined text still counts within the budget.
   The joined text is re-counted every time, never summed from its parts.

Guarantees, each tested:
- every body is an exact slice of the article's clean text (`text[start:end]`): the chunker adds, drops or
  changes no character, and the gaps between pieces keep their original blank line, line break or space;
- every body counts at most the budget under the counting rule (the highest count among the binding models);
- the header is not read anywhere here, so a changed title cannot move a boundary or change an ID.

The chunk ID is the first 32 hex characters of SHA-256 over the JSON array [pmcid, section path, body]: the
location and the content together, so two articles quoting the same sentence get different IDs, and an
unchanged chunk keeps its ID on every re-run. If one article repeats the same body in the same section, the
repeat adds its occurrence number (2, 3, ...) to the array, and the report counts it.
"""

# hashlib: the SHA-256 behind every chunk ID
import hashlib

# json: the ID's input is a JSON array, so its serialisation is exact and documented
import json

# collections.Counter: per-article tallies of every kind of cut, for the report
from collections import Counter

# collections.abc.Callable: the counting rule arrives as a function text -> tokens (real tokenizers or a test fake)
from collections.abc import Callable

# dataclasses: small frozen records for a piece of text and a finished chunk
from dataclasses import dataclass, field

# itertools.pairwise: neighbouring chunks of a section, to count cuts that fall inside a block
from itertools import pairwise

from navigator.chunks import BLOCK_JOINER, BODY_TOKENS, HEADER_TOKENS, LINE_JOINER, SECTION_SEPARATOR, SHORT_TOKENS
from navigator.chunks.header import Header, build_header
from navigator.chunks.tokens import fit_words

Measure = Callable[[str], int]

# A period after one of these words almost never ends a sentence in this corpus, even before a capital letter
# or a digit ("25.9 vs. 26.4", "Fig. 2", "Sigma, St. Louis", "certificate No. SCXK"). Chosen from a count of
# every "word." followed by a space and a capital or digit across the 500 clean articles. Left out on purpose,
# because there they usually DO end a sentence: "min." ("for 10 min. The"), "h." ("for 2 h. Cells"), "etc.".
# "et al." is guarded although it sometimes ends a sentence: a missed sentence end only leaves a longer
# sentence (still cut later if it is over the budget), while a false one would cut a sentence in two.
SENTENCE_GUARDS = frozenset(
    {
        "al.", "approx.", "cf.", "Co.", "Corp.", "Dr.", "e.g.", "Eq.", "Eqs.", "Fig.", "Figs.", "i.e.", "Inc.",
        "Ltd.", "No.", "no.", "Nos.", "Prof.", "ref.", "sp.", "spp.", "St.", "U.S.", "ver.", "viz.", "vs.",
    }
)  # fmt: skip
SENTENCE_END = ".!?"
CLOSERS = ")]\"'”’"  # a sentence can end inside brackets or quotes: "... (p < 0.05). Next"
OPENERS = "([\"'“‘"  # ... and the next one can open with one
PIECE_KINDS = ("block", "line", "sentence", "window")  # coarse to fine


class SplitError(Exception):
    """The text cannot be cut within the budget (a single word longer than the budget: a stop, never hidden)."""


@dataclass(frozen=True)
class Piece:
    """A span of the article's clean text that will not be cut further. `block` is the index of its block."""

    start: int
    end: int
    block: int
    kind: str  # one of PIECE_KINDS: how it was made


@dataclass(frozen=True)
class Chunk:
    """One finished chunk. `record()` is the JSON line written to `data/chunks/chunks.jsonl` (tokens added there)."""

    id: str
    pmcid: str
    order: int  # position in the article, from 0
    path: str  # the section path of its first block: an input to the ID
    spanned: tuple[str, ...]  # the other section paths it touches, in order (header only, never the ID)
    header: str
    body: str
    start: int
    end: int
    occurrence: int | None = None  # set only for a repeated body in the same section
    pieces: tuple[Piece, ...] = field(default=(), repr=False)  # how it was assembled (report only)

    def record(self) -> dict:
        record = {
            "id": self.id,
            "pmcid": self.pmcid,
            "order": self.order,
            "path": self.path,
            "spanned": list(self.spanned),
            "header": self.header,
            "body": self.body,
            "start": self.start,
            "end": self.end,
        }
        if self.occurrence is not None:
            record["occurrence"] = self.occurrence
        return record


def article_text(article: dict) -> str:
    """The article's clean text, rebuilt from its blocks; checks every block's offsets against it."""
    text = BLOCK_JOINER.join(block["text"] for block in article["blocks"])
    for block in article["blocks"]:
        if text[block["start"] : block["end"]] != block["text"]:
            raise SplitError(f"{article['pmcid']}: block offsets do not match the clean text at {block['start']}")
    return text


def top_level(path: str) -> str:
    return path.split(SECTION_SEPARATOR)[0]


def sections(blocks: list[dict]) -> list[list[int]]:
    """Block indexes grouped into runs of consecutive blocks that share a top-level section."""
    runs: list[list[int]] = []
    for index, block in enumerate(blocks):
        if runs and top_level(blocks[runs[-1][-1]]["path"]) == top_level(block["path"]):
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def _stripped(text: str, start: int, end: int) -> tuple[int, int] | None:
    """`(start, end)` narrowed past surrounding whitespace, or None if only whitespace is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def line_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """The non-empty lines of `text[start:end]` as offset pairs."""
    spans, cursor = [], start
    while cursor <= end:
        stop = text.find(LINE_JOINER, cursor, end)
        stop = end if stop == -1 else stop
        span = _stripped(text, cursor, stop)
        if span:
            spans.append(span)
        cursor = stop + 1
    return spans


def _is_sentence_end(text: str, dot: int, after: int, start: int, end: int) -> bool:
    """Whether the punctuation at `dot` (closers up to `after`) ends a sentence inside `text[start:end]`: the next
    character is a capital, digit or opener, and the word before a period is not a guarded abbreviation."""
    nxt = after
    while nxt < end and text[nxt].isspace():
        nxt += 1
    if nxt == after or nxt >= end:  # no whitespace after it, or the end of the span
        return False
    char = text[nxt]
    if not (char.isupper() or char.isdigit() or char in OPENERS):
        return False
    if text[dot] == ".":
        word_start = dot
        while word_start > start and not text[word_start - 1].isspace():
            word_start -= 1
        if text[word_start : dot + 1].lstrip(OPENERS) in SENTENCE_GUARDS:
            return False
    return True


def sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """The sentences of `text[start:end]` as offset pairs (each ends at its punctuation and closers)."""
    spans, cursor, index = [], start, start
    while index < end:
        if text[index] in SENTENCE_END:
            after = index + 1
            while after < end and text[after] in CLOSERS:
                after += 1
            if after < end and _is_sentence_end(text, index, after, start, end):
                span = _stripped(text, cursor, after)
                if span:
                    spans.append(span)
                cursor = after
            index = after
        else:
            index += 1
    span = _stripped(text, cursor, end)
    if span:
        spans.append(span)
    return spans


def window_spans(text: str, start: int, end: int, budget: int, measure: Measure) -> list[tuple[int, int]]:
    """`text[start:end]` cut into the longest runs of whole words that each fit `budget`."""
    spans, cursor = [], start
    while True:
        span = _stripped(text, cursor, end)
        if not span:
            return spans
        cursor = span[0]
        length = fit_words(text[cursor:end], budget, measure)
        if not length:
            word = text[cursor:end].split(maxsplit=1)[0]
            raise SplitError(f"one word is over the budget of {budget} tokens: {word[:40]!r}")
        spans.append((cursor, cursor + length))
        cursor += length


def pieces_of(text: str, index: int, block: dict, budget: int, measure: Measure) -> list[Piece]:
    """One block as pieces that each fit `budget`: the whole block if it fits, else lines, sentences, windows."""
    whole = (block["start"], block["end"])
    if measure(text[whole[0] : whole[1]]) <= budget:
        return [Piece(*whole, index, "block")]
    pieces = []
    for line in line_spans(text, *whole):
        if measure(text[line[0] : line[1]]) <= budget:
            pieces.append(Piece(*line, index, "line"))
            continue
        for sentence in sentence_spans(text, *line):
            if measure(text[sentence[0] : sentence[1]]) <= budget:
                pieces.append(Piece(*sentence, index, "sentence"))
                continue
            pieces.extend(Piece(*window, index, "window") for window in window_spans(text, *sentence, budget, measure))
    return pieces


def pack(text: str, pieces: list[Piece], budget: int, measure: Measure) -> list[list[Piece]]:
    """Pieces packed in order into groups whose joined text (`text[first.start:last.end]`) fits `budget`."""
    groups: list[list[Piece]] = []
    for piece in pieces:
        if groups and measure(text[groups[-1][0].start : piece.end]) <= budget:
            groups[-1].append(piece)
        else:
            groups.append([piece])
    return groups


def chunk_id(pmcid: str, path: str, body: str, occurrence: int | None = None) -> str:
    """First 32 hex of SHA-256 over the JSON array [pmcid, path, body] (plus the occurrence number if set)."""
    parts = [pmcid, path, body] if occurrence is None else [pmcid, path, body, occurrence]
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def chunk_article(
    article: dict,
    measure: Measure,
    budget: int = BODY_TOKENS,
    header_budget: int = HEADER_TOKENS,
) -> tuple[list[Chunk], Counter]:
    """Every chunk of one article, in order, and the article's tallies for the report.

    The bodies (and so the IDs) are fixed before any header is built: `build_header` is called only on
    finished bodies, and nothing it returns flows back into the cut.
    """
    text = article_text(article)
    blocks = article["blocks"]
    tally: Counter = Counter()
    groups: list[list[Piece]] = []
    for run in sections(blocks):
        tally["sections"] += 1
        pieces = [piece for index in run for piece in pieces_of(text, index, blocks[index], budget, measure)]
        section_groups = pack(text, pieces, budget, measure)
        groups.extend(section_groups)
        for before, after in pairwise(section_groups):
            tally["cuts inside a block"] += before[-1].block == after[0].block
        # A short last chunk cannot join the chunk before it: greedy packing closed that chunk precisely because
        # this text did not fit, so short chunks are counted (whole short sections apart from short tails).
        last = section_groups[-1]
        if measure(text[last[0].start : last[-1].end]) < SHORT_TOKENS:
            tally["short chunks: a whole section" if len(section_groups) == 1 else "short chunks: a section tail"] += 1
    for index in {piece.block for group in groups for piece in group if piece.kind != "block"}:
        kinds = {piece.kind for group in groups for piece in group if piece.block == index}
        tally["blocks over the budget"] += 1
        tally["blocks cut at sentences"] += "sentence" in kinds or "window" in kinds
        tally["blocks cut at a token window"] += "window" in kinds

    chunks, seen = [], Counter()
    for order, group in enumerate(groups):
        start, end = group[0].start, group[-1].end
        body = text[start:end]
        paths = list(dict.fromkeys(blocks[piece.block]["path"] for piece in group))
        seen[(paths[0], body)] += 1
        occurrence = seen[(paths[0], body)] if seen[(paths[0], body)] > 1 else None
        header: Header = build_header(article.get("title", ""), paths[0], paths[1:], measure, header_budget)
        tally["chunks"] += 1
        tally["chunks with a token-window piece"] += any(piece.kind == "window" for piece in group)
        tally["repeated bodies"] += occurrence is not None
        tally["shortened headers"] += header.shortened
        tally["cut titles"] += header.title_cut
        chunks.append(
            Chunk(
                id=chunk_id(article["pmcid"], paths[0], body, occurrence),
                pmcid=article["pmcid"],
                order=order,
                path=paths[0],
                spanned=tuple(paths[1:]),
                header=header.text,
                body=body,
                start=start,
                end=end,
                occurrence=occurrence,
                pieces=tuple(group),
            )
        )
    return chunks, tally
