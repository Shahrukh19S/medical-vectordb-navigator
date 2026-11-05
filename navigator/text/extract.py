"""Turn one article's JATS XML into clean text: an ordered list of blocks, each with its section path and kind.

What is read: the chosen abstract (the main, untyped one; else the single typed one) and the root `<body>`.
`<back>` and `<sub-article>` (reviewer reports, replies) are never read.

How a block is made:
- The block unit is the OUTERMOST `<p>` (a `<p>` nested inside another is part of its text, never a second
  block), a `<list>` standing directly in a section, or a `<disp-quote>`.
- Inline markup (`<italic>`, `<sub>`, `<sup>`, ...) joins with NO added space, so "HbA<sub>1c</sub>" is "HbA1c".
  Only block boundaries and `<break>` add a space. List items each go on their own line ("\n").
- Tables, figures, captions, footnotes, formulas, graphics, media, definition lists and labels are removed
  and their words counted per kind.
- Sections are dropped by the approved rules (`rules.py`); summary boxes are dropped; other boxes are kept as
  their own blocks under their section.

Cross-references and citations, handled in three stages on each block's text:
1. While the XML is walked, each citation, and each reference to a removed target (figure, table, supplement,
   media, appendix, formula, footnote), is written as a MARKER that remembers its kind and text. A `<sup>`
   holding only citations and separators becomes one citation marker, so no "1-" debris is left.
2. Every innermost bracket group "( )" or "[ ]" that holds a marker is decided as a whole: if nothing is left
   once markers, separators and filler words ("see", "also", "Supplementary", panel letters, and for citations
   author names and years) are taken out, the whole group goes; otherwise it is MIXED and keeps its content
   ("(OR 1.2; Figure 2)" becomes "(OR 1.2)").
3. Markers outside any group: a numeric citation goes; a narrative author-year citation keeps the name and
   loses the year ("Smith et al. (2010) reported" becomes "Smith et al. reported"); a figure or table named in
   a sentence stays as words ("Table 2 shows ..."); a bare footnote symbol goes.
Emails are removed (privacy); links are kept. Every removal leaves a REMOVED mark that a final pass uses to
tidy spaces and punctuation only where something was taken out, so the article's own text is never retouched.
"""

# collections: Counter tallies per reason and per kind
import collections

# html.unescape: decode character references left as literal text by double-escaped source XML
import html

# re: the group, marker and tidy patterns
import re

# xml.etree.ElementTree: the parsed article
import xml.etree.ElementTree as ET

# dataclasses: the per-article result type
from dataclasses import dataclass, field

# the shared email pattern and its reviewed exceptions; title normalisation; the approved rules
from navigator.records import LEAK_ALLOWLIST, LEAK_PATTERNS
from navigator.text import rules
from navigator.text.inventory import words
from navigator.text.normalise import normalise_text, title_key

MATHML_NS = "{http://www.w3.org/1998/Math/MathML}"

# Elements removed with all their text, counted by tag. These are the dropped kinds above, plus labels (list
# and section numbering such as "1." or "(a)") and `alternatives` (which only wraps a formula or graphic).
REMOVED = frozenset({
    "fig", "fig-group", "table-wrap", "table-wrap-group", "table", "array", "supplementary-material", "fn",
    "fn-group", "disp-formula", "disp-formula-group", "inline-formula", "tex-math", "alternatives", "media",
    "graphic", "inline-graphic", "def-list", "label", "caption", "hr", "chem-struct-wrap",
})  # fmt: skip

# Inline-like elements that still mark a block boundary inside a paragraph, so a space is added around them.
SPACED = frozenset({"p", "disp-quote", "statement", "attrib", "list-item", "title"})

# Cross-reference kinds. Citations point to the reference list; "removed targets" point to things this extractor drops;
# every other type (sec, boxed-text, untyped) is kept as its words because its target is kept.
CITATION_TYPES = frozenset({"bibr", "ref"})
REMOVED_TARGET_TYPES = frozenset({
    "fig", "table", "table-wrap", "supplementary-material", "media", "app", "disp-formula", "fn", "table-fn",
})  # fmt: skip

# Every article must keep at least this many clean words (whitespace-split), or the build stops.
MIN_CLEAN_WORDS = 300

# Private marker characters, never present in article text (control characters are not valid XML 1.0 text):
# a marker is OPEN + its index + CLOSE; REMOVED marks a removal site; LINE is a line break inside a block;
# the four MASK characters hide an already-decided bracket pair so the group around it becomes innermost.
OPEN, CLOSE, REMOVED_MARK, LINE = chr(1), chr(2), chr(3), chr(14)
MASK = {"(": chr(16), ")": chr(17), "[": chr(18), "]": chr(19)}
UNMASK = {v: k for k, v in MASK.items()}

EN_DASH, EM_DASH = chr(0x2013), chr(0x2014)
_MARKER = re.compile(OPEN + r"(\d+)" + CLOSE)
_GROUP = re.compile(r"\(([^()\[\]" + LINE + r"]*)\)|\[([^()\[\]" + LINE + r"]*)\]")
_TOKEN_SPLIT = re.compile(r"[\s,;:&/" + EN_DASH + EM_DASH + r"-]+")
_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")
# A year with what surrounds it in a narrative citation: "Smith et al. (2010)" or "Smith et al., 2010a".
_YEAR_PART = re.compile(r"[\s,]*\(?\s*\b(?:19|20)\d{2}[a-z]?\b\s*\)?")
_EMAIL = LEAK_PATTERNS["email"]
# Literal character references left by double-escaped source XML ("p&lt;0.05"); decoded and counted.
_ENTITY = re.compile(r"&(?:lt|gt|amp|quot|apos|#\d+|#x[0-9A-Fa-f]+);")
# A citation <sup> may hold, besides its citation xrefs, only numbers and separators ("1-3", "4,5").
_SUP_FILLER = re.compile(r"^[\s\d,;" + EN_DASH + r"-]*$")
# Footnote xrefs whose bare marker ("a", "*", "1") means nothing once the footnote is gone. A bare number
# pointing at a figure or table ("Fig. <xref>1</xref>") is NOT a marker: it is the figure's name, kept.
FOOTNOTE_TYPES = frozenset({"fn", "table-fn"})
# A bare footnote marker: a symbol or number of up to 4 characters, or one letter.
_BARE_MARKER = re.compile(r"^(?:[\W\d_]{1,4}|[A-Za-z])$")

# Filler words left in a bracket group once its markers are taken out; a group of only these goes whole. The
# pointer phrases ("as shown in", "Supporting Information", "Extended Data") only ever lead to a dropped target.
FILLER_WORDS = frozenset({
    "see", "also", "and", "or", "e.g", "eg", "cf", "c.f", "i.e", "for", "review", "reviewed", "in", "ref", "refs",
    "reference", "references", "supplementary", "supplemental", "additional", "file", "files", "figure",
    "figures", "fig", "figs", "table", "tables", "panel", "panels", "appendix", "online", "material", "materials",
    "as", "shown", "presented", "given", "listed", "provided", "data", "extended", "supporting", "information",
    "esm", "from",
})  # fmt: skip
# In a group holding a citation, author names may be left too ("(Doyle et al., <xref>2015</xref>)").
AUTHOR_WORDS = frozenset({"et", "al", "van", "von", "de", "der", "den", "la", "le", "del", "da", "du", "press"})
_PANEL_OR_NUMBER = re.compile(r"^(?:[A-Za-z]|[A-Za-z]?\d+[A-Za-z]{0,2})$")
_AUTHOR_NAME = re.compile(r"^[A-Z][\w'" + chr(0x2019) + r"-]*$")

# Connector words that go with a reference removed from a mixed group: "(OR 1.2; see Figure 2)", and the
# "Figure" left when only the number was tagged ("(Figure <xref>2</xref>, p < 0.01)" becomes "(p < 0.01)").
_CONNECTORS = r"(?i:(?:see|also|e\.g\.,?|cf\.|figures?|figs?\.?|tables?|supplementary|supplemental)\s+)*"
_CHAIN = re.compile(
    re.escape(REMOVED_MARK) + r"(?:\s*(?:,|;|and|&|" + EN_DASH + r"|-)\s*" + re.escape(REMOVED_MARK) + r")+"
)
_SEP_BEFORE_REMOVED = re.compile(r"\s*[,;]\s*" + _CONNECTORS + re.escape(REMOVED_MARK))
# a pointer word right before a removed reference, with no separator: "(from Fig. <xref>3i</xref>; n = 8)"
_WORD_BEFORE_REMOVED = re.compile(r"(?i:\s*\b(?:see|figures?|figs?\.?|tables?)\s*)+" + re.escape(REMOVED_MARK))
_LEADING_REMOVED = re.compile(r"^\s*" + _CONNECTORS + re.escape(REMOVED_MARK) + r"\s*[,;]?\s*")
# A run of markers joined only by separators, outside any bracket group: "levels [3]-[5], with" in sources
# that put the brackets inside each xref. Collapsed to its first marker when every marker in it is a citation,
# so the dash between them goes with them (seen in PMC3695948).
_MARKER_RUN = re.compile(_MARKER.pattern + r"(?:\s*[,;" + EN_DASH + r"-]\s*" + _MARKER.pattern + r")+")
# A panel letter written right after a tagged figure number: "Figure <xref>6</xref>A" or "...6</xref>A, B"
# (seen in PMC11115458). In a mixed group it goes with the reference.
_PANEL_TAIL = re.compile(
    _MARKER.pattern
    + r"([A-Za-z]{1,2}(?:\s*(?:,|and|&|"
    + EN_DASH
    + r"|-)\s*[A-Za-z]{1,2})*)"
    # followed by a separator, the group's end, or a dash and the next figure: "Figures <xref>5</xref>B-<xref>5</xref>E"
    + r"(?=\s*[,;)\]]|\s*$|\s*["
    + EN_DASH
    + r"-]\s*"
    + OPEN
    + ")"
)


class ExtractError(Exception):
    """The article cannot be extracted under the rules (a stop: a stop rule fired, or a case never seen)."""


@dataclass
class Marker:
    """One cross-reference held back until its surroundings are known."""

    kind: str  # "citation" (numeric or year-only), "author-year", or "removed-target"
    text: str  # the xref's own text, normalised
    ref_type: str = ""  # the xref's ref-type (a bare marker is removed only for footnote types)


@dataclass
class Article:
    """One article's clean text and the counts the report is built from."""

    pmcid: str
    title: str
    blocks: list[dict]
    dropped_words: collections.Counter = field(default_factory=collections.Counter)  # words per reason
    dropped_sections: list[dict] = field(default_factory=list)  # reason, path, words
    boxes: list[dict] = field(default_factory=list)  # label, path, words, dropped
    counts: collections.Counter = field(default_factory=collections.Counter)  # citations, groups, emails, ...
    kept_titles: list[str] = field(default_factory=list)  # kept body section titles (inventory key form)
    # Per block, the source element's own text before any cleaning (never written out): the quality checks
    # compare the two, so debris the source already had is told apart from debris the cleaning made.
    sources: list[str] = field(default_factory=list)

    @property
    def clean_text(self) -> str:
        """The article's clean text: blocks joined by a blank line (the offsets in each block point into it)."""
        return "\n\n".join(block["text"] for block in self.blocks)

    @property
    def clean_words(self) -> int:
        return len(self.clean_text.split())

    def record(self) -> dict:
        """The frozen form of the article (one line of `data/text/articles.jsonl`)."""
        return {"pmcid": self.pmcid, "title": self.title, "blocks": self.blocks}


def _local(tag) -> str:
    """The tag without a namespace, with every MathML element reported as "mathml" (a comment has a non-str tag)."""
    if not isinstance(tag, str):
        return ""
    return "mathml" if tag.startswith(MATHML_NS) else tag


class _Extractor:
    """Walks one article once; every element whose text is taken (or dropped) is recorded, so none is read twice."""

    def __init__(self, pmcid: str) -> None:
        self.article = Article(pmcid=pmcid, title="", blocks=[])
        self.seen: set[int] = set()
        self.markers: list[Marker] = []
        self.offset = 0

    # ---- bookkeeping -------------------------------------------------------------------------------------------
    def _visit(self, element: ET.Element) -> None:
        """Record that `element` is being read; a second visit is an extraction bug and stops the run."""
        if id(element) in self.seen:
            raise ExtractError(f"{self.article.pmcid}: <{element.tag}> read twice")
        self.seen.add(id(element))

    def _drop(self, element: ET.Element, reason: str) -> None:
        """Remove an element with all its text, counting its words under `reason`."""
        self._visit(element)
        for inner in element.iter():
            if inner is not element:
                self._visit(inner)
        self.article.dropped_words[reason] += words(element)

    def _consume(self, element: ET.Element) -> None:
        """Mark a dropped subtree as handled; parts already read (its title, used for the path) are skipped."""
        for inner in element.iter():
            if id(inner) not in self.seen:
                self.seen.add(id(inner))

    def _emit(self, path: str, kind: str, raw: str, source: ET.Element) -> None:
        """Finish a block's text and append it (an empty block, such as a paragraph that held only a table, is skipped)."""
        text = self._finish(raw)
        if not text:
            self.article.counts["blocks empty after cleaning"] += 1
            return
        if self.article.blocks:
            self.offset += 2  # the "\n\n" between blocks in `clean_text`
        self.article.blocks.append(
            {"path": path, "kind": kind, "text": text, "start": self.offset, "end": self.offset + len(text)}
        )
        self.article.sources.append(normalise_text("".join(source.itertext())))
        self.offset += len(text)

    # ---- inline text -------------------------------------------------------------------------------------------
    def _inline(self, element: ET.Element, deferred: list | None = None) -> str:
        """The raw text of `element` (markers and private marks still in), walking its children in order."""
        self._visit(element)
        out = [element.text or ""]
        for child in element:
            out.append(self._child(child, deferred))
            out.append(child.tail or "")
        return "".join(out)

    def _child(self, child: ET.Element, deferred: list | None) -> str:
        tag = _local(child.tag)
        if tag == "":  # an XML comment or processing instruction: no text of its own
            return ""
        if tag in REMOVED or tag == "mathml":
            self._drop(child, tag)
            return REMOVED_MARK
        if tag == "xref":
            return self._xref(child)
        if tag == "sup" and self._is_citation_sup(child):
            self._drop(child, "citation markers")
            self.article.counts["citation superscripts"] += 1
            return self._marker("citation", "")
        if tag == "break":
            self._visit(child)
            return " "
        if tag == "email":
            self._drop(child, "email")
            self.article.counts["emails removed"] += 1
            return REMOVED_MARK
        if tag == "list":
            return LINE + self._list_lines(child) + LINE
        if tag == "boxed-text":
            # A box inside a paragraph is lifted out and handled as its own element after the paragraph.
            if deferred is None:
                raise ExtractError(f"{self.article.pmcid}: a box inside a box or a title")
            deferred.append(child)
            return REMOVED_MARK
        text = self._inline(child, deferred)
        return f" {text} " if tag in SPACED else text

    def _list_lines(self, element: ET.Element) -> str:
        """A list as LINE-separated items; a nested list's items follow on their own lines."""
        self._visit(element)
        lines = []
        for item in element:
            tag = _local(item.tag)
            if tag == "list-item":
                lines.append(self._inline(item))
            elif tag == "":
                continue
            elif tag in REMOVED:
                self._drop(item, tag)  # a list's own title or label
            else:
                lines.append(self._inline(item))
        return LINE.join(lines)

    def _is_citation_sup(self, sup: ET.Element) -> bool:
        """A superscript holding only citation xrefs plus numbers and separators ("1,2", "3-5")."""
        refs = sup.findall("xref")
        if not refs or any(x.get("ref-type") not in CITATION_TYPES for x in refs) or len(sup) != len(refs):
            return False
        loose = (sup.text or "") + "".join(x.tail or "" for x in refs)
        return bool(_SUP_FILLER.match(loose))

    def _marker(self, kind: str, text: str, ref_type: str = "") -> str:
        self.markers.append(Marker(kind, text, ref_type))
        return f"{OPEN}{len(self.markers) - 1}{CLOSE}"

    def _xref(self, xref: ET.Element) -> str:
        ref_type = xref.get("ref-type")
        text = normalise_text(" ".join(xref.itertext()))
        if ref_type in CITATION_TYPES:
            self._drop(xref, "citation markers")
            # Letters in the text mean an author name ("Smith et al., 2010"); otherwise a number or a year alone.
            kind = "author-year" if re.search(r"[A-Za-z]{2,}", text) else "citation"
            return self._marker(kind, text)
        if ref_type in REMOVED_TARGET_TYPES:
            self._drop(xref, "reference to a removed target")
            return self._marker("removed-target", text, ref_type)
        # sec, boxed-text, untyped: the target is kept, so the words stay (their inner markup joined as usual)
        self.article.counts["cross-references kept as words"] += 1
        return self._inline(xref)

    # ---- finishing a block: groups, leftover markers, emails, tidy -----------------------------------------------
    def _finish(self, raw: str) -> str:
        text = self._resolve_groups(raw)
        text = _MARKER_RUN.sub(self._collapse_citation_run, text)
        text = _MARKER.sub(self._resolve_loose, text)
        text = _EMAIL.sub(self._remove_email, text)
        text = _ENTITY.sub(self._decode_entity, text)
        text = _tidy(text)
        lines = (normalise_text(line) for line in text.split(LINE))
        return "\n".join(line for line in lines if line)

    def _resolve_groups(self, text: str) -> str:
        """Decide every innermost bracket group holding a marker; groups without one are masked and kept."""
        while True:
            match = _GROUP.search(text)
            if match is None:
                break
            inner = match.group(1) if match.group(1) is not None else match.group(2)
            opener, closer = ("(", ")") if match.group(1) is not None else ("[", "]")
            # a removal mark counts too: "[(<xref>195</xref>), reviewed by (<xref>200</xref>)]" is nested
            if _MARKER.search(inner) or REMOVED_MARK in inner:
                replacement = self._decide_group(inner, opener, closer)
            else:
                replacement = MASK[opener] + inner + MASK[closer]
            text = text[: match.start()] + replacement + text[match.end() :]
        return text.translate(str.maketrans(UNMASK))

    def _decide_group(self, inner: str, opener: str, closer: str) -> str:
        found = [self.markers[int(n)] for n in _MARKER.findall(inner)]
        has_citation = any(m.kind != "removed-target" for m in found)
        residue = _MARKER.sub(" ", inner).replace(REMOVED_MARK, " ").translate(str.maketrans(UNMASK))
        if all(_is_filler(token, has_citation) for token in _TOKEN_SPLIT.split(residue) if token):
            self.article.counts["bracket groups removed whole"] += 1
            return REMOVED_MARK
        # MIXED: the group keeps its own content and loses only the markers (with their separators).
        self.article.counts["mixed bracket groups kept"] += 1
        kept = _PANEL_TAIL.sub(self._drop_panel_tail, inner)
        kept = _MARKER.sub(REMOVED_MARK, kept)
        kept = _CHAIN.sub(REMOVED_MARK, kept)
        kept = _SEP_BEFORE_REMOVED.sub(REMOVED_MARK, kept)
        kept = _WORD_BEFORE_REMOVED.sub(REMOVED_MARK, kept)
        kept = _LEADING_REMOVED.sub("", kept)
        return MASK[opener] + kept + MASK[closer]

    def _drop_panel_tail(self, match: re.Match) -> str:
        """Keep only the marker when it points at a removed figure or table (its panel letters go with it)."""
        if self.markers[int(match.group(1))].kind != "removed-target":
            return match.group(0)
        self.article.counts["panel letters removed with their figure"] += 1
        return match.group(0)[: match.start(2) - match.start(0)]

    def _collapse_citation_run(self, match: re.Match) -> str:
        """A run of citation markers outside brackets becomes its first marker, so no "-" or "," is left between."""
        run = _MARKER.findall(match.group(0))
        if any(self.markers[int(n)].kind != "citation" for n in run):
            return match.group(0)
        self.article.counts["citation runs collapsed"] += 1
        return f"{OPEN}{run[0]}{CLOSE}"

    def _resolve_loose(self, match: re.Match) -> str:
        """A marker outside any bracket group."""
        marker = self.markers[int(match.group(1))]
        if marker.kind == "citation":
            self.article.counts["citations removed"] += 1
            return REMOVED_MARK
        if marker.kind == "author-year" and marker.text[:1] in "([":
            self.article.counts["citations removed"] += 1
            return REMOVED_MARK
        if marker.kind == "author-year":
            name = _YEAR_PART.sub("", marker.text).strip()
            self.article.counts["narrative citations kept as names"] += 1
            return name or REMOVED_MARK
        if marker.ref_type in FOOTNOTE_TYPES and _BARE_MARKER.match(marker.text):
            self.article.counts["bare footnote markers removed"] += 1
            return REMOVED_MARK
        self.article.counts["in-sentence references kept as words"] += 1
        return marker.text

    def _decode_entity(self, match: re.Match) -> str:
        self.article.counts["entity debris decoded"] += 1
        return html.unescape(match.group(0))

    def _remove_email(self, match: re.Match) -> str:
        address = match.group(0).rstrip(".")
        trailing = match.group(0)[len(address) :]
        if address in LEAK_ALLOWLIST:
            return match.group(0)
        self.article.counts["emails removed"] += 1
        return REMOVED_MARK + trailing

    # ---- block structure -----------------------------------------------------------------------------------------
    def _title(self, element: ET.Element) -> str:
        """An element's `<title>` as clean text ("" when it has none); the title element is marked as read."""
        title = element.find("title")
        if title is None:
            return ""
        return normalise_text(self._finish(self._inline(title, deferred=None)).replace("\n", " "))

    def container(self, element: ET.Element, path: str, in_abstract: bool = False) -> None:
        """Turn the children of a section, box, abstract or body into blocks, in document order."""
        untitled = {"section": 0, "box": 0}
        block_path = path or "Body"  # path "" is the body itself: its loose paragraphs sit under "Body"
        for child in element:
            tag = _local(child.tag)
            if tag == "" or id(child) in self.seen:
                continue  # a comment, or a part already read (a title is the path; a box caption, by `_box`)
            if tag == "sec":
                self._section(child, path, untitled, in_abstract)
            elif tag == "p":
                deferred: list = []
                self._emit(block_path, "paragraph", self._inline(child, deferred), child)
                for box in deferred:
                    self._box(box, block_path, untitled)
            elif tag == "list":
                self._emit(block_path, "list", self._list_lines(child), child)
            elif tag == "disp-quote":
                self._emit(block_path, "quote", self._inline(child), child)
            elif tag == "boxed-text":
                self._box(child, block_path, untitled)
            elif tag in REMOVED or tag == "mathml":
                self._drop(child, tag)
            else:
                # Not seen in the 500 articles: kept as a paragraph and counted, so a new shape is visible.
                self.article.counts[f"unlisted block <{tag}> kept as a paragraph"] += 1
                self._emit(block_path, "paragraph", self._inline(child), child)

    def _section(self, sec: ET.Element, parent: str, untitled: dict, in_abstract: bool) -> None:
        title = self._title(sec)
        if not title:
            untitled["section"] += 1
        name = title or f"(untitled {untitled['section']})"
        path = f"{parent} > {name}" if parent else name
        # The same approved drop list applies in the body and in the abstract's sub-sections.
        reason = rules.section_drop_reason(sec.get("sec-type"), title)
        if reason:
            self._drop_section(sec, reason, path)
            return
        self._visit(sec)
        if title and not in_abstract:
            # Keyed exactly as the inventory keys titles (pieces joined with spaces), so the check compares
            # like with like; the abstract's sub-headings were never part of the reviewed body table.
            raw = sec.find("title")
            self.article.kept_titles.append(title_key(normalise_text(" ".join(raw.itertext()))))
        self.container(sec, path, in_abstract)

    def _drop_section(self, sec: ET.Element, reason: str, path: str) -> None:
        self._consume(sec)
        count = words(sec)
        self.article.dropped_words[f"section: {reason}"] += count
        self.article.dropped_sections.append({"reason": reason, "path": path, "words": count})

    def _box(self, box: ET.Element, parent: str, untitled: dict) -> None:
        caption = box.find("caption")
        title = self._title(box) or (self._title(caption) if caption is not None else "")
        label = title or " ".join(normalise_text(" ".join(box.itertext())).split()[:6])
        count = words(box)
        if rules.is_summary_box(label):
            self._consume(box)
            self.article.dropped_words["summary box"] += count
            self.article.boxes.append({"label": label, "path": parent, "words": count, "dropped": True})
            return
        if not title:
            untitled["box"] += 1
        path = f"{parent} > {title or f'(untitled box {untitled["box"]})'}"
        self.article.boxes.append({"label": label, "path": parent, "words": count, "dropped": False})
        self._visit(box)
        if caption is not None:
            # The caption's title is the path; anything else in the caption is dropped like any caption.
            self._visit(caption)
            for child in caption:
                if _local(child.tag) != "title":
                    self._drop(child, "caption")
        self.container(box, path)

    def abstract(self, root: ET.Element) -> None:
        """The abstract: the main (untyped) one; else the single typed one; the rest counted as dropped."""
        found = root.findall("front/article-meta/abstract")
        main = [a for a in found if a.get("abstract-type") is None]
        if len(main) > 1:
            raise ExtractError(f"{self.article.pmcid}: {len(main)} untyped abstracts (never seen; needs a rule)")
        if main:
            chosen = main[0]
        elif len(found) == 1:
            chosen = found[0]
            self.article.counts["typed abstract kept (no main abstract)"] += 1
        elif not found:
            self.article.counts["no abstract"] += 1
            return
        else:
            raise ExtractError(f"{self.article.pmcid}: several typed abstracts and no main one (needs a rule)")
        for other in found:
            if other is not chosen:
                self._drop(other, f"abstract: {other.get('abstract-type')}")
        self._visit(chosen)
        title = chosen.find("title")
        if title is not None:
            self._visit(title)  # "Abstract" is the path already; its own title is never repeated
            for inner in title.iter():
                if inner is not title:
                    self._visit(inner)
        # Its back-matter sub-sections ("Supplementary Information", "Funding") are dropped by the same list as
        # the body's (41 blocks, 510 words of boilerplate in 39 of the 500 articles).
        self.container(chosen, "Abstract", in_abstract=True)


def _is_filler(token: str, has_citation: bool) -> bool:
    """True when a word left in a bracket group carries no content of its own."""
    bare = token.rstrip(".").casefold()
    if bare in FILLER_WORDS or _PANEL_OR_NUMBER.match(token.rstrip(".")):
        return True
    if has_citation:
        return bare in AUTHOR_WORDS or bool(_YEAR.fullmatch(token)) or bool(_AUTHOR_NAME.match(token.rstrip(".")))
    return False


def _tidy(text: str) -> str:
    """Close up spaces and punctuation at removal sites only, then drop the marks."""
    mark = re.escape(REMOVED_MARK)
    # \s includes the no-break space many sources put before a citation ("disorders&#160;[14]"); LINE is not
    # whitespace, so the line breaks inside a list survive
    text = re.sub(r"\s*" + mark + r"(?:\s*" + mark + r")*\s*", REMOVED_MARK, text)
    # a bracket pair that held only removed things ("the mean (<formula>)") goes with them
    text = re.sub(r"[(\[]" + mark + r"[,;]?[)\]]", REMOVED_MARK, text)
    text = re.sub(mark + r"+", REMOVED_MARK, text)
    # a separator left between a removal and a closing bracket: "(data shown elsewhere [24],)"
    text = re.sub(mark + r"[,;](?=[)\]])", "", text)
    # before closing punctuation the mark and a separator just before it go: "disease, [1]." -> "disease.";
    # so does a dash that only introduced the removed citation: "instruments - (67); ii)" -> "instruments; ii)"
    text = re.sub(r"(?:[,;]|\s[" + EN_DASH + r"-])?" + mark + r"(?=[.,;:!?)\]])", "", text)
    text = re.sub(r"(?<=[(\[])" + mark, "", text)  # just after an opening bracket
    return text.replace(REMOVED_MARK, " ")


def extract_article(pmcid: str, root: ET.Element) -> Article:
    """Clean text for one parsed article (the root article only; `<sub-article>` and `<back>` are never read)."""
    extractor = _Extractor(pmcid)
    title_group = root.find("front/article-meta/title-group/article-title")
    if title_group is not None:
        extractor.article.title = normalise_text(extractor._finish(extractor._inline(title_group)).replace("\n", " "))
    extractor.abstract(root)
    body = root.find("body")
    if body is not None:
        extractor._visit(body)
        extractor.container(body, "")
    return extractor.article
