"""Structural inventory of the manifest's JATS files: what the XML contains, counted, before any rule is written.

Publishers write JATS unevenly (section names, nesting, where tables and abstracts sit), so the keep or drop
rules for clean text are drawn from this measured inventory rather than from assumptions. The inventory
records COUNTS, section TITLES and a few-word label per box, never article text, so it can be committed.

What is read, matching the clean-text rules: only the root article (the root `<front>` abstracts and the root
`<body>`); `<sub-article>` (reviewer reports, replies) and `<back>` are counted as present but never read.

How words are counted, everywhere in this report: the element's text pieces joined with spaces, then split on
whitespace (so "what's" is one word and "HbA<sub>1c</sub>" counts as two pieces). The number is a size measure
for comparing parts of the corpus, not the clean text's own count (the clean-text report states its own).
"""

# collections: Counter tallies, defaultdict for per-title records
import collections

# xml.etree.ElementTree: the parsed article type
import xml.etree.ElementTree as ET

# pathlib.Path: the raw folder
from pathlib import Path

# the verified reader and the title matching form
from navigator.corpus import RAW_DIR
from navigator.text.normalise import normalise_text, title_key
from navigator.text.source import read_article

MATHML = "{http://www.w3.org/1998/Math/MathML}math"

# Element kinds inside the body whose presence and size the keep or drop rules have to decide on.
BODY_KINDS = (
    "table-wrap", "fig", "fn", "list", "def-list", "boxed-text", "disp-quote", "disp-formula", "inline-formula",
    "supplementary-material", "media", "graphic", "statement", "code", "preformat",
)  # fmt: skip

# A box with no title is described by its first few words so a summary box ("Highlights ...") can be matched.
BOX_LABEL_WORDS = 6


def words(element: ET.Element) -> int:
    """Whitespace-separated pieces of all text inside `element` (the counting method stated above)."""
    return len(" ".join(element.itertext()).split())


def _title(element: ET.Element) -> str:
    """The element's own `<title>` as normalised text, or "" when it has none or it is empty."""
    title = element.find("title")
    return normalise_text(" ".join(title.itertext())) if title is not None else ""


def _own_words(section: ET.Element) -> int:
    """Words in a section excluding its title and its sub-sections, so nested sections are never counted twice."""
    title = section.find("title")
    return words(section) - (words(title) if title is not None else 0) - sum(words(s) for s in section.findall("sec"))


class Inventory:
    """Running tallies over many articles; `record()` turns them into the committed report."""

    def __init__(self) -> None:
        self.articles = 0
        self.files = collections.Counter()  # file-level facts: how many files have X
        self.abstract_types = collections.Counter()
        self.typed_only = []  # (pmcid, type) for articles whose only abstracts are typed
        self.no_abstract = []
        self.kinds = collections.defaultdict(lambda: {"files": 0, "count": 0, "words": 0})
        self.xref_types = collections.Counter()
        self.sec_types = collections.defaultdict(lambda: {"count": 0, "files": 0})
        self.titles = collections.defaultdict(
            lambda: {
                "count": 0,
                "files": 0,
                "top_level": 0,
                "nested": 0,
                "own_words": 0,
                "written": collections.Counter(),
            }
        )
        self.depths = collections.Counter()
        self.untitled_sections = 0
        self.boxes = []

    def add(self, pmcid: str, root: ET.Element) -> None:
        """Count one parsed article."""
        self.articles += 1
        self._abstracts(pmcid, root)
        if root.find(".//sub-article") is not None:
            self.files["with_sub_article"] += 1
        body = root.find("body")
        if body is None:
            self.files["no_root_body"] += 1
            return
        self._elements(body)
        self._sections(body)
        self._boxes(pmcid, body)

    def _abstracts(self, pmcid: str, root: ET.Element) -> None:
        found = root.findall("front/article-meta/abstract")
        types = [a.get("abstract-type") for a in found]
        for kind in types:
            self.abstract_types[kind or "(main, untyped)"] += 1
        if len(found) > 1:
            self.files["with_several_abstracts"] += 1
        if not found:
            self.no_abstract.append(pmcid)
        elif None not in types:
            self.typed_only.append({"pmcid": pmcid, "types": sorted(types)})

    def _elements(self, body: ET.Element) -> None:
        for kind in BODY_KINDS:
            found = list(body.iter(kind))
            if found:
                entry = self.kinds[kind]
                entry["files"] += 1
                entry["count"] += len(found)
                entry["words"] += sum(words(e) for e in found)
        if any(True for _ in body.iter(MATHML)):
            self.kinds["mathml"]["files"] += 1
        for xref in body.iter("xref"):
            self.xref_types[xref.get("ref-type") or "(none)"] += 1
        paragraphs = list(body.iter("p"))
        self.files["with_nested_p"] += any(p.find(".//p") is not None for p in paragraphs)
        loose = body.findall("p")
        if loose:
            self.files["with_loose_p"] += 1
            self.files["loose_p_paragraphs"] += len(loose)
        breaks = sum(1 for _ in body.iter("break"))
        if breaks:
            self.files["with_break"] += 1
            self.files["break_elements"] += breaks

    def _sections(self, body: ET.Element) -> None:
        seen_types, seen_titles = set(), set()

        def walk(section: ET.Element, depth: int) -> None:
            self.depths[depth] += 1
            kind = section.get("sec-type")
            if kind:
                self.sec_types[kind]["count"] += 1
                seen_types.add(kind)
            title = _title(section)
            if not title:
                self.untitled_sections += 1
            else:
                entry = self.titles[title_key(title)]
                entry["count"] += 1
                entry["top_level" if depth == 1 else "nested"] += 1
                entry["own_words"] += _own_words(section)
                entry["written"][title] += 1
                seen_titles.add(title_key(title))
            for child in section.findall("sec"):
                walk(child, depth + 1)

        for top in body.findall("sec"):
            walk(top, 1)
        for kind in seen_types:
            self.sec_types[kind]["files"] += 1
        for key in seen_titles:
            self.titles[key]["files"] += 1

    def _boxes(self, pmcid: str, body: ET.Element) -> None:
        for box in body.iter("boxed-text"):
            # A box's title sits either directly in it or inside its <caption> (both forms occur).
            caption = box.find("caption")
            title = _title(box) or (_title(caption) if caption is not None else "")
            self.boxes.append(
                {
                    "pmcid": pmcid,
                    "title": title or None,
                    # the opening words, so an untitled summary box can still be matched by its first phrase
                    "opening": " ".join(normalise_text(" ".join(box.itertext())).split()[:BOX_LABEL_WORDS]),
                    "words": words(box),
                    "lists": sum(1 for _ in box.iter("list")),
                    # Sections INSIDE a box are not part of the article's section tree (walked above), so they
                    # are counted here: the box rules, not the section drop list, decide on them.
                    "sections": sum(1 for _ in box.iter("sec")),
                }
            )

    def record(self) -> dict:
        """The committed report: plain dicts and lists only, so `records.serialise` gives stable bytes."""
        return {
            "counting": "words = an element's text pieces joined with spaces, split on whitespace",
            "articles": self.articles,
            "files": dict(self.files),
            "abstracts": {
                "types": dict(self.abstract_types),
                "typed_only": sorted(self.typed_only, key=lambda e: e["pmcid"]),
                "none": sorted(self.no_abstract),
            },
            "body_elements": {k: dict(v) for k, v in self.kinds.items()},
            "xref_types": dict(self.xref_types),
            "sec_types": {k: dict(v) for k, v in self.sec_types.items()},
            "section_depths": {str(k): v for k, v in sorted(self.depths.items())},
            "untitled_sections": self.untitled_sections,
            "section_titles": {
                key: {**{k: v for k, v in e.items() if k != "written"}, "as_written": e["written"].most_common(1)[0][0]}
                for key, e in self.titles.items()
            },
            "distinct_section_titles": len(self.titles),
            "boxes": sorted(self.boxes, key=lambda b: (b["pmcid"], b["opening"])),
        }


def build_inventory(articles: list[dict], raw_dir: Path = RAW_DIR) -> dict:
    """Inventory every manifest article (each raw file md5-checked first; a bad file stops the run)."""
    inventory = Inventory()
    for article in articles:
        inventory.add(article["pmcid"], read_article(article, raw_dir))
    return inventory.record()
