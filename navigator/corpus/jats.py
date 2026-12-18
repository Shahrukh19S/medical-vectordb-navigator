"""Read what the gate needs from an article's JATS XML: licence URL, article-type headings and body text.

JATS is the XML format PubMed Central stores articles in. The licence statement sits in
`<front>/<article-meta>/<permissions>/<license>`, but publishers write it in different ways (all seen in real
PMC files), so the reader tries each form in a fixed order and reports which one it used:
1. `<ali:license_ref>` text (the NISO "Access and License Indicators" element: machine-readable, preferred);
2. an `xlink:href` attribute on `<license>` itself;
3. an `<ext-link xlink:href>` inside the human-readable `<license-p>` paragraph;
otherwise none (the licence is free text only), which means "version unknown", never a disagreement.

The article-type HEADING is the journal's own label for what the item is ("Research Article", "Opinion",
"Study Protocol"), kept in `<article-categories>` in a subject group typed "heading" (some journals leave the
group untyped). Discipline subjects ("Health Policy", "Endocrinology") sit in other groups and are not
headings, so a topic subject can never be mistaken for an article type.

Parsing uses the standard library's ElementTree: it does not fetch external entities or DTDs, so a file
cannot make the parser reach the network.
"""

# xml.etree.ElementTree: standard-library XML parser
import xml.etree.ElementTree as ET

# dataclasses: a small typed result instead of a loose tuple
from dataclasses import dataclass, field

# Subject-group types that hold the article-type heading (None = an untyped group, used by some journals).
HEADING_GROUP_TYPES = {"heading", None}

ALI = "{http://www.niso.org/schemas/ali/1.0/}"
XLINK = "{http://www.w3.org/1999/xlink}"


@dataclass(frozen=True)
class JatsFacts:
    """What one article's XML tells the gate."""

    licence_url: str | None  # the URL found, or None
    licence_form: str  # "ali:license_ref", "license@xlink:href", "license-p/ext-link" or "none"
    body_words: int  # words in <body> (0 when the article has no body)
    headings: tuple[str, ...] = ()  # the article-type headings, as written
    body_text: str = field(default="", repr=False)  # the body's text, for the topic-relevance check


def _first_cc_url(candidates: list[str | None]) -> str | None:
    for value in candidates:
        if value and "creativecommons.org" in value:
            return value.strip()
    return None


def _headings(categories: ET.Element | None, inherited: str | None = None) -> list[str]:
    """Article-type headings, including those in nested subject groups (JATS allows nesting).

    A nested group without its own type inherits its parent's, so subjects nested under a "Discipline" group
    stay disciplines and are never read as article types.
    """
    found: list[str] = []
    if categories is None:
        return found
    for group in categories.findall("subj-group"):
        group_type = group.get("subj-group-type") or inherited
        if group_type in HEADING_GROUP_TYPES:
            found += [" ".join("".join(s.itertext()).split()) for s in group.findall("subject")]
        found += _headings(group, group_type)
    return found


def read_jats(xml_bytes: bytes) -> JatsFacts:
    """Parse JATS XML: the licence URL and its form, the body word count, the article-type headings and the body text."""
    root = ET.fromstring(xml_bytes)  # PMC XML; ElementTree resolves no external entities
    url, form = None, "none"
    licences = root.findall(".//front//permissions/license") or root.findall(".//permissions/license")
    for licence in licences:
        url = _first_cc_url([ref.text for ref in licence.iter(f"{ALI}license_ref")])
        if url:
            form = "ali:license_ref"
            break
        url = _first_cc_url([licence.get(f"{XLINK}href")])
        if url:
            form = "license@xlink:href"
            break
        url = _first_cc_url([link.get(f"{XLINK}href") for link in licence.iter("ext-link")])
        if url:
            form = "license-p/ext-link"
            break
    body = root.find(".//body")
    text = " ".join(body.itertext()) if body is not None else ""
    headings = tuple(_headings(root.find(".//article-categories")))
    return JatsFacts(
        licence_url=url, licence_form=form, body_words=len(text.split()), headings=headings, body_text=text
    )
