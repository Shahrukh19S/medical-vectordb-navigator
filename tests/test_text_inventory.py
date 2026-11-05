"""Offline tests for the clean-text inputs: the verified raw reader, title normalisation and the inventory.

Every article here is a few lines of hand-written JATS, so each structural case (nested sections, an untitled
section, loose paragraphs, extra abstracts, a sub-article, a box) is visible in the test itself and no real
article text is copied into the repo.
"""

# hashlib: give a fake article the md5 the manifest would record
import hashlib

# pytest: fixtures and expected errors
import pytest

# modules under test
from navigator import records
from navigator.text import inventory
from navigator.text.normalise import normalise_text, title_key
from navigator.text.source import RawFileError, read_article

ARTICLE = """<article>
<front><article-meta>
  <abstract><p>Main abstract.</p></abstract>
  <abstract abstract-type="graphical"><p>Picture summary.</p></abstract>
</article-meta></front>
<body>
  <p>Loose paragraph before any section.</p>
  <sec sec-type="intro"><title>Introduction</title><p>Intro text here.</p></sec>
  <sec sec-type="methods"><title>Methods</title>
    <sec><title>What&#8217;s measured</title><p>Outer <p>inner</p> words.</p></sec>
    <sec><p>A section with no title.</p></sec>
  </sec>
  <sec><title>Results</title>
    <p>See <xref ref-type="bibr">1</xref> and <xref ref-type="fig">Figure 1</xref>.</p>
    <table-wrap><table><tr><td>cell one two</td></tr></table></table-wrap>
    <boxed-text><p>Highlights first point of the box text</p><list><list-item><p>x</p></list-item></list></boxed-text>
    <boxed-text><caption><title>Research in context</title></caption><p>Evidence before.</p></boxed-text>
  </sec>
</body>
<sub-article><body><p>Reviewer report, never read.</p></body></sub-article>
</article>"""

TYPED_ONLY = """<article><front><article-meta>
<abstract abstract-type="executive-summary"><p>Only summary.</p></abstract>
</article-meta></front><body><sec><title>Introduction</title><p>Text.</p></sec></body></article>"""


def _store(tmp_path, pmcid: str, xml: str) -> dict:
    """Write a fake raw file the way the gate names it and return its manifest entry."""
    data = xml.encode("utf-8")
    (tmp_path / f"{pmcid}.1.xml").write_bytes(data)
    return {"pmcid": pmcid, "pmc_version": 1, "raw_md5": hashlib.md5(data).hexdigest()}


@pytest.fixture
def report(tmp_path):
    articles = [_store(tmp_path, "PMC1", ARTICLE), _store(tmp_path, "PMC2", TYPED_ONLY)]
    return inventory.build_inventory(articles, raw_dir=tmp_path)


def test_missing_raw_file_stops(tmp_path):
    with pytest.raises(RawFileError, match="missing"):
        read_article({"pmcid": "PMC9", "pmc_version": 1, "raw_md5": "0"}, tmp_path)


def test_changed_raw_file_stops(tmp_path):
    entry = _store(tmp_path, "PMC1", ARTICLE)
    (tmp_path / "PMC1.1.xml").write_bytes(b"<article/>")  # edited after the gate recorded its md5
    with pytest.raises(RawFileError, match="changed"):
        read_article(entry, tmp_path)


def test_normalise_text_removes_invisible_characters_and_collapses_spaces():
    # NBSP between words, a soft hyphen inside a word, a zero-width space, and a decomposed "e" + accent
    assert normalise_text("  type\u00a02  dia\u00adbe\u200btes  cafe\u0301 ") == "type 2 diabetes caf\u00e9"


def test_title_key_folds_case_and_curly_apostrophes():
    assert title_key("What\u2019s new?") == title_key("WHAT'S NEW?") == "what's new?"


def test_abstract_types_and_typed_only_articles(report):
    assert report["abstracts"]["types"] == {"(main, untyped)": 1, "graphical": 1, "executive-summary": 1}
    assert report["abstracts"]["typed_only"] == [{"pmcid": "PMC2", "types": ["executive-summary"]}]
    assert report["files"]["with_several_abstracts"] == 1


def test_sections_titles_and_depths(report):
    titles = report["section_titles"]
    # the curly apostrophe in the source matches the straight-apostrophe key; the written form is kept
    assert titles["what's measured"]["as_written"] == "What\u2019s measured"
    assert titles["what's measured"]["nested"] == 1
    assert titles["introduction"] == {
        "count": 2, "files": 2, "top_level": 2, "nested": 0, "own_words": 4, "as_written": "Introduction",
    }  # fmt: skip
    assert report["untitled_sections"] == 1
    assert report["section_depths"] == {"1": 4, "2": 2}
    assert report["sec_types"]["methods"] == {"count": 1, "files": 1}


def test_body_structure_facts(report):
    assert report["files"]["with_loose_p"] == 1
    assert report["files"]["with_nested_p"] == 1
    assert report["files"]["with_sub_article"] == 1
    assert report["xref_types"] == {"bibr": 1, "fig": 1}
    assert report["body_elements"]["table-wrap"] == {"files": 1, "count": 1, "words": 3}


def test_sub_article_text_is_never_counted(report):
    # "Reviewer" appears only inside the sub-article; no title or box may carry it
    assert "reviewer" not in str(report).lower().replace("with_sub_article", "")


def test_boxes_get_a_title_or_an_opening_label(report):
    boxes = report["boxes"]
    assert [b["title"] for b in boxes] == [None, "Research in context"]
    assert boxes[0]["opening"] == "Highlights first point of the box"  # 6 words, enough to match a pattern
    assert boxes[0]["lists"] == 1
    assert boxes[0]["sections"] == 0


def test_report_is_leak_free_and_byte_stable(tmp_path, report):
    assert records.scan_for_leaks(records.serialise(report)) == []
    again = inventory.build_inventory(
        [_store(tmp_path, "PMC1", ARTICLE), _store(tmp_path, "PMC2", TYPED_ONLY)], raw_dir=tmp_path
    )
    assert records.serialise(again) == records.serialise(report)
