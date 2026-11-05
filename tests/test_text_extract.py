"""Offline tests for clean-text extraction: the approved keep or drop rules and every block-making rule.

Each article is a few lines of hand-written JATS (no real article text, no names, no emails copied in), so the
structural case under test is visible in the test itself. Each test names the rule or decision it proves.
"""

# hashlib: give a fake article the md5 the manifest would record
import hashlib

# re: check each drop pattern against the example titles
import re

# xml.etree.ElementTree: parse the hand-written articles
import xml.etree.ElementTree as ET

# pytest: parametrised cases and expected errors
import pytest

# modules under test
from navigator import records
from navigator.text import rules
from navigator.text.build import TooShortError, articles_jsonl, build_report, extract_all
from navigator.text.extract import ExtractError, extract_article

NBSP, SOFT_HYPHEN, EN_DASH = chr(0xA0), chr(0xAD), chr(0x2013)


def article(body: str, front: str = "<abstract><p>Main abstract text.</p></abstract>") -> ET.Element:
    return ET.fromstring(
        "<article><front><article-meta><title-group><article-title>A <italic>test</italic> title</article-title>"
        f"</title-group>{front}</article-meta></front><body>{body}</body></article>"
    )


def blocks(body: str, **kwargs) -> list[dict]:
    return extract_article("PMC1", article(body, **kwargs)).blocks


def body_texts(body: str) -> list[str]:
    return [b["text"] for b in blocks(body) if b["path"] != "Abstract"]


def one(body: str) -> str:
    """The text of the single body paragraph in `body`."""
    (text,) = body_texts(body)
    return text


def sec(inner: str, title: str = "Results") -> str:
    return f"<sec><title>{title}</title>{inner}</sec>"


# ---- the approved drop rules (rules.py) -----------------------------------------------------------------------

# At least one written title per pattern; `test_every_drop_pattern_has_an_example` keeps this list complete.
DROPPED_TITLES = [
    "Author contributions", "Authors' Contributions", "CRediT authorship contribution statement",
    "Authors' information", "Statement of authorship", "Guarantor", "Conflicts of Interest",
    "Conflict of interest statement", "Competing interests", "Declaration of competing interest",
    "Disclosures", "Financial Disclosure", "Funding", "Funding information", "Sources of Funding",
    "Role of the funding source", "Data Availability Statement", "Data and resource availability",
    "Supplementary Materials", "Supplemental data", "Supporting Information",
    "Electronic supplementary material", "Additional files", "Data sharing statement", "Ethics approval",
    "Ethic statement", "Statement of Ethics", "Ethical considerations", "Ethical approval and informed consent",
    "Ethical approval, data availability and reporting", "Ethical considerations and trial registration",
    "Informed consent", "Consent for publication", "Ethics and other related issues",
    "Considerations and ethical aspects",
    "Standard protocol approvals, registrations, and patient consents", "Acknowledgments",
    "Acknowledgements/Disclaimers", "Disclaimer", "Publisher’s Note", "List of abbreviations",
    "Pre-publication history", "Article Information", "Provenance and peer review", "Reporting summary",
    "Declaration of generative AI and AI-assisted technologies in the writing process",
    "Transparency statement", "Impact statements", "Impact and implications", "Clinical trial registration",
    "Research Registration Unique Identifying Number (UIN)", "Patient and public involvement", "Highlights",
    "Popular scientific summary", "2.4. Ethical approval", "IV. Funding", "7 Acknowledgements",
]  # fmt: skip

# Look-alikes the approved table keeps on purpose (real content).
KEPT_TITLES = [
    "Strengths and limitations", "Strengths and limitations of this study", "Summary", "Summary of evidence",
    "Protocol and registration", "Animals and ethics statement", "Human liver and ethics statement",
    "Vitamin D supplementation", "Data", "Introduction", "Limitations", "Data collection", "Funding gaps in care",
]  # fmt: skip


@pytest.mark.parametrize("title", DROPPED_TITLES)
def test_drop_list_matches_whole_titles(title):
    assert rules.section_drop_reason(None, title) is not None


@pytest.mark.parametrize("title", KEPT_TITLES)
def test_look_alike_titles_are_kept(title):
    assert rules.section_drop_reason(None, title) is None


def test_every_drop_pattern_has_an_example():
    for reason, patterns in rules.DROP_TITLES.items():
        for pattern in patterns:
            assert any(re.fullmatch(pattern, rules.match_key(t)) for t in DROPPED_TITLES), (
                f"no test title for {reason}: {pattern}"
            )


def test_numbering_strip_never_eats_a_word():
    assert rules.match_key("Introduction") == "introduction"
    assert rules.match_key("II. Methods") == "methods"
    assert rules.match_key("2.4. Ethics approval:") == "ethics approval"


@pytest.mark.parametrize("sec_type", sorted(rules.DROP_SEC_TYPES))
def test_back_matter_sec_types_drop_whatever_the_title(sec_type):
    assert rules.section_drop_reason(sec_type, "Anything") == f"sec-type {sec_type}"


@pytest.mark.parametrize(
    ("label", "summary"),
    [
        ("What’s known", True), ("What is new?", True), ("Research in context", True), ("Highlights", True),
        ("Clinical Perspective", True), ("Main points", True), ("Key messages", True), ("Key findings", True),
        ("Strengths and limitations of this study", True), ("Inclusion and exclusion criteria", False),
        ("Strengths and limitations", False), ("Keypoints of view", False),
    ],
)  # fmt: skip
def test_summary_box_patterns(label, summary):
    assert rules.is_summary_box(label) is summary


# ---- sections, paths and what is read ----------------------------------------------------------------------------


def test_nested_untitled_and_loose_paragraph_paths():
    found = blocks(
        "<p>Loose paragraph.</p>"
        '<sec sec-type="methods"><title>Methods</title><p>Intro.</p>'
        "<sec><title>Participants</title><p>Who.</p></sec><sec><p>No title one.</p></sec>"
        "<sec><p>No title two.</p></sec></sec>"
    )
    assert [(b["path"], b["text"]) for b in found] == [
        ("Abstract", "Main abstract text."),
        ("Body", "Loose paragraph."),
        ("Methods", "Intro."),
        ("Methods > Participants", "Who."),
        ("Methods > (untitled 1)", "No title one."),
        ("Methods > (untitled 2)", "No title two."),
    ]


def test_drop_list_applies_at_every_level_and_counts_words():
    result = extract_article(
        "PMC1",
        article(
            sec("<p>Kept.</p>" + sec("<p>Approved by the board.</p>", "2.4. Ethical approval"), "Methods")
            + sec("<p>Grant money.</p>", "Funding")
            + sec("<p>Bullet restating findings.</p>", "Highlights")
            + sec("<p>Real discussion text.</p>", "Strengths and limitations")
        ),
    )
    assert [b["path"] for b in result.blocks] == ["Abstract", "Methods", "Strengths and limitations"]
    assert [d["reason"] for d in result.dropped_sections] == ["ethics and consent", "funding", "summaries"]
    assert result.dropped_words["section: funding"] == 3  # title + paragraph, inventory counting


def test_extra_abstracts_dropped_main_kept_and_typed_only_kept():
    two = '<abstract><p>Main.</p></abstract><abstract abstract-type="graphical"><p>Picture.</p></abstract>'
    result = extract_article("PMC1", article("<p>x</p>", front=two))
    assert [b["text"] for b in result.blocks if b["path"] == "Abstract"] == ["Main."]
    assert result.dropped_words["abstract: graphical"] == 1
    typed = '<abstract abstract-type="executive-summary"><p>Only summary.</p></abstract>'
    assert blocks("<p>x</p>", front=typed)[0] == {
        "path": "Abstract", "kind": "paragraph", "text": "Only summary.", "start": 0, "end": 13,
    }  # fmt: skip


def test_drop_list_applies_to_abstract_sub_sections():
    # the same drop list as the body, nothing new; real abstract sub-sections stay
    front = (
        "<abstract><sec><title>Results</title><p>It fell.</p></sec>"
        "<sec><title>Supplementary Information</title><p>The online version has more.</p></sec>"
        "<sec><title>Trial registration</title><p>NCT00000000.</p></sec></abstract>"
    )
    result = extract_article("PMC1", article("<p>x</p>", front=front))
    assert [b["path"] for b in result.blocks if b["path"].startswith("Abstract")] == [
        "Abstract > Results", "Abstract > Trial registration",
    ]  # fmt: skip
    assert result.dropped_sections[0]["path"] == "Abstract > Supplementary Information"
    assert result.kept_titles == []  # abstract headings are outside the body's reviewed-title check


def test_structured_abstract_paths_never_repeat_abstract():
    front = "<abstract><title>Abstract</title><sec><title>Methods</title><p>We did.</p></sec></abstract>"
    assert blocks("<p>x</p>", front=front)[0]["path"] == "Abstract > Methods"


def test_sub_article_and_back_are_never_read():
    root = ET.fromstring(
        "<article><front><article-meta><abstract><p>Main.</p></abstract></article-meta></front>"
        "<body><p>Body text.</p></body><back><p>Reference list.</p></back>"
        "<sub-article><body><p>Reviewer report.</p></body></sub-article></article>"
    )
    assert [b["text"] for b in extract_article("PMC1", root).blocks] == ["Main.", "Body text."]


def test_offsets_point_into_the_clean_text():
    result = extract_article("PMC1", article(sec("<p>One.</p><p>Two two.</p>")))
    for block in result.blocks:
        assert result.clean_text[block["start"] : block["end"]] == block["text"]


# ---- inline text ---------------------------------------------------------------------------------------------------


def test_inline_markup_joins_without_a_space():
    assert one(sec("<p>HbA<sub>1c</sub> and BMI kg/m<sup>2</sup> in <italic>vivo</italic>.</p>")) == (
        "HbA1c and BMI kg/m2 in vivo."
    )


def test_nbsp_soft_hyphen_and_break():
    assert one(sec(f"<p>type{NBSP}2 dia{SOFT_HYPHEN}betes<break/>next  line</p>")) == "type 2 diabetes next line"


def test_nested_p_is_part_of_its_outer_paragraph_and_read_once():
    assert body_texts(sec("<p>Outer <p>inner</p> words.</p>")) == ["Outer inner words."]


def test_inline_table_figure_and_formula_removed_and_counted():
    result = extract_article(
        "PMC1",
        article(
            sec(
                "<p>Before <table-wrap><table><tr><td>cell one</td></tr></table></table-wrap> after the "
                "<fig><caption><p>A caption.</p></caption></fig>value <inline-formula><tex-math>x</tex-math>"
                "</inline-formula> holds.</p>"
            )
        ),
    )
    assert result.blocks[-1]["text"] == "Before after the value holds."
    assert result.dropped_words["table-wrap"] == 2 and result.dropped_words["fig"] == 2


def test_paragraph_holding_only_a_table_makes_no_block():
    assert body_texts(sec("<p><table-wrap><table><tr><td>1</td></tr></table></table-wrap></p><p>Real.</p>")) == [
        "Real."
    ]


def test_list_inside_a_paragraph_and_a_list_block():
    texts = body_texts(
        sec(
            "<p>Criteria were:<list><list-item><label>1.</label><p>age over 18</p></list-item>"
            "<list-item><p>signed form</p></list-item></list>and nothing else.</p>"
            "<list><list-item><p>first</p><list><list-item><p>nested</p></list-item></list></list-item></list>"
        )
    )
    assert texts == ["Criteria were:\nage over 18\nsigned form\nand nothing else.", "first\nnested"]


def test_disp_quote_is_a_quote_block():
    found = blocks(sec("<disp-quote><p>I felt better after the change.</p></disp-quote>"))
    assert (found[-1]["kind"], found[-1]["text"]) == ("quote", "I felt better after the change.")


def test_entity_debris_from_double_escaped_source_is_decoded():
    assert one(sec("<p>Lower intake (p&amp;lt;0.05).</p>")) == "Lower intake (p<0.05)."


def test_emails_removed_but_reviewed_study_name_kept():
    text = one(sec("<p>Contact <email>someone@example.org</email> or other@example.org. The Di@bet.es study.</p>"))
    assert text == "Contact or. The Di@bet.es study."
    assert records.scan_for_leaks(text) == []


# ---- citations and cross-references -----------------------------------------------------------------------------


def cite(n: int) -> str:
    return f'<xref ref-type="bibr" rid="B{n}">{n}</xref>'


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        (f"Common disease [{cite(1)}].", "Common disease."),
        (f"Common disease [{cite(1)}, {cite(2)}], often.", "Common disease, often."),
        (f"Range [{cite(1)}{EN_DASH}{cite(5)}] here.", "Range here."),
        (f"Common{NBSP}[{cite(3)}].", "Common."),
        (f"Superscript disease.<sup>{cite(1)},{cite(2)}</sup> Next.", "Superscript disease. Next."),
        (f"Superscript range<sup>{cite(1)}-3</sup>.", "Superscript range."),
        (f"Both ([{cite(4)}], c.f. [{cite(6)}]) shown.", "Both shown."),
        (f"Nested [({cite(1)}{EN_DASH}{cite(2)}), reviewed by ({cite(3)})].", "Nested [reviewed by]."),
        # a dash that only introduced the citation goes with it (PMC7614590, caught by the dangling-dash check)
        (f"Weak instruments - ({cite(67)}); ii) next.", "Weak instruments; ii) next."),
        # brackets inside each xref, joined by a range dash (seen in PMC3695948)
        (
            f'Levels <xref ref-type="bibr">[3]</xref>{EN_DASH}<xref ref-type="bibr">[5]</xref>, with a size.',
            "Levels, with a size.",
        ),
        (
            (
                f'Included <xref ref-type="bibr">[1]</xref>{EN_DASH}<xref ref-type="bibr">[2]</xref>, '
                f'<xref ref-type="bibr">[4]</xref>{EN_DASH}<xref ref-type="bibr">[6]</xref>. Of all.'
            ),
            "Included. Of all.",
        ),
    ],
)
def test_numeric_citations_leave_no_debris(paragraph, expected):
    assert one(sec(f"<p>{paragraph}</p>")) == expected


def test_author_year_citations():
    narrative = '<xref ref-type="bibr" rid="B1">Zhaoyi et al. (2010)</xref> reported a fall.'
    assert one(sec(f"<p>{narrative}</p>")) == "Zhaoyi et al. reported a fall."
    parenthetical = 'A fall (<xref ref-type="bibr">Smith et al., 2010</xref>; <xref ref-type="bibr">Lee, 2011</xref>).'
    assert one(sec(f"<p>{parenthetical}</p>")) == "A fall."
    year_only = 'A fall (Doyle et al., <xref ref-type="bibr">2015</xref>) was seen.'
    assert one(sec(f"<p>{year_only}</p>")) == "A fall was seen."


def fig(text: str = "Figure 1", kind: str = "fig") -> str:
    return f'<xref ref-type="{kind}" rid="F1">{text}</xref>'


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        # reference-only groups go whole (their targets are dropped)
        (f"Levels rose ({fig()}).", "Levels rose."),
        (f"Levels rose ({fig('Figures 1')} and {fig('2')}).", "Levels rose."),
        (f"Levels rose (Figure {fig('2A')}, B).", "Levels rose."),
        (f"Listed ({fig('Supplementary Table S1', 'supplementary-material')}).", "Listed."),
        (f"Listed (as shown in {fig('Additional file 1', 'supplementary-material')}).", "Listed."),
        # a MIXED group keeps its statistics and loses only the reference
        (
            f"Difference (mean difference 0.07, SE 0.02, 95% CI -0.16 to 0.31; P=.16; {fig('Figure 8')}).",
            "Difference (mean difference 0.07, SE 0.02, 95% CI -0.16 to 0.31; P=.16).",
        ),
        (f"Fell (Figure {fig('2')}, p &lt; 0.01).", "Fell (p < 0.01)."),
        (f"Fell (OR 1.2; see {fig()}).", "Fell (OR 1.2)."),
        # a panel letter after the tagged number goes with it (seen in PMC11115458)
        (f"Fell (HR, 0.80; P=0.046; Figure {fig('6')}A).", "Fell (HR, 0.80; P=0.046)."),
        (f"Fell (P=0.006 for total; Figure {fig('5')}B; {fig('Figure S3')}).", "Fell (P=0.006 for total)."),
        (f"As in Figure {fig('6')}A, it fell.", "As in Figure 6A, it fell."),
        (f"Fell (Figures {fig('5')}B{EN_DASH}{fig('5')}E; P &lt; 0.05).", "Fell (P < 0.05)."),
        # commas that only separated removed citations go with them; a real list comma stays
        (
            f"In the UK {cite(8)}, {cite(41)}, USA {cite(43)}, {cite(44)} and Australia.",
            "In the UK, USA and Australia.",
        ),
        # in a sentence the reference is grammar, kept as words; a bare number stays the figure's name
        (f"{fig('Table 2', 'table')} shows the groups.", "Table 2 shows the groups."),
        (f"As shown in Fig. {fig('1')}, it fell.", "As shown in Fig. 1, it fell."),
        # a bare footnote marker means nothing once the footnote is gone
        (f"Adjusted value{fig('a', 'table-fn')} only.", "Adjusted value only."),
        # a reference to a kept section stays as words
        (f"See {fig('section 2.1', 'sec')} for details.", "See section 2.1 for details."),
    ],
)
def test_figure_table_and_supplement_references(paragraph, expected):
    assert one(sec(f"<p>{paragraph}</p>")) == expected


# ---- boxes -------------------------------------------------------------------------------------------------------


def test_summary_box_dropped_kept_box_with_lists_and_untitled_box():
    result = extract_article(
        "PMC1",
        article(
            sec(
                "<p>Text.</p>"
                "<boxed-text><caption><title>Research in context</title></caption><p>Evidence before.</p></boxed-text>"
                "<boxed-text><p>What’s new? A restated finding.</p></boxed-text>"
                "<boxed-text><title>Inclusion criteria</title><list><list-item><p>adults</p></list-item>"
                "<list-item><p>no insulin</p></list-item></list></boxed-text>"
                "<boxed-text><p>An untitled factual panel.</p></boxed-text>",
                "Methods",
            )
        ),
    )
    assert [(b["path"], b["text"]) for b in result.blocks[1:]] == [
        ("Methods", "Text."),
        ("Methods > Inclusion criteria", "adults\nno insulin"),
        ("Methods > (untitled box 1)", "An untitled factual panel."),
    ]
    assert [b["dropped"] for b in result.boxes] == [True, True, False, False]
    assert result.dropped_words["summary box"] == 5 + 5  # inventory counting: titles included


def test_box_inside_a_paragraph_is_lifted_out():
    found = body_texts(sec("<p>Before.<boxed-text><title>Panel</title><p>Inside.</p></boxed-text> After.</p>", "Intro"))
    assert found == ["Before. After.", "Inside."]


# ---- the whole run ---------------------------------------------------------------------------------------------------


def _store(tmp_path, pmcid: str, xml: str) -> dict:
    data = xml.encode("utf-8")
    (tmp_path / f"{pmcid}.1.xml").write_bytes(data)
    return {"pmcid": pmcid, "pmc_version": 1, "raw_md5": hashlib.md5(data).hexdigest()}


LONG = "<article><body>" + sec("<p>" + "word " * 320 + "</p>") + "</body></article>"


def test_short_article_stops_the_run(tmp_path):
    entries = [
        _store(tmp_path, "PMC1", LONG),
        _store(tmp_path, "PMC2", "<article><body><p>Too short.</p></body></article>"),
    ]
    with pytest.raises(TooShortError, match="PMC2"):
        extract_all(entries, raw_dir=tmp_path)


def test_build_output_is_byte_stable_and_leak_free(tmp_path):
    entries = [_store(tmp_path, "PMC1", LONG)]
    first, second = extract_all(entries, raw_dir=tmp_path), extract_all(entries, raw_dir=tmp_path)
    assert articles_jsonl(first) == articles_jsonl(second)
    report = build_report(first, known_titles={"results"})
    assert report["unreviewed_titles"] == [] and report["articles"] == 1
    assert records.scan_for_leaks(records.serialise(report)) == []
    assert build_report(first, known_titles=set())["unreviewed_titles"] == ["results"]


def test_unseen_abstract_shape_stops():
    two_typed = '<abstract abstract-type="a"><p>x</p></abstract><abstract abstract-type="b"><p>y</p></abstract>'
    with pytest.raises(ExtractError, match="several typed abstracts"):
        extract_article("PMC1", article("<p>x</p>", front=two_typed))


# ---- the freeze: fingerprint over the clean text and the rule settings only, never derived values -------


def test_fingerprint_follows_text_and_rules_only(monkeypatch):
    from navigator.text import build, checks

    base = build.fingerprint('{"pmcid": "PMC1"}\n')
    assert base == build.fingerprint('{"pmcid": "PMC1"}\n')  # stable
    assert build.fingerprint('{"pmcid": "PMC2"}\n')["fingerprint"] != base["fingerprint"]  # text changed
    # a quality-check pattern never changes the text, so it never changes the fingerprint
    monkeypatch.setitem(checks.DEBRIS, "new check", __import__("re").compile("x"))
    assert build.fingerprint('{"pmcid": "PMC1"}\n') == base
    # a text-shaping rule does
    monkeypatch.setattr(rules, "BOX_PATTERNS", [*rules.BOX_PATTERNS, "new box"])
    changed = build.fingerprint('{"pmcid": "PMC1"}\n')
    assert changed["articles_jsonl_sha256"] == base["articles_jsonl_sha256"]
    assert changed["rule_settings_sha256"] != base["rule_settings_sha256"]
