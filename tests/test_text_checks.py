"""Offline tests for the clean-text quality checks: each stop fires on a planted fault, and what the source already
contained is listed, never blamed on the cleaning.

Articles are built directly (blocks plus the source text each came from), so every case shows the exact clean
text and source the check compares.
"""

# pytest: expected errors
import pytest

# modules under test
from navigator.text import checks
from navigator.text.build import checked
from navigator.text.extract import Article


def make(pmcid: str, pairs: list[tuple[str, str, str]], dropped: int = 0) -> Article:
    """An Article from (path, clean text, source text) triples."""
    article = Article(pmcid=pmcid, title="T", blocks=[])
    for path, text, source in pairs:
        article.blocks.append({"path": path, "kind": "paragraph", "text": text, "start": 0, "end": len(text)})
        article.sources.append(source)
    if dropped:
        article.dropped_words["table-wrap"] = dropped
    return article


def stops_of(*articles: Article) -> dict:
    return checks.corpus_checks(list(articles))["stops"]


def test_debris_made_by_cleaning_is_a_stop():
    bad = make("PMC1", [("Results", "Common disease .", "Common disease [1].")])
    assert stops_of(bad)["debris_created"] == {"space before punctuation": 1}
    with pytest.raises(checks.QualityError, match="space before punctuation"):
        checked([bad])


def test_debris_already_in_the_source_is_listed_not_stopped():
    as_written = make("PMC1", [("Results", "BP 128 mmHg,, p = 0.049", "BP 128 mmHg,, p = 0.049")])
    found = checks.corpus_checks([as_written])
    assert found["stops"]["debris_created"] == {}
    assert found["debris_as_written"]["doubled separator"] == 1
    checked([as_written])  # no stop


@pytest.mark.parametrize(
    ("text", "stop"),
    [
        ("Value <italic>x</italic> here.", "markup"),
        ("Lower intake (p&lt;0.05).", "entities"),
        ("Odd" + chr(3) + "mark.", "control_characters"),
    ],
)
def test_markup_entities_and_control_characters_are_stops(text, stop):
    assert stops_of(make("PMC1", [("Results", text, text)]))[stop] > 0


def test_comparison_signs_are_not_markup():
    text = "P <.001 for <high school versus >college."
    assert stops_of(make("PMC1", [("Results", text, text)]))["markup"] == 0


def test_a_leak_in_the_clean_text_is_a_stop():
    leaked = make("PMC1", [("Results", "Write to someone@example.org today.", "")])
    assert stops_of(leaked)["leak_hits"] == ["PMC1: email"]
    with pytest.raises(checks.QualityError, match="leak"):
        checked([leaked])


def test_listed_findings():
    repeated = "The trial lowered HbA1c more than placebo did over the whole study period."
    article = make(
        "PMC1",
        [
            ("Abstract", repeated, repeated),
            ("Discussion", repeated, repeated),
            ("Results", "Not reported.", "Not reported."),
            ("Methods", "Not reported.", "Not reported."),
            ("Intro", "As seen before [12] and (Smith et al., 2010).", "same"),
            ("Intro", "Text with " + chr(0x0416) + " letter.", "same"),
        ],
    )
    found = checks.corpus_checks([article])
    assert [r["kind"] for r in found["repeats"]] == ["repeats the abstract", "repeated in the body"]
    assert [s["path"] for s in found["short_blocks"]] == ["Results", "Methods", "Intro", "Intro"]
    assert found["residual_untagged_citations"] == {"numeric": 1, "numeric_files": 1, "author_year": 1,
                                                    "author_year_files": 1}  # fmt: skip
    assert found["other_scripts"] == ["PMC1"]


def test_lowest_kept_share_is_the_bottom_two_percent():
    many = [make(f"PMC{i}", [("Results", "word " * 100, "")], dropped=i) for i in range(1, 101)]
    low = checks.corpus_checks(many)["lowest_kept_share"]
    assert [e["pmcid"] for e in low] == ["PMC100", "PMC99"]  # 2 of 100 articles, most words dropped
    assert low[0]["kept_share"] == round(100 / 200, 4)
