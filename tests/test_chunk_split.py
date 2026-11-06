"""Offline tests for the chunker: how an article is cut into bodies, each chunk's ID, and its header.

The chunker takes its counting rule as a plain function, so these tests hand it a tiny stand-in: one token per
whitespace-separated word. That keeps every expected number countable by eye, runs on a fresh clone with no
downloaded tokenizer, and tests the chunker's logic apart from any one vocabulary. Small budgets (a few words)
stand in for the real 384 / 62, so each kind of cut can be forced with a short hand-written article.
"""

# pytest: the raises() check for the stop conditions
import pytest

# tokenizers: two small in-memory tokenizers that count the same text differently, for the counting rule
from tokenizers import Tokenizer, models, pre_tokenizers

from navigator.chunks import BLOCK_JOINER
from navigator.chunks.header import build_header
from navigator.chunks.split import (
    SplitError,
    article_text,
    chunk_article,
    chunk_id,
    line_spans,
    pieces_of,
    sentence_spans,
)
from navigator.chunks.tokens import fit_words, rule_counter


def words(text: str) -> int:
    """The stand-in counting rule: one token per whitespace-separated word."""
    return len(text.split())


def make_article(blocks: list[tuple[str, str]], title: str = "A study title", pmcid: str = "PMC1") -> dict:
    """An article record shaped like the clean-text stage's output: offsets into the blocks joined by a blank line."""
    records, offset = [], 0
    for path, text in blocks:
        records.append({"path": path, "kind": "paragraph", "text": text, "start": offset, "end": offset + len(text)})
        offset += len(text) + len(BLOCK_JOINER)
    return {"pmcid": pmcid, "title": title, "blocks": records}


def sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in sentence_spans(text, 0, len(text))]


# ---- the slice and budget guarantees ---------------------------------------------------------------------------
def test_every_body_is_an_exact_slice_and_within_the_budget():
    article = make_article(
        [
            ("Introduction", "one two three four"),
            ("Introduction", "five six seven"),
            ("Introduction", "eight nine ten eleven twelve"),
            ("Methods > Design", "alpha beta gamma"),
            ("Methods > Sites", "delta epsilon"),
        ]
    )
    text = article_text(article)
    chunks, tally = chunk_article(article, words, budget=8, header_budget=20)
    for chunk in chunks:
        assert chunk.body == text[chunk.start : chunk.end]
        assert words(chunk.body) <= 8
    # greedy packing: 4 + 3 words fit 8, the 5-word block starts a new chunk
    assert [c.body for c in chunks][:2] == ["one two three four\n\nfive six seven", "eight nine ten eleven twelve"]
    assert [c.order for c in chunks] == list(range(len(chunks)))
    assert tally["chunks"] == len(chunks) and tally["sections"] == 2


def test_a_chunk_never_crosses_a_top_level_section_but_packs_sub_sections():
    article = make_article([("Methods > Design", "a b"), ("Methods > Sites", "c d"), ("Results", "e f")])
    chunks, _ = chunk_article(article, words, budget=50, header_budget=50)
    assert [c.body for c in chunks] == ["a b\n\nc d", "e f"]
    assert chunks[0].path == "Methods > Design" and chunks[0].spanned == ("Methods > Sites",)


def test_offsets_that_do_not_match_the_text_are_a_stop():
    article = make_article([("Introduction", "one two")])
    article["blocks"][0]["start"] += 1
    with pytest.raises(SplitError):
        article_text(article)


# ---- the split order: lines, then sentences, then a token window -----------------------------------------------
def test_an_over_budget_list_splits_at_its_lines_first():
    text = "item one is here\nitem two is here\nitem three"
    pieces = pieces_of(text, 0, {"start": 0, "end": len(text)}, 5, words)
    assert [p.kind for p in pieces] == ["line", "line", "line"]
    assert [text[p.start : p.end] for p in pieces] == ["item one is here", "item two is here", "item three"]


def test_a_line_still_over_splits_at_sentences_then_a_sentence_still_over_at_a_token_window():
    text = "Short one. This sentence has far too many words for the budget here."
    pieces = pieces_of(text, 0, {"start": 0, "end": len(text)}, 4, words)
    assert pieces[0].kind == "sentence"
    assert {p.kind for p in pieces[1:]} == {"window"}
    assert all(words(text[p.start : p.end]) <= 4 for p in pieces)
    assert " ".join(text[p.start : p.end] for p in pieces) == text  # nothing lost, nothing added


def test_a_block_that_fits_is_never_cut():
    text = "Fits. Whole. Here."
    assert [p.kind for p in pieces_of(text, 0, {"start": 0, "end": len(text)}, 10, words)] == ["block"]


def test_one_word_over_the_budget_is_a_stop_not_a_silent_cut():
    with pytest.raises(SplitError):
        pieces_of("x y z", 0, {"start": 0, "end": 5}, 0, words)


def test_line_spans_skip_empty_lines():
    text = "a\n\n b \nc"
    assert [text[s:e] for s, e in line_spans(text, 0, len(text))] == ["a", "b", "c"]


# ---- sentence ends and their guards ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "BMI was 25.9 vs. 26.4 kg in the two groups.",
        "The process is presented in Fig. 2 and below.",
        "Bought from Sigma, St. Louis, MO, USA.",
        "Shown by Wang et al. (2019) in mice.",
        "Genes, e.g. IL-6 and TNF, rose.",
        "A dose of 0.5 mg (p < 0.05, 95% CI 1.2-3.4) was used.",
        "Levels rose. then fell.",  # a lower-case start is not a new sentence
        "Animals (certificate No. SCXK 2002) were used.",
    ],
)
def test_sentence_guards_keep_these_whole(text):
    assert sentences(text) == [text]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Levels rose. The effect held.", ["Levels rose.", "The effect held."]),
        ("It was lower (p < 0.05). Next we tested.", ["It was lower (p < 0.05).", "Next we tested."]),
        ("Cells grew for 10 min. The rest died.", ["Cells grew for 10 min.", "The rest died."]),
        ("Is it? 12 of 20 said yes!", ["Is it?", "12 of 20 said yes!"]),
        ("He said “yes.” Then left.", ["He said “yes.”", "Then left."]),
    ],
)
def test_sentence_ends_are_found(text, expected):
    assert sentences(text) == expected


# ---- IDs -------------------------------------------------------------------------------------------------------
def test_an_id_depends_on_location_and_content_and_is_stable():
    first = chunk_id("PMC1", "Methods", "same text")
    assert first == chunk_id("PMC1", "Methods", "same text") and len(first) == 32
    assert first != chunk_id("PMC2", "Methods", "same text")  # same sentence quoted by another article
    assert first != chunk_id("PMC1", "Results", "same text")
    assert first != chunk_id("PMC1", "Methods", "same text", 2)


def test_a_repeated_body_in_one_section_gets_an_occurrence_number():
    article = make_article([("Results", "same words"), ("Results", "other"), ("Results", "same words")])
    chunks, tally = chunk_article(article, words, budget=2, header_budget=20)
    assert [c.body for c in chunks] == ["same words", "other", "same words"]
    assert chunks[0].occurrence is None and chunks[2].occurrence == 2
    assert chunks[0].id != chunks[2].id and "occurrence" not in chunks[0].record()
    assert tally["repeated bodies"] == 1


# ---- the header: built after the cut, never part of it -----------------------------------------------------------
def test_changing_the_title_changes_no_body_and_no_id():
    blocks = [("Methods > Design", "a b c"), ("Methods > Sites", "d e f g"), ("Results", "h i j")]
    before, _ = chunk_article(make_article(blocks, title="Short"), words, budget=5, header_budget=6)
    long_title = " ".join(["word"] * 9)  # over the 6-token header budget on its own: it gets cut
    after, tally = chunk_article(make_article(blocks, title=long_title), words, budget=5, header_budget=6)
    assert [(c.id, c.body, c.start, c.end) for c in before] == [(c.id, c.body, c.start, c.end) for c in after]
    assert [c.header for c in before] != [c.header for c in after]
    assert tally["cut titles"] == len(after)


def test_the_header_lists_every_spanned_sub_section_when_they_fit():
    header = build_header("T", "Methods > Design", ["Methods > Sites", "Methods > Analysis"], words, budget=20)
    assert header.text == "T\nMethods > Design; Sites; Analysis" and not header.shortened


def test_the_header_drops_from_the_end_and_says_how_many():
    # word counts: all four sub-sections 7; three plus "+1 more" 8; two plus "+2 more" 7; one plus "+3 more" 6
    spanned = ["Methods > Sites", "Methods > Analysis", "Methods > Stats"]
    assert words("T\nMethods > Design; Sites; Analysis; Stats") == 7  # so a budget of 6 cannot hold them all
    header = build_header("T", "Methods > Design", spanned, words, budget=6)
    assert header.text == "T\nMethods > Design; +3 more" and header.omitted == 3


def test_the_title_is_kept_whole_while_it_alone_fits():
    header = build_header("one two three", "Methods > Design", [], words, budget=3)
    assert header.text == "one two three" and header.omitted == 2 and not header.title_cut


def test_the_title_is_cut_only_when_it_alone_is_over():
    header = build_header("one two three four", "Methods", [], words, budget=3)
    assert header.text == "one two three" and header.title_cut


def test_a_top_level_only_path_adds_nothing_after_the_section_name():
    assert build_header("T", "Methods", ["Methods > Sites"], words, budget=20).text == "T\nMethods; Sites"


# ---- short chunks are counted, not merged -------------------------------------------------------------------------
def test_short_chunks_are_counted():
    article = make_article([("Results", " ".join(["w"] * 70)), ("Results", "tail"), ("Discussion", "tiny")])
    _, tally = chunk_article(article, words, budget=70, header_budget=20)
    assert tally["short chunks: a section tail"] == 1  # "tail" could not fit beside the 70-word block
    assert tally["short chunks: a whole section"] == 1  # "tiny" is the whole Discussion


# ---- the counting helpers ------------------------------------------------------------------------------------------
def _tokenizer(pre_tokenizer) -> Tokenizer:
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizer
    return tok


def test_the_counting_rule_takes_the_highest_count_per_text():
    tokenizers = {
        "splits-punctuation": _tokenizer(pre_tokenizers.Whitespace()),
        "spaces-only": _tokenizer(pre_tokenizers.WhitespaceSplit()),
    }
    measure = rule_counter(tokenizers, ["splits-punctuation", "spaces-only"])
    assert measure("a,b c") == 4  # "a" "," "b" "c" beats "a,b" "c"
    assert rule_counter(tokenizers, ["spaces-only"])("a,b c") == 2


def test_fit_words_returns_the_longest_whole_word_prefix():
    assert fit_words("one two three four", 2, words) == len("one two")
    assert fit_words("one two", 5, words) == len("one two")
    assert fit_words("one", 0, words) == 0


def test_the_chunking_logic_imports_no_download_or_model_library():
    # in a fresh interpreter (this one has already imported everything): the pure logic must load on its own
    import subprocess
    import sys

    code = (
        "import sys, navigator.chunks.split, navigator.chunks.header, navigator.chunks.audit, navigator.chunks.edges; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'huggingface_hub', 'transformers', 'torch'}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"
