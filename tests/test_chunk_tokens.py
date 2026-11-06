"""Offline tests for token counting and the probe's arithmetic: tokenizers are built in memory, never downloaded.

The tiny tokenizer below splits on spaces and maps each known word to an id, which is enough to prove the two
things that matter: a truncation setting carried by the tokenizer file is removed before counting, and the
special tokens a model adds are measured rather than assumed.
"""

# tokenizers: build a small word-level tokenizer in memory
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from navigator.chunks import BODY_TOKENS
from navigator.chunks.probe import highest, probe_article, probe_pmcids, summarise
from navigator.chunks.tokens import count, prepare, special_tokens, vocab_hash

WORDS = ["[UNK]", "[CLS]", "[SEP]", "a", "b", "c"]


def _tokenizer(truncate_at: int | None = None, words: list[str] = WORDS) -> Tokenizer:
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    if truncate_at:
        tok.enable_truncation(truncate_at)
    return tok


def test_a_truncating_tokenizer_file_is_uncapped_before_counting():
    # both MedCPT tokenizer files ship truncation at 512; here the cap is 4
    tok = _tokenizer(truncate_at=4)
    text = " ".join(["a"] * 10)
    assert count(tok, text) == 4  # the silent cap: a counter like this could never report an overflow
    assert count(prepare(tok), text) == 10


def test_special_tokens_are_measured_per_input_form():
    assert special_tokens(_tokenizer()) == {"single": 2, "pair": 3}


def test_vocab_hash_tells_vocabularies_apart_not_sizes():
    same_size = ["[UNK]", "[CLS]", "[SEP]", "a", "b", "d"]
    assert vocab_hash(_tokenizer()) == vocab_hash(_tokenizer())
    assert vocab_hash(_tokenizer()) != vocab_hash(_tokenizer(words=same_size))


def test_probe_set_is_the_seeded_entries_in_order():
    audit = {
        "articles": [
            {"pmcid": "P1", "why": "seeded: x"},
            {"pmcid": "P2", "why": "lowest kept share"},
            {"pmcid": "P3", "why": "seeded: y"},
        ]
    }
    assert probe_pmcids(audit) == ["P1", "P3"]


def test_highest_lists_ties():
    assert highest({"x": 3, "y": 3, "z": 1}, ["x", "y", "z"]) == ["x", "y"]


def test_probe_article_applies_the_counting_rule_per_block_and_per_section():
    article = {
        "pmcid": "P1",
        "blocks": [
            {"path": "Intro", "text": "aa bb"},
            {"path": "Intro > Detail", "text": "c"},
            {"path": "Methods", "text": "dddd"},
        ],
    }
    counters = {
        "words": lambda t: len(t.split()),  # 2, 1, 1
        "chars": lambda t: len(t.replace(" ", "")),  # 4, 1, 4
        "big": lambda t: 1000,  # a non-binding model: counted, never part of the rule
    }
    r = probe_article(article, counters, binding=["words", "chars"])
    assert r["words"] == 4 and r["sections"] == 2
    assert r["rule_tokens"] == 4 + 1 + 4  # the highest binding count, block by block
    assert r["block_highest"] == {"chars": 3, "words": 1}  # the 1-character block is a tie
    assert r["section_highest"] == {"chars": 2}
    assert r["sections_over_body_budget"] == 0
    s = summarise([r], list(counters))
    assert s["rule_tokens_per_word"] == round(9 / 4, 4)
    assert s["tokens_per_word"]["big"] == 750.0


def test_a_section_over_the_body_budget_is_counted():
    article = {"pmcid": "P", "blocks": [{"path": "Results", "text": "x"}, {"path": "Results > A", "text": "y"}]}
    r = probe_article(article, {"m": lambda t: BODY_TOKENS // 2 + 1}, binding=["m"])
    assert r["sections_over_body_budget"] == 1


# ---- the probe record goes through the shared writer ------------------------------------------------------------
def test_the_probe_record_is_written_lf_only_and_never_replaced_silently(tmp_path):
    import pytest

    from navigator.chunks.probe import write_report
    from navigator.records import RecordError

    path = tmp_path / "chunk_probe.json"
    write_report({"summary": {"words": 3}, "nested": [1, 2]}, path)
    assert 13 not in path.read_bytes()  # no carriage return, on Windows too
    with pytest.raises(RecordError, match="already exists"):
        write_report({"summary": {}}, path)


def test_the_probe_record_is_leak_scanned(tmp_path):
    import pytest

    from navigator.chunks.probe import write_report
    from navigator.records import RecordError

    with pytest.raises(RecordError):
        write_report({"where": "C:/Users/someone/data"}, tmp_path / "leaky.json")
    assert not (tmp_path / "leaky.json").exists()


def test_the_new_writer_reproduces_the_committed_probe_record_byte_for_byte(tmp_path):
    import json
    import pathlib

    from navigator.chunks.probe import PROBE_FILE, write_report

    committed = pathlib.Path(PROBE_FILE).read_bytes()
    write_report(json.loads(committed), tmp_path / "again.json")
    assert (tmp_path / "again.json").read_bytes() == committed
