"""Offline tests for the full chunk build's stops, determinism and header independence.

The build reads fixed files (the clean text, its frozen fingerprint, the recorded window, the manifest) and
the five real models. Here each is replaced with a small stand-in in a temporary folder: two hand-written
articles, a one-model "candidate set" whose tokenizer counts one token per word, and a window written by the
test. So every stop can be forced on purpose and checked to write nothing.
"""

# hashlib: the stand-in frozen fingerprint is the real SHA-256 of the stand-in clean text
import hashlib

# json: write the stand-in files
import json

# pytest: fixtures, monkeypatch and raises()
import pytest

# tokenizers: the one-token-per-word tokenizer with BERT-like special tokens
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from navigator.chunks import BLOCK_JOINER
from navigator.chunks import build as build_module
from navigator.chunks.fit import ModelCheck, fit_all
from navigator.chunks.models import ModelSpec
from navigator.chunks.run import Context, RunError


def _tokenizer(pre_tokenizer=None) -> Tokenizer:
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizer or pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return tok


def words(text: str) -> int:
    return len(text.split())


def make_article(pmcid: str, title: str, blocks: list[tuple[str, str]]) -> dict:
    records, offset = [], 0
    for path, text in blocks:
        records.append({"path": path, "kind": "paragraph", "text": text, "start": offset, "end": offset + len(text)})
        offset += len(text) + len(BLOCK_JOINER)
    return {"pmcid": pmcid, "title": title, "blocks": records}


ARTICLES = [
    make_article("PMC1", "First title", [("Methods > Design", "a b c. D e f."), ("Results", " ".join(["w"] * 30))]),
    make_article("PMC2", "Second title", [("Introduction", "x y z")]),
]


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Point the build at stand-in files and a one-model candidate set; returns a helper to (re)write them."""

    def write_inputs(articles=ARTICLES, window=(1, 100)):
        articles_file = tmp_path / "articles.jsonl"
        articles_file.write_text("".join(json.dumps(a) + "\n" for a in articles), encoding="utf-8")
        sha = hashlib.sha256(articles_file.read_bytes()).hexdigest()
        monkeypatch.setattr(build_module, "frozen_text", lambda: {"articles_jsonl_sha256": sha, "fingerprint": "f"})
        window_file = tmp_path / "chunk_window.json"
        if window is not None:
            window_file.write_text(json.dumps({"expected_total": 4, "window": list(window)}), encoding="utf-8")
        elif window_file.exists():
            window_file.unlink()
        monkeypatch.setattr(build_module, "WINDOW_FILE", window_file)
        manifest = tmp_path / "manifest.json"
        manifest.write_text(
            json.dumps({"articles": [{"pmcid": a["pmcid"], "topic": "t", "bucket": "b"} for a in articles]}),
            encoding="utf-8",
        )
        monkeypatch.setattr(build_module, "MANIFEST_FILE", manifest)
        return articles_file

    monkeypatch.setattr(build_module, "CANDIDATES", (ModelSpec("m", "x/m", "embedding", "single", revision="r"),))
    tok = _tokenizer()
    context = Context(
        {"m": tok}, [ModelCheck("m", "single", 512, True, {"single": 2, "pair": 3})], words, {"m": 512}, {"m": "test"}
    )
    return write_inputs, context, tmp_path


def test_a_clean_build_is_deterministic_and_inside_its_window(stand_in):
    write_inputs, context, _ = stand_in
    articles_file = write_inputs()
    first = build_module.build(context, articles_file)
    second = build_module.build(context, articles_file)
    assert first == second  # same text, same report, same fingerprint
    jsonl, report = first
    assert report["chunks"] == len(jsonl.splitlines()) == 3
    assert report["window"]["total_inside"] and report["over_own_limit_per_model"] == {"m": 0}
    assert all("tokens" in json.loads(line) for line in jsonl.splitlines())


def test_a_changed_clean_text_is_a_stop(stand_in, monkeypatch):
    write_inputs, context, _ = stand_in
    articles_file = write_inputs()
    monkeypatch.setattr(build_module, "frozen_text", lambda: {"articles_jsonl_sha256": "0" * 64, "fingerprint": "f"})
    with pytest.raises(RunError, match="clean text changed"):
        build_module.build(context, articles_file)


def test_no_recorded_window_is_a_stop(stand_in):
    write_inputs, context, _ = stand_in
    with pytest.raises(RunError, match="window must be recorded before"):
        build_module.build(context, write_inputs(window=None))


def test_a_total_outside_the_window_is_a_stop(stand_in):
    write_inputs, context, _ = stand_in
    with pytest.raises(RunError, match="outside the pre-registered window"):
        build_module.build(context, write_inputs(window=(10, 20)))


def test_too_many_whole_word_cuts_is_a_stop(stand_in):
    write_inputs, context, _ = stand_in
    long_sentence = make_article("PMC3", "T", [("Results", " ".join(["w"] * 800))])  # no sentence end at all
    with pytest.raises(RunError, match="whole-word cut"):
        build_module.build(context, write_inputs(articles=[long_sentence], window=(1, 100)))


def test_changing_titles_changes_no_id_and_no_body_through_the_whole_build(stand_in):
    write_inputs, context, _ = stand_in
    before, _ = build_module.build(context, write_inputs())
    renamed = [dict(a, title=" ".join(["long"] * 80)) for a in ARTICLES]  # over the 62-token header on its own
    after, report = build_module.build(context, write_inputs(articles=renamed))
    keep = [{k: json.loads(line)[k] for k in ("id", "body", "start", "end")} for line in before.splitlines()]
    assert keep == [{k: json.loads(line)[k] for k in ("id", "body", "start", "end")} for line in after.splitlines()]
    assert report["headers"]["cut_titles"] == 3


def test_write_refuses_to_replace_without_overwrite_and_writes_both_files(stand_in):
    write_inputs, context, tmp_path = stand_in
    jsonl, report = build_module.build(context, write_inputs())
    out = tmp_path / "out"
    chunks_file, report_file = build_module.write(jsonl, report, overwrite=False, out=out)
    assert chunks_file.read_text(encoding="utf-8") == jsonl and report_file.exists()
    with pytest.raises(RunError, match="already exists"):
        build_module.write(jsonl, report, overwrite=False, out=out)
    # both files are checked BEFORE either is written: an existing report alone must stop the chunk file too
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / build_module.REPORT_FILE.name).write_text("{}", encoding="utf-8")
    with pytest.raises(RunError, match="already exists"):
        build_module.write(jsonl, report, overwrite=False, out=lone)
    assert not (lone / build_module.CHUNKS_FILE.name).exists()


def test_the_join_check_notices_a_tokenizer_that_merges_across_the_blank_line():
    # this tokenizer splits on spaces only, so "a\n\nb" is ONE token while "a" and "b" are two
    merging = _tokenizer(pre_tokenizers.Split(" ", "removed"))
    chunk = type("C", (), {"id": "c", "pmcid": "P", "order": 0, "header": "a", "body": "b"})()
    check = ModelCheck("m", "single", 512, True, {"single": 2, "pair": 3})
    _, tally, _ = fit_all([chunk], [check], {"m": merging})
    assert tally["join adds tokens: m"] == 1


def test_sizing_uses_the_measured_chunk_sizes(stand_in):
    write_inputs, context, _ = stand_in
    jsonl, report = build_module.build(context, write_inputs())
    records = [json.loads(line) for line in jsonl.splitlines()]
    sizing = report["sizing"]
    biggest_text = max(len((r["header"] + "\n\n" + r["body"]).encode("utf-8")) for r in records)
    assert sizing["text_bytes"]["max"] == biggest_text
    assert [row["chunks"] for row in sizing["rows_at_mean_sizes"]] == [len(records)] * 3
    assert sizing["largest_record_bytes"][384] == 32 + sizing["metadata_bytes"]["max"] + biggest_text + 384 * 4
    assert sizing["largest_metadata_within_limit"]
