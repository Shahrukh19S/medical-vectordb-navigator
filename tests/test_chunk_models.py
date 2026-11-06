"""Offline tests for the model-limit reader: settings files are written by each test, so nothing is downloaded.

Each case is a shape real model repositories have: a BERT model whose tokenizer stores a huge "not set"
placeholder, a sentence-transformers setting lower than the architecture, an XLM-RoBERTa model whose position
slots include a padding offset, a repository with no sentence-transformers file, a limit only the model card
states, and a repository that states no limit at all.
"""

# json: write the fixture settings files
import json

# pathlib.Path: the temporary snapshot folder
from pathlib import Path

# pytest: tmp_path fixture and raises
import pytest

from navigator.chunks.models import (
    CANDIDATES,
    DESIGN_LIMIT,
    LimitError,
    ModelSpec,
    below_design,
    binds,
    position_limit,
    read_limit,
)

PLAIN = ModelSpec("test", "org/test-model", "embedding", "single")
CARD = ModelSpec("card", "org/card-model", "reranker", "query_pair", card_limit=512, card_source="card code")


def _snapshot(folder: Path, **files: dict) -> Path:
    """Write the given settings files (name without .json -> content) into `folder` and return it."""
    for name, content in files.items():
        (folder / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    return folder


def test_bert_placeholder_model_max_length_is_ignored(tmp_path):
    snap = _snapshot(
        tmp_path,
        config={"model_type": "bert", "max_position_embeddings": 512},
        tokenizer_config={"model_max_length": 1000000000000000019884624838656},
    )
    result = read_limit(snap, PLAIN)
    assert result.limit == 512
    assert result.considered["tokenizer_config.json model_max_length"] is None
    assert result.source == "config.json max_position_embeddings"


def test_lower_sentence_transformers_setting_wins(tmp_path):
    snap = _snapshot(
        tmp_path,
        config={"model_type": "bert", "max_position_embeddings": 512},
        tokenizer_config={"model_max_length": 512},
        sentence_bert_config={"max_seq_length": 256},
    )
    result = read_limit(snap, PLAIN)
    assert result.limit == 256
    assert result.source == "sentence_bert_config.json max_seq_length"
    assert below_design(result.limit)


def test_xlm_roberta_position_slots_include_padding_offset(tmp_path):
    # BGE-M3's shape: 8,194 position slots, padding index 1, so 8,192 usable tokens
    snap = _snapshot(
        tmp_path,
        config={"model_type": "xlm-roberta", "max_position_embeddings": 8194, "pad_token_id": 1},
        tokenizer_config={"model_max_length": 8192},
    )
    result = read_limit(snap, PLAIN)
    assert result.limit == 8192
    # checked on its own: the tokenizer's 8,192 would otherwise hide a missing padding offset (8,194 slots)
    assert result.considered["config.json max_position_embeddings"] == 8192
    assert not binds(8192)


def test_missing_sentence_transformers_file_is_fine(tmp_path):
    snap = _snapshot(tmp_path, config={"model_type": "bert", "max_position_embeddings": 512})
    result = read_limit(snap, PLAIN)
    assert result.limit == 512
    assert result.considered["sentence_bert_config.json max_seq_length"] is None


def test_card_stated_limit_counts_and_names_its_source(tmp_path):
    snap = _snapshot(
        tmp_path,
        config={"model_type": "bert", "max_position_embeddings": 512},
        tokenizer_config={"model_max_length": 1000000000000000019884624838656},
    )
    result = read_limit(snap, CARD)
    assert result.limit == 512
    assert "model card (card code)" in result.source


def test_card_limit_alone_is_enough(tmp_path):
    assert read_limit(tmp_path, CARD).limit == 512


def test_no_limit_anywhere_is_an_error_never_a_guess(tmp_path):
    with pytest.raises(LimitError):
        read_limit(tmp_path, PLAIN)


def test_position_limit_without_slots_is_none():
    assert position_limit({"model_type": "bert"}) is None


def test_binding_rule_around_the_design_limit():
    assert binds(DESIGN_LIMIT) and not below_design(DESIGN_LIMIT)
    assert binds(256) and below_design(256)
    assert not binds(8192)


def test_candidate_set_is_the_frozen_five():
    assert [c.key for c in CANDIDATES] == ["medcpt-article", "bge-small", "bge-m3", "medcpt-cross", "minilm-cross"]
    assert len({c.repo_id for c in CANDIDATES}) == 5
    assert {c.input_form for c in CANDIDATES} == {"single", "pair", "query_pair"}
    # every reranker reads a query pair; MedCPT's article encoder reads header and body as a pair
    assert all(c.input_form == "query_pair" for c in CANDIDATES if c.role == "reranker")
    assert next(c for c in CANDIDATES if c.key == "medcpt-article").input_form == "pair"


def test_every_candidate_is_pinned_to_a_full_commit():
    # an unpinned or short revision would let a Hub change alter token counts silently
    assert all(c.revision and len(c.revision) == 40 and int(c.revision, 16) >= 0 for c in CANDIDATES)
