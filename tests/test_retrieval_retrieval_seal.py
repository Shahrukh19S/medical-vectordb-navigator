"""Tests for navigator/retrieval/retrieval_seal.py: the seal pins what it says, refuses what it must.

Each test builds a small project root in a temporary folder (made-up chunks, key, lists and records, plus a
copy of the real scoring code), so nothing here reads or writes the real results/ folder. The last tests read
the real repository only to prove the rules hold no framing words and the embedding seal's files are intact.
"""

# json: write the small root's records
import json

# shutil.copyfile: copy the real scoring code into the small root
import shutil

# pytest: fixtures, raises, monkeypatch
import pytest

import navigator
from navigator import retrieval as cfg
from navigator.answer_key import CHUNKS_FINGERPRINT
from navigator.embeddings.build import framing_words
from navigator.embeddings.seal import body_hash, sha256_file
from navigator.retrieval import retrieval_seal as rs
from navigator.retrieval.hybrid_pipeline import SETUPS
from navigator.retrieval.rerankers import PINNED, Pin

# Two files standing in for the embedding seal's pinned scoring code inside the small root.
EMBEDDING_CODE = ("navigator/embeddings/score.py", "navigator/embeddings/significance.py")


def write_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def build_root(tmp_path, n_chunks: int = 60):
    """A project root with everything the seal reads; returns (root, questions, chunks)."""
    root = tmp_path / "root"
    chunks = [
        {"id": f"c{i:03d}", "pmcid": f"PMC{i // 5}", "header": f"Title {i}", "body": f"word{i} liver fat {i % 7}"}
        for i in range(n_chunks)
    ]
    path = root / rs.CHUNKS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c) + chr(10) for c in chunks), encoding="utf-8")
    questions = [
        {"id": "q1", "question": "liver fat word0", "gold_main": "c000", "gold_also": [{"chunk_id": "c010"}]},
        {"id": "q2", "question": "word20 liver", "gold_main": "c020", "gold_also": []},
        {"id": "q3", "question": "word30 fat", "gold_main": "c030", "gold_also": []},
    ]
    ids = [c["id"] for c in chunks]
    write_json(root / "results/key_main.json", {"fingerprint": "f" * 64, "questions": questions})
    write_json(
        root / "results/key_judged_ids.json",
        {"chunks_fingerprint": CHUNKS_FINGERPRINT, "questions": {q["id"]: [q["gold_main"]] for q in questions}},
    )
    write_json(
        root / rs.RANKINGS_FILE,
        {
            "depths": {"dense": cfg.DENSE_DEPTH, "keyword": cfg.KEYWORD_DEPTH},
            "keyword_engine": "own BM25 weights in the sparse field",
            "vocabulary_sha256": "v" * 64,
            "keyword_parity": {"relative_tolerance": 0.002, "disagreements": []},
            "question_vectors_sha256": "q" * 64,
            "questions": {
                q["id"]: {"dense": ids[n : n + cfg.DENSE_DEPTH], "keyword": ids[n + 5 : n + 5 + cfg.KEYWORD_DEPTH]}
                for n, q in enumerate(questions)
            },
        },
    )
    write_json(root / "results/retrieval_index.json", {"what": "index build"})
    write_json(root / "results/retrieval_terms_fallback.json", {"what": "keyword fill"})
    for name in rs.SCORING_CODE + EMBEDDING_CODE:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(navigator.PROJECT_ROOT / name, target)
    body = {"scoring_code": {name: sha256_file(root / name) for name in EMBEDDING_CODE}}
    write_json(root / rs.EMBEDDING_SEAL_FILE, {"body": body, "body_sha256": body_hash(body)})
    return root, questions, chunks


@pytest.fixture
def made(tmp_path):
    return build_root(tmp_path)


def test_the_seal_pins_rules_inputs_reranker_weights_code_and_the_embedding_seal(made):
    root, _, _ = made
    summary = rs.write_seal(root)
    body = json.loads((root / rs.SEAL_FILE).read_text(encoding="utf-8"))["body"]
    assert summary["body_sha256"] == body_hash(body)
    assert set(body["inputs"]["records"]) == set(rs.INPUT_RECORDS)
    assert set(body["scoring_code"]) == set(rs.SCORING_CODE)
    assert body["inputs"]["rerankers"]["medcpt-cross"]["sha256"] == PINNED["medcpt-cross"].sha256
    assert body["inputs"]["first_stage"]["keyword_parity_relative_tolerance"] == 0.002
    assert (
        body["embedding_seal"]["body_sha256"] == json.loads((root / rs.EMBEDDING_SEAL_FILE).read_text())["body_sha256"]
    )
    assert body["rules"]["k"]["value"] == cfg.ANSWER_K == 5
    assert rs.verify_seal(root) == body


def test_a_second_seal_is_refused_before_any_work(made, monkeypatch):
    root, _, _ = made
    rs.write_seal(root)

    def must_not_run(*args, **kwargs):
        raise AssertionError("the seal body was built although the seal exists")

    monkeypatch.setattr(rs, "seal_body", must_not_run)
    with pytest.raises(rs.SealError, match="written once"):
        rs.write_seal(root)


def test_a_preview_writes_only_to_scratch_and_may_repeat(made):
    root, _, _ = made
    rs.write_seal(root, preview=True)
    rs.write_seal(root, preview=True)
    assert (root / rs.PREVIEW_DIR / "retrieval_seal.json").exists()
    assert not (root / rs.SEAL_FILE).exists()


def test_no_seal_means_no_score(made):
    root, _, _ = made
    with pytest.raises(rs.SealError, match="no seal"):
        rs.verify_seal(root)


@pytest.mark.parametrize(
    "relative",
    [
        "navigator/retrieval/hybrid_pipeline.py",  # scoring code
        "navigator/retrieval/retrieval_score.py",  # scoring code
        rs.RANKINGS_FILE,  # input record
        "results/key_main.json",  # input record
        rs.CHUNKS_FILE,  # the passages the rerankers read
    ],
)
def test_any_pinned_file_changed_after_the_seal_is_refused(made, relative):
    root, _, _ = made
    rs.write_seal(root)
    path = root / relative
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(rs.SealError, match="changed since the seal"):
        rs.verify_seal(root)


def test_a_changed_reranker_pin_is_refused(made, monkeypatch):
    root, _, _ = made
    rs.write_seal(root)
    monkeypatch.setitem(rs.PINNED, "minilm-cross", Pin("model.safetensors", 1, "0" * 64))
    with pytest.raises(rs.SealError, match="reranker pins"):
        rs.verify_seal(root)


def test_a_changed_file_under_the_embedding_seal_is_refused_both_at_sealing_and_at_scoring(made, tmp_path):
    root, _, _ = made
    rs.write_seal(root)
    path = root / EMBEDDING_CODE[1]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(rs.SealError, match="files pinned by the embedding seal changed"):
        rs.verify_seal(root)
    fresh, _, _ = build_root(tmp_path / "second")
    other = fresh / EMBEDDING_CODE[0]
    other.write_bytes(other.read_bytes() + b" ")
    with pytest.raises(rs.SealError, match="files pinned by the embedding seal changed"):
        rs.write_seal(fresh, preview=True)


def test_an_edited_seal_body_is_refused(made):
    root, _, _ = made
    rs.write_seal(root)
    path = root / rs.SEAL_FILE
    seal = json.loads(path.read_text(encoding="utf-8"))
    seal["body"]["rules"]["k"]["value"] = 10
    path.write_text(json.dumps(seal), encoding="utf-8")
    with pytest.raises(rs.SealError, match="edited"):
        rs.verify_seal(root)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["depths"].update(keyword=30), "sealed depths"),
        (lambda r: r["keyword_parity"]["disagreements"].append({"query": "q1"}), "parity disagreements"),
        (lambda r: r["questions"].pop("q2"), "exactly the main questions"),
        (lambda r: r["questions"]["q1"]["dense"].pop(), "not at its sealed depth"),
    ],
)
def test_a_frozen_lists_record_unlike_the_sealed_settings_cannot_be_sealed(made, change, message):
    root, _, _ = made
    path = root / rs.RANKINGS_FILE
    rankings = json.loads(path.read_text(encoding="utf-8"))
    change(rankings)
    path.write_text(json.dumps(rankings), encoding="utf-8")
    with pytest.raises(rs.SealError, match=message):
        rs.write_seal(root, preview=True)


def test_framing_words_in_the_seal_are_refused(made, monkeypatch):
    root, _, _ = made
    real = rs.rules
    monkeypatch.setattr(rs, "rules", lambda: {**real(), "note": "approved by the Creator"})
    with pytest.raises(rs.SealError, match="framing words"):
        rs.write_seal(root, preview=True)


def test_every_setup_is_exactly_one_of_contestant_or_reference():
    assert set(rs.CONTESTANTS) | set(rs.REFERENCES) == set(SETUPS)
    assert not set(rs.CONTESTANTS) & set(rs.REFERENCES)
    assert {a for pair in rs.PAIRS for a in pair} == set(rs.CONTESTANTS) and len(rs.PAIRS) == 3


def test_the_real_rules_hold_no_framing_words():
    assert framing_words(json.dumps(rs.rules())) == []


def test_the_six_files_pinned_by_the_embedding_seal_still_match_it():
    """The embedding comparison's published result can only be re-checked while its pinned code is unchanged."""
    seal = json.loads((navigator.PROJECT_ROOT / rs.EMBEDDING_SEAL_FILE).read_text(encoding="utf-8"))
    pinned = seal["body"]["scoring_code"]
    assert len(pinned) == 6
    for name, digest in pinned.items():
        assert sha256_file(navigator.PROJECT_ROOT / name) == digest, name
    assert rs.embedding_seal_check(navigator.PROJECT_ROOT)["body_sha256"] == seal["body_sha256"]
