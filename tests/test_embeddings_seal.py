"""The seal: judged ids built from the review files, every input and the scoring code pinned, edits refused.

Every test runs on a small synthetic project root (60 chunks, 3 main questions, made-up review files, small
vector files), never on the real key or vectors: no real question is scored or even read here.
`build_root` is shared with the score tests.
"""

# json: write the synthetic records
import json

# shutil: copy the real scoring source files into the synthetic root (the seal hashes them)
import shutil

# numpy: the small vector files
import numpy as np

# pytest: fixtures, raises, monkeypatch
import pytest

import navigator
from navigator.answer_key import CHUNKS_FINGERPRINT
from navigator.embeddings import CONTESTANTS, seal
from navigator.embeddings.build import ids_sha256
from navigator.embeddings.seal import SCORING_CODE, SealError, judged_ids, verify_seal, write_seal

DIMS = {"medcpt-article": 768, "bge-small": 384, "bge-m3": 1024}  # the real widths: the cost table is keyed by them
SECONDS = {"medcpt-article": 866.0, "bge-small": 288.6, "bge-m3": 3631.4}


def write_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def build_root(tmp_path, n_chunks: int = 60):
    """A project root with everything the seal reads: run records + vectors, key files, review files, code."""
    root = tmp_path / "root"
    chunks = [
        {"id": f"c{i:03d}", "pmcid": f"PMC{i // 5}", "header": f"Title {i}", "body": f"word{i} liver fat {i % 7}"}
        for i in range(n_chunks)
    ]
    rng = np.random.default_rng(7)
    for key, dim in DIMS.items():
        vectors = rng.normal(size=(n_chunks, dim)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        path = root / "data" / "embeddings" / f"{key}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        write_json(
            root / "results" / f"embedding_run_{key}.json",
            {
                "chunks": {"fingerprint": CHUNKS_FINGERPRINT, "ids_sha256_in_row_order": ids_sha256(chunks)},
                "vectors": {
                    "file": f"data/embeddings/{key}.npy",
                    "sha256": seal.sha256_raw(path),
                    "shape": [n_chunks, dim],
                },
                "run": {"embedding_seconds": SECONDS[key]},
            },
        )
    questions = [
        {"id": "q1", "question": "liver fat word0", "gold_main": "c000", "gold_also": [{"chunk_id": "c010"}]},
        {"id": "q2", "question": "word20 liver", "gold_main": "c020", "gold_also": []},
        {"id": "q3r1", "question": "word30 fat", "gold_main": "c030", "gold_also": []},
    ]
    write_json(root / "results" / "key_main.json", {"fingerprint": "f" * 64, "questions": questions})
    write_json(root / "results" / "key_report.json", {"trigger_rule": {"threshold": 0.09, "n": 85}})
    rows = [
        {"dimensions": d, "storage_gb": 0.04 + d / 100_000, "write_units_full_ingest": 40_000 + d * 30}
        for d in (384, 768, 1024)
    ]
    for row in rows:
        row["write_units_reingest"] = 2 * row["write_units_full_ingest"]
    write_json(root / "results" / "chunk_report.json", {"sizing": {"rows_at_mean_sizes": rows}})
    # step 5 review files: q1 and q2 plus a held-out item that must never be resolved
    step5 = root / "data" / "key" / "candidates"
    write_json(
        step5 / "map.json",
        {
            "a1": {
                "item": "q1",
                "chunk_id": "c000",
                "candidates": {"C01": {"chunk_id": "c001"}, "C02": {"chunk_id": "c002"}},
            },
            "a2": {"item": "q2", "chunk_id": "c020", "candidates": {"C01": {"chunk_id": "c021"}}},
            "a3": {"item": "h1", "chunk_id": "c040", "candidates": {"C01": {"chunk_id": "c041"}}},
        },
    )
    write_json(step5 / "review_filtered" / "a1.json", {"candidates": [{"label": "C01"}, {"label": "C99"}]})
    write_json(step5 / "review_filtered" / "a2.json", {"candidates": [{"label": "C01"}]})
    write_json(step5 / "review_filtered" / "a3.json", {"candidates": [{"label": "C01"}]})
    round1 = root / "data" / "key" / "replacements" / "round_1_check" / "candidates"
    write_json(
        round1 / "map.json", {"r1": {"item": "q3r1", "chunk_id": "c030", "candidates": {"C01": {"chunk_id": "c031"}}}}
    )
    write_json(round1 / "review_filtered" / "r1.json", {"candidates": [{"label": "C01"}]})
    for name in SCORING_CODE:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(navigator.PROJECT_ROOT / name, target)
    return root, questions, chunks


@pytest.fixture
def made(tmp_path):
    return build_root(tmp_path)


def frozen(chunks) -> set[str]:
    return {c["id"] for c in chunks}


def test_judged_ids_hold_gold_source_and_shown_candidates_only(made):
    root, questions, chunks = made
    ids, counts = judged_ids(questions, frozen(chunks), root)
    assert ids == {"q1": ["c000", "c001", "c010"], "q2": ["c020", "c021"], "q3r1": ["c030", "c031"]}
    assert "h1" not in ids  # the held-out item in the same map is never resolved
    assert counts["labels_resolving_to_no_frozen_chunk"] == 1  # C99
    assert counts["questions"] == 3


def test_a_main_question_without_a_review_file_stops_the_seal(made):
    root, questions, chunks = made
    extra = [*questions, {"id": "q9", "question": "x", "gold_main": "c050", "gold_also": []}]
    with pytest.raises(SealError, match="no review file"):
        judged_ids(extra, frozen(chunks), root)


def test_the_seal_pins_rules_inputs_and_every_scoring_file(made):
    root, questions, chunks = made
    summary = write_seal(questions, frozen(chunks), root)
    body = verify_seal(root)
    assert summary["seal"] == root / "results" / "embedding_seal.json"
    assert body["rules"]["k"]["value"] == 30
    assert body["rules"]["k"]["source"]["line"] == 91
    assert set(body["scoring_code"]) == set(SCORING_CODE)
    assert set(body["inputs"]["runs"]) == set(CONTESTANTS)
    assert body["tie_break_embedding_seconds"] == SECONDS
    assert body["rules"]["statistics"]["difference"]["order"] == "bge-m3 minus medcpt-article"
    assert all(line["fits_starter"] for line in body["feasibility"]["per_dimensions"].values())


def test_a_second_seal_is_refused_before_any_work(made, monkeypatch):
    root, questions, chunks = made
    write_seal(questions, frozen(chunks), root)

    def must_not_run(*args, **kwargs):
        raise AssertionError("the judged ids were rebuilt before the refusal")

    monkeypatch.setattr(seal, "judged_ids", must_not_run)
    with pytest.raises(SealError, match="written once"):
        write_seal(questions, frozen(chunks), root)


def test_a_preview_writes_only_to_scratch_and_may_repeat(made):
    root, questions, chunks = made
    write_seal(questions, frozen(chunks), root, preview=True)
    write_seal(questions, frozen(chunks), root, preview=True)
    assert (root / "results" / "scratch" / "embedding_seal.json").exists()
    assert not (root / "results" / "embedding_seal.json").exists()
    assert not (root / "results" / "key_judged_ids.json").exists()


def test_no_seal_means_no_score(made):
    root, _, _ = made
    with pytest.raises(SealError, match="no seal"):
        verify_seal(root)


@pytest.mark.parametrize(
    ("relative", "what"),
    [
        ("navigator/embeddings/score.py", "scoring code"),
        ("navigator/answer_key/bm25.py", "the keyword search"),
        ("data/embeddings/bge-m3.npy", "a vector file"),
        ("results/key_judged_ids.json", "the judged ids"),
        ("results/key_main.json", "the key"),
        ("results/embedding_run_bge-small.json", "a run record"),
    ],
)
def test_any_pinned_file_changed_after_the_seal_is_refused(made, relative, what):
    root, questions, chunks = made
    write_seal(questions, frozen(chunks), root)
    target = root / relative
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(SealError, match="changed since the seal"):
        verify_seal(root)


def test_an_edited_seal_body_is_refused(made):
    root, questions, chunks = made
    write_seal(questions, frozen(chunks), root)
    path = root / "results" / "embedding_seal.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["body"]["rules"]["k"]["value"] = 50
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SealError, match="was edited"):
        verify_seal(root)


def test_a_vector_file_unlike_its_run_record_cannot_be_sealed(made):
    root, questions, chunks = made
    target = root / "data" / "embeddings" / "bge-m3.npy"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(SealError, match="does not match its run record"):
        write_seal(questions, frozen(chunks), root)


def test_k_beyond_the_stored_depth_is_refused(made, monkeypatch):
    root, questions, chunks = made
    monkeypatch.setattr(seal, "K", 60)
    with pytest.raises(SealError, match="stored depth"):
        write_seal(questions, frozen(chunks), root)


def test_a_trigger_rule_unlike_the_key_report_is_refused(made):
    root, questions, chunks = made
    write_json(root / "results" / "key_report.json", {"trigger_rule": {"threshold": 0.12, "n": 85}})
    with pytest.raises(SealError, match="trigger rule"):
        write_seal(questions, frozen(chunks), root)


def test_framing_words_in_the_seal_are_refused(made, monkeypatch):
    root, questions, chunks = made
    real_rules = seal.rules
    monkeypatch.setattr(seal, "rules", lambda: {**real_rules(), "note": "decided by the Creator"})
    with pytest.raises(SealError, match="framing words"):
        write_seal(questions, frozen(chunks), root)
    assert not (root / "results" / "embedding_seal.json").exists()
    assert not (root / "results" / "key_judged_ids.json").exists()  # no orphan to block the next attempt


def test_the_real_rules_hold_no_framing_words():
    from navigator.embeddings.build import framing_words

    assert framing_words(json.dumps(seal.rules())) == []
