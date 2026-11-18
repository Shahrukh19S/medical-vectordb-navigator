"""Tests for the held-out scoring code (retrieval half) and its rehearsal checks. All offline, on synthetic data.

A tiny world (six chunks, two questions) stands in for the corpus: its "sealed" numbers are produced by the
sealed row and summary functions over hand-written lists, so the rehearsal's wiring is what is tested. Services
and models are fakes: an encoder returning fixed vectors, a live search returning chosen lists, a reranker
that reverses its input.
"""

# hashlib: the fake question vectors' hash, as the real encoder reports it
import hashlib

# json: write the small world's records
import json

# re: the source-text guards
import re

# pathlib.Path: the project root, for the source-text guards and the real-ids check
from pathlib import Path

# typing.ClassVar: the fake reranker's shared list of every instance made
from typing import ClassVar

# numpy: the fake chunk and question vectors
import numpy as np

# pytest: fixtures, skips and raises
import pytest

from navigator.answer_key.stages import STEP5, replacement_round
from navigator.embeddings.build import ids_sha256
from navigator.embeddings.score import summarise
from navigator.retrieval import heldout
from navigator.retrieval.retrieval_score import score_rows

ROOT = Path(__file__).resolve().parents[1]
HELDOUT_SOURCE = (ROOT / "navigator/retrieval/heldout.py").read_text(encoding="utf-8")

CHUNKS = [
    {"id": f"c{i}", "pmcid": f"PMC{i % 3}", "header": f"Title {i}", "body": text}
    for i, text in enumerate(
        [
            "insulin resistance in the liver",
            "liver fat and steatosis",
            "gut bacteria and diet",
            "insulin dose and glucose",
            "bacteria in the colon",
            "steatosis scored by biopsy",
        ]
    )
]
QUESTIONS = [
    {"id": "q1", "question": "insulin liver", "gold_main": "c0", "gold_also": []},
    {"id": "q2", "question": "gut bacteria", "gold_main": "c2", "gold_also": [{"chunk_id": "c4"}]},
]
FROZEN = {
    "q1": {"dense": ["c3", "c0", "c1"], "keyword": ["c0", "c3", "c1"]},
    "q2": {"dense": ["c2", "c4", "c5"], "keyword": ["c4", "c2", "c1"]},
}
JUDGED = {"q1": ["c0", "c1", "c3"], "q2": ["c2", "c4"]}
CHUNK_VECTORS = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.8, 0.2], [0.1, 0.9], [0.5, 0.5]], dtype=np.float32)
QUERY_VECTORS = np.array([[1, 0], [0, 1]], dtype=np.float32)
EMBEDDING_RULES = {
    "k": {"value": 2, "max_stored_depth": 3},
    "metrics": {"descriptive": {"hit_at": [1, 3], "mrr_depth": 3}},
    "winner": {"control": "bm25"},
}
RETRIEVAL_RULES = {
    "k": {"value": 1},
    "depths": {"keyword": 3},
    "metrics": {"descriptive": {"hit_at": [2, 3], "mrr_depth": 3}},
}
SETUPS = ("dense", "hybrid", "hybrid+medcpt-cross")
PMCID_OF = {c["id"]: c["pmcid"] for c in CHUNKS}


class FakeReranker:
    """Reverses the merged order; counts its warm-up and release, as the real one is used."""

    loaded: ClassVar[list] = []

    def __init__(self, key: str) -> None:
        self.key, self.warmed, self.closed = key, 0, 0
        FakeReranker.loaded.append(self)

    def warm(self) -> None:
        self.warmed += 1

    def rerank(self, question, chunk_ids, passages):
        return list(reversed(chunk_ids)), 0

    def close(self) -> None:
        self.closed += 1


def fake_encode(name, questions):
    vectors = QUERY_VECTORS[: len(questions)]
    return vectors, {"question_vectors_sha256": hashlib.sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest()}


def sealed_summaries(lists_by_name: dict, rules: dict) -> dict:
    """The 'sealed' numbers, made by the sealed row and summary functions over hand-written lists."""
    return {
        name: summarise(score_rows(lists, QUESTIONS, JUDGED, PMCID_OF, rules), rules)
        for name, lists in lists_by_name.items()
    }


def expected_pipeline_lists() -> dict:
    """What the three setups hand on over the frozen lists (fusion done by the sealed runner)."""
    from navigator.retrieval import hybrid_pipeline

    passage_of = {c["id"]: c["body"] for c in CHUNKS}
    out = {}
    for setup in SETUPS:
        reranker = {"medcpt-cross": FakeReranker("medcpt-cross")}
        out[setup] = {
            q["id"]: hybrid_pipeline.run(
                setup, FROZEN[q["id"]]["dense"], FROZEN[q["id"]]["keyword"], q["question"], passage_of, reranker
            ).ranked
            for q in QUESTIONS
        }
    return out


def write(root: Path, name: str, data) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A small project root with every record the rehearsal reads; the seals themselves are stubbed."""
    from navigator.answer_key.bm25 import chunk_index
    from navigator.embeddings.search import exact_top_k, keyword_top_k

    ids = [c["id"] for c in CHUNKS]
    np.save(tmp_path / "m.npy", CHUNK_VECTORS)
    runs = {"bge-m3": {"ids_sha256_in_row_order": ids_sha256(CHUNKS), "vector_file": "m.npy"}}
    sealed = {
        "embedding_rules": EMBEDDING_RULES,
        "embedding_runs": runs,
        "retrieval_rules": RETRIEVAL_RULES,
        "chosen": "hybrid+medcpt-cross",
        "setups": SETUPS,
    }
    monkeypatch.setattr(heldout, "sealed_inputs", lambda root: sealed)
    monkeypatch.setattr(heldout.embedding_seal, "judged_ids", lambda questions, frozen, root: (JUDGED, {}))
    exact = exact_top_k(CHUNK_VECTORS, ids, QUERY_VECTORS, 3)
    control = keyword_top_k(chunk_index(CHUNKS), [q["question"] for q in QUESTIONS], 3)
    embedding_lists = {
        "bge-m3": {q["id"]: top for q, top in zip(QUESTIONS, exact, strict=True)},
        "bm25": {q["id"]: top for q, top in zip(QUESTIONS, control, strict=True)},
    }
    write(
        tmp_path,
        heldout.EMBEDDING_SCORES_FILE,
        {
            "summaries": sealed_summaries(embedding_lists, EMBEDDING_RULES),
            "question_encoding": {"bge-m3": fake_encode("bge-m3", QUESTIONS)[1]},
        },
    )
    write(
        tmp_path,
        heldout.RETRIEVAL_SCORES_FILE,
        {"summaries": sealed_summaries(expected_pipeline_lists(), RETRIEVAL_RULES)},
    )
    write(tmp_path, "results/key_judged_ids.json", {"questions": JUDGED})
    write(tmp_path, heldout.seal.RANKINGS_FILE, {"questions": FROZEN})
    write(tmp_path, heldout.SPLIT_RECORD, {"groups": {"main": ["q1", "q2"], "heldout": ["h1", "h2"]}})
    write(tmp_path, heldout.REPLACEMENTS_RECORD, {"replaces": {"h2r1": "h2"}})
    step5 = {"A1": {"item": "q1"}, "A2": {"item": "q2"}, "A3": {"item": "h1"}, "A4": {"item": "h2"}}
    write(tmp_path, STEP5.map_file.relative_to(heldout.ROOT).as_posix(), step5)
    write(tmp_path, replacement_round(1).map_file.relative_to(heldout.ROOT).as_posix(), {"B1": {"item": "h2r1"}})
    return tmp_path


def run(world, first_stage=None, encode=fake_encode, keyword_scores=None):
    FakeReranker.loaded = []
    return heldout.rehearse(
        QUESTIONS,
        CHUNKS,
        encode=encode,
        count_tokens=lambda texts: [5 for _ in texts],
        load_vectors=lambda name: np.load(world / name),
        first_stage=first_stage
        or (lambda text, vector: (FROZEN[qid_of(text)]["dense"], FROZEN[qid_of(text)]["keyword"], [])),
        keyword_scores=keyword_scores or (lambda text: {}),
        load_reranker=FakeReranker,
        root=world,
    )


def qid_of(text: str) -> str:
    return next(q["id"] for q in QUESTIONS if q["question"] == text)


# --- the whole rehearsal on the small world ---------------------------------------------------------------------


def test_rehearsal_passes_when_everything_reproduces(world):
    record = run(world)
    assert record["check_frozen_lists"]["passed"], record["check_frozen_lists"]
    assert record["check_live_lists"]["passed"]
    assert record["check_live_lists"]["questions_with_differing_lists"] == 0
    assert record["heldout_ids_in_review_maps"]["in_exactly_one_check"] == 2
    assert record["passed"]
    assert "navigator/retrieval/heldout.py" in record["modules"]


def test_the_record_keeps_the_produced_numbers_so_it_can_be_rechecked_alone(world):
    record = run(world)["check_frozen_lists"]
    sealed_embedding = json.loads((world / heldout.EMBEDDING_SCORES_FILE).read_text(encoding="utf-8"))["summaries"]
    sealed_pipeline = json.loads((world / heldout.RETRIEVAL_SCORES_FILE).read_text(encoding="utf-8"))["summaries"]
    for produced, sealed in (
        (record["produced_embedding_summaries"], sealed_embedding),
        (record["produced_pipeline_summaries"], sealed_pipeline),
    ):
        assert set(produced) == set(sealed)
        for name in sealed:
            assert produced[name]["primary_hit_count"] == sealed[name]["primary_hit_count"]
            assert produced[name]["mrr"] == sealed[name]["mrr"]


def test_check_i_fails_when_a_sealed_number_differs(world):
    path = world / heldout.RETRIEVAL_SCORES_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["summaries"]["hybrid"]["primary_hit_count"] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    record = run(world)
    assert not record["check_frozen_lists"]["passed"]
    assert any(line.startswith("hybrid primary_hit_count") for line in record["check_frozen_lists"]["pipeline"])
    assert not record["passed"]


def test_check_i_fails_when_the_dense_question_vectors_differ(world):
    def other_encode(name, questions):
        vectors, _ = fake_encode(name, questions)
        return vectors, {"question_vectors_sha256": "0" * 64}

    record = run(world, encode=other_encode)
    assert not record["check_frozen_lists"]["dense_question_vectors_equal"]
    assert not record["passed"]


def test_rehearsal_reranks_twice_and_releases_each_reranker(world):
    run(world)
    assert FakeReranker.loaded, "the chosen setup's reranker was never loaded"
    assert all(r.warmed == 1 and r.closed == 1 for r in FakeReranker.loaded)


def test_check_ii_fails_on_an_unexplained_dense_change(world):
    def live(text, vector):
        qid = qid_of(text)
        dense = list(FROZEN[qid]["dense"])
        if qid == "q1":
            dense[0] = "c5"  # c5 ranks inside the exact top 20 of six chunks: not a boundary swap
        return dense, FROZEN[qid]["keyword"], []

    record = run(world, first_stage=live)
    assert record["check_live_lists"]["unexplained"] == ["q1"]
    assert not record["check_live_lists"]["passed"]


def test_rehearsal_refuses_questions_that_are_not_the_main_ones(world):
    with pytest.raises(heldout.HeldOutError, match="exactly the main questions"):
        heldout.rehearse(
            QUESTIONS[:1],
            CHUNKS,
            encode=fake_encode,
            count_tokens=lambda texts: [5],
            load_vectors=lambda name: np.load(world / name),
            first_stage=lambda text, vector: ([], [], []),
            keyword_scores=lambda text: {},
            load_reranker=FakeReranker,
            root=world,
        )


# --- the pieces --------------------------------------------------------------------------------------------------


def test_medcpt_is_marked_not_scored_instead_of_stopping_the_run():
    questions = [{"id": "a", "question": "x"}, {"id": "b", "question": "y"}]
    result = heldout.medcpt_scorable(questions, lambda texts: [10, 65])
    assert result == {"limit": 64, "longest": 65, "over_limit": ["b"], "scorable": False}
    assert heldout.medcpt_scorable(questions, lambda texts: [10, 64])["scorable"]


def test_a_model_not_scored_is_skipped_and_never_encoded(tmp_path):
    np.save(tmp_path / "m.npy", CHUNK_VECTORS)
    runs = {"medcpt-article": {"ids_sha256_in_row_order": ids_sha256(CHUNKS), "vector_file": "m.npy"}}
    encoded = []

    def encode(name, questions):
        encoded.append(name)
        return fake_encode(name, questions)

    rankings, encoding = heldout.embedding_rankings(
        QUESTIONS,
        CHUNKS,
        runs,
        EMBEDDING_RULES,
        encode,
        lambda n: np.load(tmp_path / n),
        {"scorable": False, "limit": 64, "over_limit": ["q2"]},
    )
    assert rankings["medcpt-article"] is None and encoded == []
    assert "not_scored" in encoding["medcpt-article"]
    assert rankings["bm25"] is not None
    summaries = heldout.summaries_of({"medcpt-article": None}, EMBEDDING_RULES)
    assert summaries == {"medcpt-article": "not scored"}


def test_embedding_rankings_refuse_a_changed_chunk_order(tmp_path):
    runs = {"bge-m3": {"ids_sha256_in_row_order": "different", "vector_file": "m.npy"}}
    with pytest.raises(heldout.HeldOutError, match="chunk order"):
        heldout.embedding_rankings(QUESTIONS, CHUNKS, runs, EMBEDDING_RULES, fake_encode, None, {"scorable": True})


def test_dense_swap_is_explained_only_at_the_boundary():
    exact = [f"x{i}" for i in range(1, 51)]
    frozen = exact[:30]
    live_boundary = exact[:29] + ["x31"]  # x30 out, x31 in: both rank 21 to 40
    assert heldout.dense_swap_explained(live_boundary, frozen, exact)["explained"]
    live_far = ["x45"] + exact[1:30]  # x1 out (rank 1), x45 in (rank 45)
    result = heldout.dense_swap_explained(live_far, frozen, exact)
    assert not result["explained"] and set(result["outside_boundary"]) == {"x1", "x45"}


def test_keyword_swap_uses_the_tolerance_of_the_stored_weights():
    scores = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.9999}
    assert heldout.keyword_swap_explained(["a", "b", "d"], scores, 3)["explained"]  # a near-tie at the boundary
    assert not heldout.keyword_swap_explained(["a", "c", "d"], scores, 3)["explained"]  # b clearly above, missing


def test_compare_lists_reports_only_the_questions_that_differ():
    live = {"q1": dict(FROZEN["q1"]), "q2": {"dense": ["c2", "c4", "c0"], "keyword": FROZEN["q2"]["keyword"]}}
    result = heldout.compare_lists(live, FROZEN, lambda qid: ["c2", "c4", "c5", "c0"], lambda qid: {}, 3)
    assert result["questions_differing"] == ["q2"]
    assert result["per_question"]["q1"] == {"dense_equal": True, "keyword_equal": True}


def test_a_changed_hit_must_be_on_an_explained_question():
    frozen_rows = {"s": {"q1": {"hit": {"1": True}}, "q2": {"hit": {"1": False}}}}
    live_rows = {"s": {"q1": {"hit": {"1": False}}, "q2": {"hit": {"1": False}}}}
    assert heldout.compare_hits(live_rows, frozen_rows, 1, {"q1"})["untraced"] == []
    assert heldout.compare_hits(live_rows, frozen_rows, 1, set())["untraced"] == ["q1"]


def test_compare_summaries_names_each_difference():
    sealed = {"s": {"primary_hit_count": 3, "mrr": "1/2", "hit_counts": {"1": 3}}}
    assert heldout.compare_summaries({"s": dict(sealed["s"])}, sealed) == []
    changed = {"s": {"primary_hit_count": 3, "mrr": "1/3", "hit_counts": {"1": 3}}}
    assert heldout.compare_summaries(changed, sealed) == ["s mrr: 1/3 vs sealed 1/2"]
    assert heldout.compare_summaries({"s": "not scored"}, sealed) == ["s: not scored, but the sealed record scored it"]


def test_pipeline_results_runs_only_the_questions_asked_for():
    passage_of = {c["id"]: c["body"] for c in CHUNKS}
    FakeReranker.loaded = []
    results, differing = heldout.pipeline_results(QUESTIONS, FROZEN, passage_of, SETUPS, FakeReranker, only={"q2"})
    assert all(set(by_q) == {"q2"} for by_q in results.values())
    assert differing == {"hybrid+medcpt-cross": 0}
    empty, _ = heldout.pipeline_results(QUESTIONS, FROZEN, passage_of, SETUPS, FakeReranker, only=set())
    assert empty["hybrid+medcpt-cross"] == {} and len(FakeReranker.loaded) == 1  # nothing loaded for no questions


def test_final_ids_apply_the_replacements_and_coverage_counts_each_map(world):
    assert heldout.final_ids("heldout", world) == ["h1", "h2r1"]
    coverage = heldout.map_coverage(["h1", "h2r1", "h9"], world)
    assert coverage["in_exactly_one_check"] == 2 and coverage["not_found"] == ["h9"]


def test_the_rehearsal_record_refuses_framing_words():
    with pytest.raises(heldout.HeldOutError, match="framing"):
        heldout.refuse_framing({"what": "a step in the Milestone"})


def test_sealed_inputs_refuse_scores_made_under_another_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(heldout.embedding_seal, "verify_seal", lambda root: {"rules": {}, "inputs": {"runs": {}}})
    monkeypatch.setattr(heldout.seal, "verify_seal", lambda root: {"rules": {}})
    write(tmp_path, heldout.seal.SEAL_FILE, {"body_sha256": "aaa"})
    write(tmp_path, heldout.RETRIEVAL_SCORES_FILE, {"seal_body_sha256": "bbb", "winner": {"winner": "hybrid"}})
    with pytest.raises(heldout.HeldOutError, match="not made under the current retrieval seal"):
        heldout.sealed_inputs(tmp_path)
    write(tmp_path, heldout.RETRIEVAL_SCORES_FILE, {"seal_body_sha256": "aaa", "winner": {"winner": "hybrid"}})
    assert heldout.sealed_inputs(tmp_path)["setups"] == ("dense", "hybrid", "hybrid")


# --- guards on the source text and on the real ids ----------------------------------------------------------------


def test_heldout_code_opens_no_key_group_and_never_names_the_heldout_key_file():
    assert re.findall(r"load_key", HELDOUT_SOURCE) == [], "the held-out scoring code must never load a key"
    assert "key_heldout" not in HELDOUT_SOURCE
    assert "extension" not in HELDOUT_SOURCE


def test_the_real_heldout_ids_are_each_in_exactly_one_review_map():
    if not (ROOT / STEP5.map_file.relative_to(heldout.ROOT)).exists():
        pytest.skip("the private review maps are not present (they are git-ignored)")
    ids = heldout.final_ids("heldout")
    coverage = heldout.map_coverage(ids)
    assert len(ids) == 20 and coverage["in_exactly_one_check"] == 20
