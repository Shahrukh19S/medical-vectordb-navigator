"""Tests for navigator/retrieval/rerankers.py: pins, the cards' printed scores, and the passage-only cut policy.

Model tests need the downloaded weights (`python -m navigator.retrieval.rerankers`); without them they are
skipped and counted. They run on the GPU when one is present.
"""

import pytest

from navigator.retrieval import rerankers

HAVE_WEIGHTS = all((rerankers.snapshot_folder(k) / p.file).exists() for k, p in rerankers.PINNED.items())
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="reranker weights not downloaded")


def test_pins_cover_exactly_the_two_reranker_candidates_at_their_frozen_revisions():
    from navigator.chunks.models import CANDIDATES

    reranker_keys = {spec.key for spec in CANDIDATES if spec.role == "reranker"}
    assert set(rerankers.PINNED) == reranker_keys == {"medcpt-cross", "minilm-cross"}
    assert all(len(p.sha256) == 64 for p in rerankers.PINNED.values())


@needs_weights
def test_weight_files_match_their_pins():
    for key in rerankers.PINNED:
        assert rerankers.verify(key).sha256 == rerankers.PINNED[key].sha256


@pytest.fixture(scope="module")
def medcpt():
    model = rerankers.Reranker("medcpt-cross")
    yield model
    model.close()


@pytest.fixture(scope="module")
def minilm():
    model = rerankers.Reranker("minilm-cross")
    yield model
    model.close()


MEDCPT_CARD_ARTICLES = [
    "Type 1 and 2 diabetes mellitus: A review on current treatment approach and gene therapy as potential intervention. Type 1 and type 2 diabetes mellitus is a serious and lifelong condition commonly characterised by abnormally elevated blood glucose levels due to a failure in insulin production or a decrease in insulin sensitivity and function. [...]",
    "Diabetes mellitus and its chronic complications. Diabetes mellitus is a major cause of morbidity and mortality, and it is a major risk factor for early onset of coronary heart disease. Complications of diabetes are retinopathy, nephropathy, and peripheral neuropathy. [...]",
    "Diagnosis and Management of Central Diabetes Insipidus in Adults. Central diabetes insipidus (CDI) is a clinical syndrome which results from loss or impaired function of vasopressinergic neurons in the hypothalamus/posterior pituitary, resulting in impaired synthesis and/or secretion of arginine vasopressin (AVP). [...]",
    "Adipsic diabetes insipidus. Adipsic diabetes insipidus (ADI) is a rare but devastating disorder of water balance with significant associated morbidity and mortality. Most patients develop the disease as a result of hypothalamic destruction from a variety of underlying etiologies. [...]",
    "Nephrogenic diabetes insipidus: a comprehensive overview. Nephrogenic diabetes insipidus (NDI) is characterized by the inability to concentrate urine that results in polyuria and polydipsia, despite having normal or elevated plasma concentrations of arginine vasopressin (AVP). [...]",
    "Impact of Salt Intake on the Pathogenesis and Treatment of Hypertension. Excessive dietary salt (sodium chloride) intake is associated with an increased risk for hypertension, which in turn is especially a major risk factor for stroke and other cardiovascular pathologies, but also kidney diseases. Besides, high salt intake or preference for salty food is discussed to be positive associated with stomach cancer, and according to recent studies probably also obesity risk. [...]",
]
MEDCPT_CARD_LOGITS = [6.9363, -8.2063, -8.7692, -12.3450, -10.4416, -15.8475]


@needs_weights
def test_medcpt_reproduces_its_cards_printed_scores(medcpt):
    scores, cut = medcpt.score("diabetes treatment", MEDCPT_CARD_ARTICLES)
    assert scores == pytest.approx(MEDCPT_CARD_LOGITS, abs=2e-3) and cut == 0


@needs_weights
def test_minilm_reproduces_its_cards_printed_scores(minilm):
    scores, _ = minilm.score(
        "How many people live in Berlin?",
        [
            "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.",
            "Berlin is well known for its museums.",
        ],
    )
    assert scores == pytest.approx([8.607138, -4.320078], abs=2e-3)


@needs_weights
@pytest.mark.parametrize("key", ["medcpt", "minilm"])
def test_only_the_passage_is_cut_and_every_cut_is_counted(key, request):
    model = request.getfixturevalue(key)
    question = " ".join(["insulin resistance in fatty liver"] * 60)  # about 300 tokens
    long_passage = " ".join(["hepatic steatosis and glucose"] * 150)  # far over the limit together
    short_passage = "a short passage"
    q_tokens = len(model.tokenizer(question, truncation=False)["input_ids"])  # [CLS] question [SEP]
    encoded = model.encode_pairs(question, [long_passage])
    segment = encoded["token_type_ids"][0].tolist()
    assert len(encoded["input_ids"][0]) == rerankers.MAX_LENGTH
    assert segment.count(0) == q_tokens  # the whole question survived; only the passage was cut
    lengths = model.pair_lengths(question, [long_passage, short_passage])
    assert lengths[0] > rerankers.MAX_LENGTH >= lengths[1]  # the count sees past the cut
    _, cut = model.score(question, [long_passage, short_passage])
    assert cut == 1


@needs_weights
def test_a_question_too_long_to_leave_room_for_a_passage_is_refused(minilm):
    with pytest.raises(rerankers.RerankerError, match="no room"):
        minilm.score(" ".join(["word"] * 600), ["passage"])


@needs_weights
def test_rerank_orders_by_score_and_breaks_ties_by_chunk_id(minilm, monkeypatch):
    monkeypatch.setattr(minilm, "score", lambda question, passages: ([1.0, 3.0, 3.0, 2.0], 0))
    ranked, _ = minilm.rerank("q", ["c", "b", "a", "d"], ["x", "y", "z", "w"])
    assert ranked == ["a", "b", "d", "c"]  # the WHOLE order comes back, not a cut prefix
