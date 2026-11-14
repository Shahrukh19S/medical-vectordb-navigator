"""Encoders: each one reads the text its card says, fits every frozen chunk whole, and makes the card's vectors.

The four known-answer checks of the encoders:
- (i)   token counts: each encoder's count of every frozen chunk equals the count the chunk stage recorded,
        and every main question fits each question encoder (so nothing is ever cut);
- (ii)  the card's own output: MedCPT's two cards print 6 numbers of each of 3 vectors; BGE-M3's card prints
        a 2 x 2 similarity table; bge-small's card prints no numbers, so its check is the card's own code run
        beside ours (the weakest of the four: it guards batching, padding and the instruction, not the rule);
- (iii) fp16 against fp32: checked ONCE (2026-11-13, cosine at least 0.999 on 100 seeded chunks per model)
        and recorded; not a test since every run is fp32 (fp16 measured slower on this card);
- (iv)  same input, same batch, same vector (GPU arithmetic is not promised bit-exact: cosine >= 0.99999).
The fast tests need only the tokenizer files; the model tests need the weights and a GPU and are skipped,
and counted, when either is absent.
"""

# random: the seeded chunk sample for check (iv)
import random

# numpy: comparing vectors
import numpy as np

# pytest: skipif for tests that need weights, a GPU or the frozen files; raises for refusals
import pytest

# torch: dtypes, the GPU check, and the card's reference code for bge-small
import torch

from navigator.answer_key.bm25 import passage
from navigator.chunks.fit import joined
from navigator.embeddings import CONTESTANTS
from navigator.embeddings.encoders import (
    BGE_SMALL_INSTRUCTION,
    RULES,
    Encoder,
    EncoderError,
    check_settings,
    load_tokenizer,
    passage_input,
    query_input,
    token_counts,
    tokenize,
)
from navigator.embeddings.weights import PINNED, snapshot_folder


def _have(key: str, weights: bool) -> bool:
    """True when the encoder's snapshot (and, if asked, its weight file) is on this machine."""
    try:
        folder = snapshot_folder(key)
    except OSError:  # the Hub library's not-downloaded errors are FileNotFoundError subclasses
        return False
    return (folder / PINNED[key].name).is_file() if weights else True


def _frozen():
    """(chunks, main questions), or None when the frozen files are absent (a fresh clone before the data steps)."""
    from navigator.answer_key.key_loader import KeyLoadError, load_key
    from navigator.answer_key.sample import SampleError, load_chunks

    try:
        return load_chunks(), load_key()
    except (OSError, SampleError, KeyLoadError):  # missing, or not the frozen files: those tests are skipped
        return None


FROZEN = _frozen()
GPU = torch.cuda.is_available()
needs_frozen = pytest.mark.skipif(FROZEN is None, reason="frozen chunks or key not present")
needs_tokenizers = pytest.mark.skipif(not all(_have(k, False) for k in RULES), reason="tokenizer files not downloaded")


def needs_model(key: str):
    """Skip unless this encoder's weights are downloaded and a CUDA GPU is visible."""
    return pytest.mark.skipif(not (GPU and _have(key, True)), reason=f"{key}: weights or GPU not available")


# ---- input forms (no downloads needed) ----


def test_medcpt_article_reads_header_and_body_as_two_texts():
    chunk = {"header": "Methods", "body": "We measured HbA1c."}
    assert passage_input("medcpt-article", chunk) == ("Methods", "We measured HbA1c.")


def test_bge_models_read_the_one_joined_text_bm25_also_indexes():
    chunk = {"header": "Methods", "body": "We measured HbA1c."}
    for key in ("bge-small", "bge-m3"):
        assert passage_input(key, chunk) == joined("Methods", "We measured HbA1c.") == passage(chunk)


def test_only_bge_small_questions_get_the_card_instruction():
    assert query_input("bge-small", "What is NAFLD?") == BGE_SMALL_INSTRUCTION + "What is NAFLD?"
    for key in ("medcpt-query", "bge-m3"):
        assert query_input(key, "What is NAFLD?") == "What is NAFLD?"
    assert BGE_SMALL_INSTRUCTION == "Represent this sentence for searching relevant passages: "


def test_rules_follow_each_card():
    # MedCPT raw, BGE normalised (each card as written); every contestant's two encoders have a rule.
    assert not RULES["medcpt-article"].normalise and not RULES["medcpt-query"].normalise
    assert RULES["bge-small"].normalise and RULES["bge-m3"].normalise
    assert {e for pair in CONTESTANTS.values() for e in pair} == set(RULES)


# ---- settings files and limits (tokenizer and settings files only) ----


@needs_tokenizers
def test_settings_files_agree_with_the_rules():
    for key in RULES:
        check_settings(snapshot_folder(key), key)  # raises on any disagreement


@needs_tokenizers
def test_settings_check_catches_a_mean_pooling_file(tmp_path):
    folder = snapshot_folder("bge-m3")
    (tmp_path / "1_Pooling").mkdir()
    pooling = (folder / "1_Pooling" / "config.json").read_text(encoding="utf-8")
    mean = pooling.replace('"pooling_mode_cls_token": true', '"pooling_mode_cls_token": false')
    mean = mean.replace('"pooling_mode_mean_tokens": false', '"pooling_mode_mean_tokens": true')
    (tmp_path / "1_Pooling" / "config.json").write_text(mean, encoding="utf-8")
    (tmp_path / "modules.json").write_text((folder / "modules.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(EncoderError, match="pooling"):
        check_settings(tmp_path, "bge-m3")


@needs_tokenizers
def test_a_text_over_the_limit_is_refused_never_cut():
    tokenizer = load_tokenizer("medcpt-query")
    with pytest.raises(EncoderError, match="over the limit of 64"):
        tokenize(tokenizer, ["glucose " * 100], limit=64)


@needs_tokenizers
def test_a_batch_mixing_pairs_and_texts_is_refused():
    with pytest.raises(EncoderError, match="mixes"):
        tokenize(load_tokenizer("medcpt-article"), [("a", "b"), "c"], limit=512)


# ---- check (i): token counts on the real frozen files ----


@needs_tokenizers
@needs_frozen
def test_check_i_every_chunk_count_equals_the_frozen_count():
    chunks, _ = FROZEN
    for key in ("medcpt-article", "bge-small", "bge-m3"):
        counts = token_counts(load_tokenizer(key), [passage_input(key, c) for c in chunks])
        wrong = [c["id"] for c, n in zip(chunks, counts, strict=True) if n != c["tokens"][key]]
        assert wrong == [], f"{key}: {len(wrong)} chunks differ from the frozen count"


@needs_tokenizers
@needs_frozen
def test_check_i_every_main_question_fits_each_question_encoder():
    _, questions = FROZEN
    limits = {"medcpt-query": 64, "bge-small": 512, "bge-m3": 8192}
    for key, limit in limits.items():
        counts = token_counts(load_tokenizer(key), [query_input(key, q["question"]) for q in questions])
        assert max(counts) <= limit, key


# ---- checks (ii) to (iv): the networks (weights + GPU) ----

# MedCPT article card ("Case 1"): three [title, abstract] pairs, and the printed first and last 3 numbers.
MEDCPT_ARTICLES = [
    (
        "Diagnosis and Management of Central Diabetes Insipidus in Adults",
        (
            "Central diabetes insipidus (CDI) is a clinical syndrome which results from loss or impaired function of "
            "vasopressinergic neurons in the hypothalamus/posterior pituitary, resulting in impaired synthesis and/or "
            "secretion of arginine vasopressin (AVP). [...]"
        ),
    ),
    (
        "Adipsic diabetes insipidus",
        (
            "Adipsic diabetes insipidus (ADI) is a rare but devastating disorder of water balance with significant "
            "associated morbidity and mortality. Most patients develop the disease as a result of hypothalamic "
            "destruction from a variety of underlying etiologies. [...]"
        ),
    ),
    (
        "Nephrogenic diabetes insipidus: a comprehensive overview",
        (
            "Nephrogenic diabetes insipidus (NDI) is characterized by the inability to concentrate urine that results "
            "in polyuria and polydipsia, despite having normal or elevated plasma concentrations of arginine "
            "vasopressin (AVP). [...]"
        ),
    ),
]
MEDCPT_ARTICLE_PRINTED = [
    [-0.0189, 0.0115, 0.0988, -0.0655, 0.3155, -0.0357],
    [-0.3402, -0.3064, -0.0749, -0.0799, 0.3332, 0.1263],
    [-0.2764, -0.0506, -0.0608, 0.0389, 0.2532, 0.1580],
]
# MedCPT query card ("Case 1").
MEDCPT_QUERIES = [
    "diabetes treatment",
    "How to treat diabetes?",
    "A 45-year-old man presents with increased thirst and frequent urination over the past 3 months.",
]
MEDCPT_QUERY_PRINTED = [
    [0.0413, 0.0084, -0.0491, -0.4963, -0.3830, -0.3593],
    [0.0801, 0.1193, -0.0905, -0.5380, -0.5059, -0.2944],
    [-0.3412, 0.1521, -0.0946, 0.0952, 0.1660, -0.0902],
]
# BGE-M3 card ("Dense Embedding"): its printed similarity, made with its own library in fp16.
BGE_M3_QUERIES = ["What is BGE M3?", "Defination of BM25"]  # the card's spelling, kept
BGE_M3_PASSAGES = [
    "BGE M3 is an embedding model supporting dense retrieval, lexical matching and multi-vector interaction.",
    (
        "BM25 is a bag-of-words retrieval function that ranks a set of documents based on the query terms appearing "
        "in each document"
    ),
]
BGE_M3_PRINTED = [[0.6265, 0.3477], [0.3499, 0.678]]

_loaded: dict = {}


def encoder(key: str, dtype: torch.dtype) -> Encoder:
    """One loaded encoder at a time (4 GB of GPU memory): reuse it if asked again, else free it and load anew."""
    if (key, dtype) not in _loaded:
        for old in _loaded.values():
            old.close()
        _loaded.clear()
        _loaded[(key, dtype)] = Encoder(key, dtype=dtype)
    return _loaded[(key, dtype)]


def _first_last_three(vectors: np.ndarray) -> np.ndarray:
    return np.concatenate([vectors[:, :3], vectors[:, -3:]], axis=1)


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


@needs_model("medcpt-article")
def test_check_ii_medcpt_article_matches_its_card():
    vectors = encoder("medcpt-article", torch.float32).encode(MEDCPT_ARTICLES)
    assert vectors.shape == (3, 768)
    assert np.allclose(_first_last_three(vectors), MEDCPT_ARTICLE_PRINTED, atol=1e-4)


@needs_model("medcpt-query")
def test_check_ii_medcpt_query_matches_its_card():
    vectors = encoder("medcpt-query", torch.float32).encode(MEDCPT_QUERIES)
    assert vectors.shape == (3, 768)
    assert np.allclose(_first_last_three(vectors), MEDCPT_QUERY_PRINTED, atol=1e-4)


@needs_model("bge-m3")
def test_check_ii_bge_m3_matches_its_card_similarity():
    model = encoder("bge-m3", torch.float32)  # the precision every run uses; the card printed fp16 results
    similarity = model.encode(BGE_M3_QUERIES) @ model.encode(BGE_M3_PASSAGES).T
    assert np.allclose(similarity, BGE_M3_PRINTED, atol=0.002)


@needs_model("bge-small")
def test_check_ii_bge_small_matches_its_card_code():
    # The card publishes no numbers, so its transformers snippet is run beside our encoder (weakest check).
    texts = [query_input("bge-small", "What is fatty liver disease?"), "A much longer passage " * 20]
    ours = encoder("bge-small", torch.float32).encode(texts, batch_size=2)
    tokenizer = load_tokenizer("bge-small")
    model = encoder("bge-small", torch.float32).model
    with torch.no_grad():
        batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(model.device)
        card = torch.nn.functional.normalize(model(**batch)[0][:, 0], p=2, dim=1).cpu().numpy()
    assert _cosines(ours, card).min() >= 0.999


def _sample_inputs(key: str, n: int = 100) -> list:
    chunks, _ = FROZEN
    return [passage_input(key, c) for c in random.Random(20261113).sample(chunks, n)]


@pytest.fixture(scope="module", params=["medcpt-article", "bge-small", "bge-m3"])
def chunk_encoder_key(request):
    """One passage encoder per run of check (iv), skipped when the frozen chunks, weights or GPU are absent."""
    key = request.param
    if FROZEN is None or not (GPU and _have(key, True)):
        pytest.skip(f"{key}: frozen chunks, weights or GPU not available")
    return key


def test_check_iv_same_input_same_batch_same_vector(chunk_encoder_key):
    key = chunk_encoder_key
    inputs = _sample_inputs(key, 16)
    model = encoder(key, torch.float32)
    assert _cosines(model.encode(inputs, batch_size=8), model.encode(inputs, batch_size=8)).min() >= 0.99999
