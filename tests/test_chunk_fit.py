"""Offline tests for the per-model fit checks and the edge-case selection, plus a few on the real tokenizers.

The fit checks are tested with a small tokenizer built in memory: every word is one token, and it adds the same
special tokens a BERT model does ([CLS] text [SEP] for one text, [CLS] A [SEP] B [SEP] for a pair), so every
expected count can be checked by eye. The last tests use the five downloaded tokenizers; they are SKIPPED, and
pytest prints how many, on a machine where `python -m navigator.chunks.fetch` has not been run.
"""

# os: offline mode for the real-tokenizer tests (no test may reach the network)
import os

# types.SimpleNamespace: a stand-in chunk with only the fields the checks read
from types import SimpleNamespace

# pytest: raises() for the stops, skipif for the tests that need downloaded files
import pytest

# tokenizers: the in-memory tokenizer
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from navigator.chunks import JOINED_TOKENS, QUERY_TOKENS
from navigator.chunks.edges import has_line_break_paragraph, scores, select
from navigator.chunks.fit import FitError, ModelCheck, fit_all, fit_chunk, input_tokens

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _bert_like() -> Tokenizer:
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return tok


TOK = _bert_like()
SPECIALS = {"single": 2, "pair": 3}


def check(key: str, form: str, limit: int = 512, binds: bool = True) -> ModelCheck:
    return ModelCheck(key, form, limit, binds, SPECIALS)


def text(n: int) -> str:
    return " ".join(["w"] * n)


def chunk(header: str, body: str, cid: str = "c1") -> SimpleNamespace:
    return SimpleNamespace(id=cid, pmcid="PMC1", order=0, header=header, body=body)


# ---- the input each model really receives ------------------------------------------------------------------------
def test_each_input_form_counts_its_own_special_tokens():
    header, body = text(10), text(100)
    assert input_tokens(check("bi", "single"), TOK, header, body) == 110 + 2
    assert input_tokens(check("medcpt", "pair"), TOK, header, body) == 110 + 3
    assert input_tokens(check("reranker", "query_pair"), TOK, header, body) == QUERY_TOKENS + 110 + 3


def test_an_unknown_input_form_is_an_error_not_a_guess():
    with pytest.raises(ValueError):
        input_tokens(check("x", "triple"), TOK, "a", "b")


# ---- the checks --------------------------------------------------------------------------------------------------
def test_a_full_size_chunk_fits_every_form():
    checks = [check("bi", "single"), check("medcpt", "pair"), check("reranker", "query_pair")]
    tokens, failures, _ = fit_chunk(text(62), text(384), checks, {c.key: TOK for c in checks})
    assert failures == []
    assert tokens == {"bi": 448, "medcpt": 449, "reranker": 61 + 446 + 3}  # 510: the reranker's two spare tokens


def test_the_medcpt_pair_is_checked_against_its_own_limit_never_448():
    # 449 with the pair's 3 special tokens, and the 512 limit is what binds it
    tokens, failures, _ = fit_chunk(text(62), text(384), [check("medcpt", "pair", binds=False)], {"medcpt": TOK})
    assert tokens["medcpt"] == 449 and failures == []


def test_over_448_under_a_binding_model_is_a_stop():
    checks = [check("bi", "single")]
    _, failures, _ = fit_chunk(text(62), text(385), checks, {"bi": TOK})
    assert any(f"over {JOINED_TOKENS}" in f for f in failures)
    with pytest.raises(FitError, match="c9"):
        fit_all([chunk(text(62), text(385), "c9")], checks, {"bi": TOK})


def test_over_a_models_own_limit_is_a_stop_even_when_it_does_not_bind():
    checks = [check("big", "single", limit=100, binds=False)]
    _, failures, _ = fit_chunk(text(10), text(95), checks, {"big": TOK})
    assert failures == ["big 107 over its limit 100"]


def test_a_reranker_needs_room_for_the_question():
    # 448 for the passage alone still fits a bi-encoder, but 61 + 447 + 3 = 511 leaves one token: fine; one more word is not
    reranker = [check("reranker", "query_pair", binds=False)]
    assert fit_chunk(text(62), text(385), reranker, {"reranker": TOK})[1] == []
    assert fit_chunk(text(62), text(387), reranker, {"reranker": TOK})[1] == ["reranker 513 over its limit 512"]


def test_fit_all_reports_headroom_and_who_counted_highest():
    checks = [check("bi", "single"), check("other", "single")]
    _, tally, headroom = fit_all([chunk(text(5), text(10))], checks, {"bi": TOK, "other": TOK})
    assert headroom == {"bi": 512 - 17, "other": 512 - 17}
    assert tally["highest body count: bi"] == 1 and tally["highest body count: other"] == 1  # a tie credits both


# ---- the edge-case selection ---------------------------------------------------------------------------------------
def words(value: str) -> int:
    return len(value.split())


def article(pmcid: str, title: str, blocks: list[tuple[str, str]], kind: str = "paragraph") -> dict:
    return {"pmcid": pmcid, "title": title, "blocks": [{"path": p, "kind": kind, "text": t} for p, t in blocks]}


def test_scores_measure_each_criterion():
    a = article(
        "PMC1",
        "a b c",
        [("Methods > Design > Sites", "One two three. Four five."), ("Methods > Analysis", "x"), ("Results", "y z")],
    )
    assert scores(a, words) == {
        "longest block": 5,
        "longest title": 3,
        "deepest section path": 3,
        "most sub-sections in one top-level section": 2,
        "longest sentence": 3,
    }


def test_selection_skips_the_probe_and_repeats_and_breaks_ties_by_id():
    big = article("PMC9", "t " * 30, [("Results > A > B > C", " ".join(["w"] * 50))])
    tie_a = article("PMC2", "short", [("Results", "w w w w")])
    tie_b = article("PMC3", "short", [("Results", "w w w w")])
    probe = article("PMC1", "t " * 99, [("Results", " ".join(["w"] * 99))])
    fillers = [article(f"PMC5{i}", "f", [("Results", "w")]) for i in range(3)]  # enough for all five criteria
    entries = select([big, tie_a, tie_b, probe, *fillers], words, probe=["PMC1"], low_share=[], seed=2026)
    picked = [e["pmcid"] for e in entries]
    assert "PMC1" not in picked  # the probe article wins every criterion, but is never taken
    assert picked[:3] == ["PMC9", "PMC2", "PMC3"]  # PMC9 first, then the ties in id order
    assert len(picked) == len(set(picked))


def test_line_break_draw_is_seeded_and_low_share_repeats_are_listed_not_replaced():
    arts = [article(f"PMC{i}", "t", [("Results", "a\nb")]) for i in range(10, 20)]
    first = select(arts, words, probe=[], low_share=["PMC10"], seed=2026)
    second = select(arts, words, probe=[], low_share=["PMC10"], seed=2026)
    assert first == second
    assert sum(e["criterion"] == "line break inside a paragraph" for e in first) == 5
    assert first[-1]["criterion"].startswith("lowest kept share (already listed")
    assert has_line_break_paragraph(arts[0]) and not has_line_break_paragraph(
        article("PMC1", "t", [("R", "a")], "list")
    )


# ---- on the real downloaded tokenizers (skipped on a fresh clone) ---------------------------------------------------
def _have_tokenizers() -> bool:
    try:
        from navigator.chunks.fetch import snapshot_path
        from navigator.chunks.models import CANDIDATES

        for spec in CANDIDATES:
            snapshot_path(spec)
    except Exception:  # noqa: BLE001 - any failure to find the files means "not downloaded here": skip
        return False
    return True


needs_tokenizers = pytest.mark.skipif(not _have_tokenizers(), reason="tokenizer files not downloaded (.hf_cache/)")


@needs_tokenizers
def test_real_binding_set_is_the_four_512_models():
    from navigator.chunks.run import load_context

    context = load_context()
    assert sorted(c.key for c in context.checks if c.binds) == [
        "bge-small",
        "medcpt-article",
        "medcpt-cross",
        "minilm-cross",
    ]
    assert context.limits["bge-m3"] == 8192


@needs_tokenizers
def test_real_join_adds_no_tokens_and_a_full_chunk_fits():
    from navigator.chunks.run import load_context
    from navigator.chunks.tokens import count

    context = load_context()
    header = "TXNIP Regulates Peripheral Glucose Metabolism in Humans\nMethods > Participants; Statistical analysis"
    body = "HbA1c levels fell (p < 0.05).\n\nInsulin-stimulated glucose uptake rose by 25.9 vs. 26.4 percent."
    for key, tokenizer in context.tokenizers.items():
        assert count(tokenizer, header + "\n\n" + body) == count(tokenizer, header) + count(tokenizer, body), key
    assert fit_chunk(header, body, context.checks, context.tokenizers)[1] == []


def test_too_few_articles_for_the_criteria_is_a_clear_error():
    with pytest.raises(ValueError, match="no article left"):
        select([article("PMC2", "t", [("Results", "w")])], words, probe=[], low_share=[], seed=2026)
