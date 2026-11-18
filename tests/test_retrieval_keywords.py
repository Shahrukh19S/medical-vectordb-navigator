"""Tests for navigator/retrieval/keywords.py: term shapes, whole-word truth, the seeded sample, both checks.

Offline: synthetic texts and a fake index whose text search behaves like an OR-ing BM25 engine.
"""

# SimpleNamespace: light stand-ins for SDK response objects
from types import SimpleNamespace

import pytest

from navigator.retrieval import keywords


@pytest.mark.parametrize(
    ("word", "shape"),
    [
        ("TNF-α", "greek"),
        ("PPARγ", "greek"),
        ("GLP-1", "hyphenated"),
        ("HOMA-IR", "hyphenated"),
        ("well-known", None),  # an ordinary hyphenated word: no capital, no digit
        ("HbA1c", "mixed"),
        ("SGLT2", "mixed"),
        ("NAFLD", "uppercase"),
        ("BMI", "uppercase"),
        ("Diabetes", None),
        ("2019", None),  # digits only
    ],
)
def test_word_shapes(word, shape):
    assert keywords.word_shape(word) == shape


def test_whole_word_truth_respects_boundaries_and_ignores_case():
    pattern = keywords.whole_word("IL-6")
    assert pattern.search("levels of IL-6 rose")
    assert pattern.search("an il-6 response")  # the engine lowercases, so truth does too
    assert pattern.search("IL-6-induced damage")  # a hyphen is a boundary a reader sees
    assert not pattern.search("the IL-6R receptor")  # glued to a letter: another term
    assert not pattern.search("pIL-6")


def test_truth_rows_find_every_holder():
    texts = ["GLP-1 agonists", "no term here", "glp-1 again", "GLP-1R only"]
    assert keywords.truth_rows("GLP-1", texts) == {0, 2}


def corpus():
    """Ten texts; each shape has several eligible terms, plus one term that also appears in a question."""
    base = [
        "NAFLD and BMI with GLP-1 and HbA1c and TNF-α and IL-6",
        "NAFLD BMI GLP-1 HbA1c TNF-α IL-6 SGLT2 NASH HOMA-IR PPARγ",
        "NAFLD BMI GLP-1 HbA1c TNF-α IL-6 SGLT2 NASH HOMA-IR PPARγ T2DM ALT NF-κB",
    ]
    return base * 3 + ["unrelated text"]


def test_sample_is_seeded_sorted_eligible_and_never_from_the_questions():
    texts = corpus()
    questions = ["Does GLP-1 lower weight?"]
    one = keywords.draw_sample(texts, questions)
    assert one == keywords.draw_sample(texts, questions)  # same seed, same sample
    assert set(one) == set(keywords.RULE_SHAPES)
    for shape, terms in one.items():
        assert terms == sorted(terms)
        for term in terms:
            assert len(keywords.truth_rows(term, texts)) >= keywords.MIN_CHUNKS
            assert keywords.word_shape(term) == shape
    assert "GLP-1" not in one["hyphenated"]  # it is in a question


def test_case_variants_count_as_one_term():
    texts = ["Non-Alcoholic text"] * 3 + ["Non-alcoholic text"] * 3
    sample = keywords.draw_sample(texts, [])
    assert len([t for t in sample["hyphenated"] if t.lower() == "non-alcoholic"]) == 1


# --- the term check against a fake OR-ing engine -----------------------------------------------------------


class FakeTextIndex:
    """Text search that ORs the query's words (split on non-alphanumerics) and ranks by shared-word count."""

    def __init__(self, docs: dict[str, str]):
        self.docs = docs
        self.documents = SimpleNamespace(search=self._search)

    @staticmethod
    def words(text):
        out, cur = [], []
        for ch in text.lower():
            if ch.isalnum():
                cur.append(ch)
            elif cur:
                out.append("".join(cur))
                cur = []
        if cur:
            out.append("".join(cur))
        return out

    def _search(self, namespace, top_k, score_by):
        query = set(self.words(score_by[0]["query"]))
        scored = [(sum(w in query for w in self.words(t)), i) for i, t in self.docs.items()]
        ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
        return SimpleNamespace(matches=[SimpleNamespace(id=i) for _, i in ranked[:top_k]])


def test_term_row_measures_ranking_not_matching():
    """A split term floods the results with chunks that merely share a piece; the share then drops."""
    docs = {f"t{i}": "GLP-1 trial" for i in range(3)}
    docs.update({f"n{i}": "1 1 1 1 week one dose" for i in range(10)})  # many "1"s, no GLP-1
    ix = FakeTextIndex(docs)
    true_ids = {"t0", "t1", "t2"}
    row = keywords.term_row("GLP-1", "hyphenated", true_ids, keywords.text_search(ix, "GLP-1", 3))
    assert row["R"] == 3 and row["share"] < keywords.TERM_PASS_SHARE


def test_term_row_counts_only_the_top_R_even_when_more_come_back():
    """If a caller asked for every match, a flooded list would still contain the true chunks somewhere."""
    returned = ["n1", "n2", "n3", "t0", "t1", "t2"]  # true chunks ranked below three that merely share a piece
    row = keywords.term_row("GLP-1", "hyphenated", {"t0", "t1", "t2"}, returned)
    assert row["true_in_top_R"] == 0 and row["share"] == 0.0


def test_term_verdict_fails_on_one_term_and_passes_when_all_reach_the_share():
    good = [{"term": f"T{i}", "shape": "uppercase", "share": 1.0} for i in range(20)]
    assert keywords.term_verdict(good)["passed"]
    one_bad = good[:-1] + [{"term": "BAD", "shape": "mixed", "share": 0.89}]
    verdict = keywords.term_verdict(one_bad)
    assert not verdict["passed"] and verdict["failing"] == ["BAD"]
    assert not keywords.term_verdict([])["passed"]  # no rule terms is never a pass


def test_ranking_check_allows_at_most_the_fixed_shortfall():
    gold = [{f"g{q}"} for q in range(85)]
    local = [[f"g{q}"] for q in range(85)]  # BM25 finds all 85
    hosted = [[f"g{q}"] if q < 83 else ["x"] for q in range(85)]
    assert keywords.ranking_check(hosted, local, gold, 25)["passed"]  # 83 = 85 - 2
    hosted = [[f"g{q}"] if q < 82 else ["x"] for q in range(85)]
    assert not keywords.ranking_check(hosted, local, gold, 25)["passed"]


# --- the fallback ----------------------------------------------------------------------------------------------


def test_fallback_splitter_keeps_hyphen_joined_terms_whole_plus_their_parts():
    tokens = keywords.fallback_tokens("GLP-1 agonists; THR-β and English-language papers, HbA1c")
    assert {"glp-1", "glp", "1", "thr-β", "english-language", "english", "language", "hba1c"} <= set(tokens)


def test_fallback_scores_equal_the_sealed_bm25_on_text_without_hyphens():
    """The only difference is the splitter: with no hyphen-joined terms the two must agree exactly."""
    from navigator.answer_key.bm25 import BM25

    texts = {
        "a": "insulin resistance in type 2 diabetes",
        "b": "liver fat and insulin",
        "c": "HbA1c fell after metformin therapy in diabetes",
        "d": "unrelated words entirely",
    }
    ours, sealed = keywords.FallbackBM25(texts), BM25(texts)
    for query in ("insulin diabetes", "HbA1c metformin", "liver"):
        assert ours.scores(query) == sealed.scores(query)
        assert ours.search(query, 3) == [d for d, _ in sealed.search(query, 3)]


def test_fallback_ranks_the_whole_term_above_its_pieces_apart():
    texts = {f"t{i}": "published in English-language journals" for i in range(3)}
    texts.update({f"n{i}": f"English summary {i} and the language of care, language, English" for i in range(6)})
    top = keywords.FallbackBM25(texts).search("English-language", 3)
    assert set(top) == {"t0", "t1", "t2"}


def test_engine_choice_follows_the_fixed_rules():
    ok = {"passed": True, "rule_terms_passing": 20}
    fail17 = {"passed": False, "rule_terms_passing": 17}
    fail19 = {"passed": False, "rule_terms_passing": 19}
    ranking_ok, ranking_bad = {"passed": True}, {"passed": False}
    assert keywords.choose_engine(ok, ranking_ok, fail19, ranking_ok)["engine"] == "pinecone"
    assert keywords.choose_engine(fail17, ranking_ok, ok, ranking_ok)["engine"] == "fallback"
    assert keywords.choose_engine(fail17, ranking_ok, fail19, ranking_ok)["engine"] == "fallback"
    assert keywords.choose_engine(fail17, ranking_ok, fail17, ranking_ok)["engine"] == "pinecone"  # tie
    assert keywords.choose_engine(fail17, ranking_ok, ok, ranking_bad)["engine"] == "pinecone"


def test_sparse_vectors_reproduce_the_fallback_scores_as_a_dot_product():
    texts = {
        "a": "GLP-1 agonists lower HbA1c",
        "b": "HbA1c and glucose in type 2 diabetes",
        "c": "GLP-1 GLP-1 receptor",
        "d": "liver fat",
    }
    engine = keywords.FallbackBM25(texts)
    vocab = keywords.vocabulary(engine)
    assert vocab == sorted(vocab) and len(set(vocab)) == len(vocab)
    number = {w: i for i, w in enumerate(vocab)}
    vectors = keywords.chunk_sparse_vectors(engine, vocab)
    for query in ("GLP-1 HbA1c", "diabetes glucose", "liver"):
        q = keywords.query_sparse(query, number)
        for doc_id, v in vectors.items():
            doc = dict(zip(v["indices"], v["values"], strict=True))
            dot = sum(qv * doc.get(qi, 0.0) for qi, qv in zip(q["indices"], q["values"], strict=True))
            assert dot == pytest.approx(engine.scores(query).get(doc_id, 0.0))
        assert all(v["indices"] == sorted(v["indices"]) for v in vectors.values())


def test_query_with_unknown_words_only_gives_an_empty_vector():
    assert keywords.query_sparse("zzqxvbt", {"glp": 0}) == {"indices": [], "values": []}


def test_lists_agree_allows_ties_to_reorder_and_nothing_else():
    local = {"a": 3.0, "b": 2.0, "c": 2.0, "d": 1.0}
    assert keywords.lists_agree([("a", 3.0), ("c", 2.0)], local, 2)["agree"]  # b and c tie at the cut
    assert keywords.lists_agree([("a", 3.0), ("b", 2.0)], local, 2)["agree"]
    assert not keywords.lists_agree([("a", 3.0), ("d", 1.0)], local, 2)["agree"]  # d is below the cut
    assert not keywords.lists_agree([("b", 2.0), ("c", 2.0)], local, 2)["agree"]  # a, clearly above, missing


def test_a_swap_closer_than_the_engines_precision_is_a_tie_and_a_wider_one_is_not():
    local = {"a": 30.0, "k": 20.0, "near": 19.99, "far": 19.9}  # near: 0.05 % below the cut; far: 0.5 %
    assert keywords.lists_agree([("a", 30.0), ("near", 20.0)], local, 2)["agree"]
    assert not keywords.lists_agree([("a", 30.0), ("far", 20.0)], local, 2)["agree"]
    assert keywords.RELATIVE_TOLERANCE > 0.0013  # above Pinecone's largest measured relative error


def test_the_vocabulary_folder_is_git_ignored():
    import subprocess

    from navigator.retrieval import index

    out = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", "data/retrieval/vocabulary.json"],
        cwd=index.ROOT,
        check=False,  # exit 0 = ignored, 1 = not ignored: the assertion reads it
    )
    assert out.returncode == 0


def test_decision_keeps_pinecone_only_when_both_checks_pass():
    yes, no = {"passed": True}, {"passed": False}
    assert keywords.keyword_decision(yes, yes)["keep_pinecone_word_search"]
    assert keywords.keyword_decision(yes, no)["fill_reserved_keyword_field"]
    assert "term check" in keywords.keyword_decision(no, yes)["reason"]
