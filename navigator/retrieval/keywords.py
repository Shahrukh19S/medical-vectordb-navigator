"""The keyword side: is Pinecone's own word search good enough, or do we fill the reserved keyword field?

Two checks decide, both fixed before any of them ran:

1. Term check. Medical text is full of terms that a word splitter can break (GLP-1, HbA1c, TNF-α, NAFLD). For
   each sampled term, R = how many chunks really hold it (a local whole-word scan); the score is how many of
   those R Pinecone places in its top R for a plain text search of the term. Ranking is measured, not mere
   matching: Pinecone ORs a query's words, so "glp" OR "1" would match nearly everything and "found" would
   prove nothing. Every one of the 20 rule terms must reach 0.9.
2. Ranking check. On the main questions, Pinecone's keyword search at depth 25 must find a correct passage for
   no more than 2 fewer questions than the local BM25 the embedding comparison used.

Terms are drawn from the corpus, never from the questions: a sampled term that appears in any main question
is skipped, so the check that chooses the engine cannot be tuned to the questions it is later scored on.

Doses are not checked: a dose is written with a space ("100 mg"), and no bag-of-words engine (Pinecone's or
ours) can rank the phrase above chunks that hold "100" and "mg" apart, so the result could not change which
engine is kept. Passages about doses are the meaning search's to find.
"""

from __future__ import annotations

# collections: word counts per chunk and the fallback's postings lists
import collections

# math.log: the fallback's word weight (idf), the sealed BM25's formula
import math

# random: the seeded term sample
import random

# re: the term shapes and the whole-word truth scan
import re

# typing.Any: the Pinecone index object (tests pass a fake)
from typing import Any

from navigator import retrieval as cfg
from navigator.answer_key.bm25 import K1, B, tokenize  # imported, never edited (the file is sealed)

# The fixed settings of both checks.
SEED = 20261117
TERMS_PER_SHAPE = 5
MIN_CHUNKS = 3  # a term must be in at least this many chunks, so one miss cannot decide alone
TERM_PASS_SHARE = 0.9
RANKING_MAX_SHORTFALL = 2

# Shapes in the pass rule (a word gets the first shape it fits, in the order word_shape checks them).
RULE_SHAPES = ("greek", "hyphenated", "mixed", "uppercase")

GREEK = "Ͱ-Ͽ"
LETTER_OR_DIGIT = f"A-Za-z0-9{GREEK}"
# A "word" for sampling: a run without spaces and the punctuation that surrounds terms in prose.
WORD = re.compile(r"[^\s()\[\]{},;:\"'“”‘’]+")


def word_shape(word: str) -> str | None:
    """The shape of one word, or None for an ordinary word.

    - greek: holds a Greek letter and a Latin letter (TNF-α, PPARγ)
    - hyphenated: letters or digits joined by hyphens, with a capital or a digit (GLP-1, HOMA-IR, IL-6)
    - mixed: letters and digits, no hyphen (HbA1c, SGLT2, T2DM)
    - uppercase: 3 to 8 capital letters (NAFLD, BMI, NASH)
    """
    w = word.strip(".")
    if not w or len(w) > 25:
        return None
    if re.search(f"[{GREEK}]", w) and re.search("[A-Za-z]", w):
        return "greek"
    if "-" in w and re.fullmatch(f"[{LETTER_OR_DIGIT}]+(?:-[{LETTER_OR_DIGIT}]+)+", w) and re.search("[A-Z0-9]", w):
        return "hyphenated"
    if re.fullmatch("[A-Za-z0-9]+", w) and re.search("[0-9]", w) and re.search("[A-Za-z]", w):
        return "mixed"
    if re.fullmatch("[A-Z]{3,8}", w):
        return "uppercase"
    return None


def whole_word(term: str) -> re.Pattern:
    """The term as a whole word, case-insensitive (Pinecone lowercases everything).

    Not glued to a letter or digit on either side: IL-6 inside IL-6R does not count; "IL-6-induced" does,
    because a hyphen is a boundary a reader sees.
    """
    return re.compile(f"(?<![{LETTER_OR_DIGIT}]){re.escape(term)}(?![{LETTER_OR_DIGIT}])", re.IGNORECASE)


def holders_by_shape(texts: list[str]) -> dict[str, dict[str, set[int]]]:
    """For every shape, each term seen in the texts and the rows of the chunks that hold it."""
    found: dict[str, dict[str, set[int]]] = {s: {} for s in RULE_SHAPES}
    for row, text in enumerate(texts):
        for match in WORD.finditer(text):
            shape = word_shape(match.group())
            if shape:
                found[shape].setdefault(match.group().strip("."), set()).add(row)
    return found


def in_questions(term: str, questions: list[str]) -> bool:
    """Whether the term appears as a whole word in any question (such a term is never sampled)."""
    pattern = whole_word(term)
    return any(pattern.search(q) for q in questions)


def draw_sample(texts: list[str], questions: list[str], seed: int = SEED) -> dict[str, list[str]]:
    """The seeded sample: TERMS_PER_SHAPE eligible terms per shape, sorted within a shape.

    Eligible = in at least MIN_CHUNKS chunks by the whole-word truth scan (not merely by the word split, which
    can differ for case variants) and in no question. Candidates are sorted before drawing so the sample
    depends only on the seed and the corpus, never on dictionary order.
    """
    rng = random.Random(seed)
    found = holders_by_shape(texts)
    sample = {}
    for shape in RULE_SHAPES:
        candidates = sorted(t for t, rows in found[shape].items() if len(rows) >= MIN_CHUNKS)
        rng.shuffle(candidates)
        chosen: list[str] = []
        seen_lower: set[str] = set()
        for term in candidates:
            if len(chosen) == TERMS_PER_SHAPE:
                break
            if term.lower() in seen_lower or in_questions(term, questions):
                continue  # case variants are one term to a lowercasing engine; question terms are excluded
            if len(truth_rows(term, texts)) < MIN_CHUNKS:
                continue
            chosen.append(term)
            seen_lower.add(term.lower())
        sample[shape] = sorted(chosen)
    return sample


def truth_rows(term: str, texts: list[str]) -> set[int]:
    """The rows of every chunk that holds the term as a whole word: the R the check is measured against."""
    pattern = whole_word(term)
    return {row for row, text in enumerate(texts) if pattern.search(text)}


def text_search(ix: Any, query: str, top_k: int) -> list[str]:
    """Pinecone's keyword (BM25) search over the passage field; ids only (no fields returned, no egress)."""
    response = ix.documents.search(
        namespace=cfg.NAMESPACE,
        top_k=top_k,
        score_by=[{"type": "text", "fields": [cfg.TEXT_FIELD], "query": query}],
    )
    return [match.id for match in response.matches]


def term_row(term: str, shape: str, true_ids: set[str], returned: list[str]) -> dict:
    """One term's result: R, how many of the R are in the top R, and the share."""
    r = len(true_ids)
    in_top = len(true_ids & set(returned[:r]))
    return {"term": term, "shape": shape, "R": r, "true_in_top_R": in_top, "share": round(in_top / r, 4) if r else None}


def term_verdict(rows: list[dict]) -> dict:
    """The term check's verdict: every rule term at TERM_PASS_SHARE or more (a term of another shape is ignored)."""
    rule = [r for r in rows if r["shape"] in RULE_SHAPES]
    failing = [r["term"] for r in rule if r["share"] is None or r["share"] < TERM_PASS_SHARE]
    return {
        "rule_terms": len(rule),
        "rule_terms_passing": len(rule) - len(failing),
        "failing": failing,
        "passed": bool(rule) and not failing,
    }


def ranking_check(
    hosted: list[list[str]], local: list[list[str]], gold: list[set[str]], depth: int, engine: str = "pinecone"
) -> dict:
    """A keyword engine vs the sealed BM25 on the same questions: hits at `depth` and the shortfall rule.

    `engine` only names the hits in the record ("pinecone" or "fallback"), so a record says whose they are.
    """
    hosted_hits = sum(bool(set(h[:depth]) & g) for h, g in zip(hosted, gold, strict=True))
    local_hits = sum(bool(set(lo[:depth]) & g) for lo, g in zip(local, gold, strict=True))
    return {
        "depth": depth,
        "questions": len(gold),
        f"{engine}_hits": hosted_hits,
        "bm25_hits": local_hits,
        "max_shortfall": RANKING_MAX_SHORTFALL,
        "passed": hosted_hits >= local_hits - RANKING_MAX_SHORTFALL,
    }


def keyword_decision(terms: dict, ranking: dict) -> dict:
    """Keep Pinecone's word search only if both checks pass; otherwise the reserved field is filled."""
    keep = terms["passed"] and ranking["passed"]
    return {
        "keep_pinecone_word_search": keep,
        "fill_reserved_keyword_field": not keep,
        "reason": "both checks passed"
        if keep
        else "a check failed: "
        + ", ".join(name for name, check in (("term check", terms), ("ranking check", ranking)) if not check["passed"]),
    }


# --- The fallback: our own keyword weights -------------------------------------------------------------------
#
# Used only when Pinecone's word search fails a check. Scoring is the sealed BM25's exactly (same idf, k1, b,
# each distinct query word counted once, zero scores dropped, ties by chunk id); only the word splitting
# differs: a term joined by hyphens is ALSO kept whole ("GLP-1" gives "glp-1", "glp" and "1"), so a chunk that
# holds the real term outranks chunks that hold its pieces apart. Because BM25 is a sum of per-word weights,
# each chunk's weights can be stored as a sparse vector, and a query with weight 1 on each distinct word then
# scores every chunk by its exact BM25 score (a dot product).

# A run of letters or digits joined by hyphens, not glued to further letters, digits or hyphens.
HYPHEN_JOINED = re.compile(
    f"(?<![{LETTER_OR_DIGIT}-])[{LETTER_OR_DIGIT}]+(?:-[{LETTER_OR_DIGIT}]+)+(?![{LETTER_OR_DIGIT}-])"
)


def fallback_tokens(text: str) -> list[str]:
    """The sealed BM25's words, plus every hyphen-joined term kept whole (lowercased)."""
    return tokenize(text) + [m.group().lower() for m in HYPHEN_JOINED.finditer(text)]


class FallbackBM25:
    """BM25 with the fallback splitter; the same formula and settings as the sealed answer_key.bm25.BM25."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.k1, self.b = K1, B
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
        for doc_id, text in texts.items():
            counts = collections.Counter(fallback_tokens(text))
            self.lengths[doc_id] = sum(counts.values())
            for word, tf in counts.items():
                self.postings[word].append((doc_id, tf))
        self.n = len(texts)
        self.average = sum(self.lengths.values()) / self.n if self.n else 0.0

    def idf(self, word: str) -> float:
        df = len(self.postings.get(word, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def weight(self, word: str, doc_id: str, tf: int) -> float:
        """One word's BM25 contribution to one chunk: the value stored in that chunk's sparse vector."""
        norm = self.k1 * (1 - self.b + self.b * self.lengths[doc_id] / self.average)
        return self.idf(word) * tf * (self.k1 + 1) / (tf + norm)

    def scores(self, query: str) -> dict[str, float]:
        totals: dict[str, float] = {}
        for word in set(fallback_tokens(query)):
            for doc_id, tf in self.postings.get(word, ()):
                totals[doc_id] = totals.get(doc_id, 0.0) + self.weight(word, doc_id, tf)
        return {doc_id: score for doc_id, score in totals.items() if score > 0}

    def search(self, query: str, k: int) -> list[str]:
        """The `k` best chunk ids, highest score first, equal scores ordered by chunk id."""
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return [doc_id for doc_id, _ in ranked[:k]]


def choose_engine(pinecone_terms: dict, pinecone_ranking: dict, fallback_terms: dict, fallback_ranking: dict) -> dict:
    """Which keyword engine is kept, by the rules fixed before either was checked.

    - Pinecone passes both checks: Pinecone (the fallback is never needed).
    - Otherwise the fallback must pass the ranking floor; if it also passes the term check, the fallback.
    - If both fail the term check: the engine passing more of the rule terms; a tie keeps Pinecone (no fill).
    - A fallback that fails the ranking floor is never kept.
    """
    if pinecone_terms["passed"] and pinecone_ranking["passed"]:
        engine, why = "pinecone", "Pinecone passed both checks"
    elif not fallback_ranking["passed"]:
        engine, why = "pinecone", "the fallback failed the ranking floor"
    elif fallback_terms["passed"]:
        engine, why = "fallback", "the fallback passed both checks"
    elif fallback_terms["rule_terms_passing"] > pinecone_terms["rule_terms_passing"]:
        engine, why = "fallback", "both failed the term check; the fallback passed more terms"
    else:
        engine, why = (
            "pinecone",
            "both failed the term check; the fallback did not pass more terms (tie keeps Pinecone)",
        )
    return {"engine": engine, "fill_reserved_keyword_field": engine == "fallback", "reason": why}


# --- Filling the reserved field ----------------------------------------------------------------------------------
#
# Pinecone stores a sparse vector as two lists: word numbers and their weights. The vocabulary gives every word
# a fixed number (its position in sorted order), so the same chunks always produce the same numbers; the query
# side looks its words up in the same vocabulary, or the two sides would never match.

# Two scores closer than this (relative) are a tie: Pinecone stores sparse weights at reduced precision, and its
# scores differed from the exact BM25 by at most 0.13 percent (median 0.024) over 2,125 measured results, so it
# cannot order chunks closer than that. The tolerance is the engine's measured precision, not a fit to results.
RELATIVE_TOLERANCE = 0.002


def vocabulary(engine: FallbackBM25) -> list[str]:
    """Every word the fallback indexed, sorted: a word's position is its number in the sparse vectors."""
    return sorted(engine.postings)


def chunk_sparse_vectors(engine: FallbackBM25, vocab: list[str]) -> dict[str, dict]:
    """Each chunk's sparse vector: the numbers of its words and their BM25 weights, numbers ascending."""
    number = {word: i for i, word in enumerate(vocab)}
    per_chunk: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    for word, postings in engine.postings.items():
        for doc_id, tf in postings:
            per_chunk[doc_id].append((number[word], engine.weight(word, doc_id, tf)))
    vectors = {}
    for doc_id, pairs in per_chunk.items():
        pairs.sort()
        vectors[doc_id] = {"indices": [i for i, _ in pairs], "values": [float(v) for _, v in pairs]}
    return vectors


def query_sparse(query: str, number: dict[str, int]) -> dict:
    """A question's sparse vector: weight 1 on each distinct word the vocabulary knows (unknown words score 0).

    With weight 1 per word, the dot product with a chunk's vector is exactly that chunk's BM25 score.
    """
    indices = sorted({number[w] for w in set(fallback_tokens(query)) if w in number})
    return {"indices": indices, "values": [1.0] * len(indices)}


def sparse_search(ix: Any, sparse: dict, top_k: int, filter: dict | None = None) -> list[tuple[str, float]]:
    """Pinecone's search over the filled field: (id, score) best first. An empty query returns nothing.

    `filter` restricts the documents searched; with none, no `filter` argument is sent (the call is unchanged).
    """
    if not sparse["indices"]:
        return []
    extra = {} if filter is None else {"filter": filter}
    response = ix.documents.search(
        namespace=cfg.NAMESPACE,
        top_k=top_k,
        score_by=[{"type": "sparse_vector", "field": cfg.SPARSE_FIELD, "sparse_values": sparse}],
        **extra,
    )
    return [(match.id, float(match.score)) for match in response.matches]


def lists_agree(hosted: list[tuple[str, float]], local_scores: dict[str, float], top_k: int) -> dict:
    """Does the hosted list equal the local top_k, allowing only ties (within RELATIVE_TOLERANCE) to reorder?

    Every hosted id must score, locally, at least the local k-th score less the tolerance, and every local id
    scoring clearly above the k-th score (more than the tolerance) must be in the hosted list.
    """
    ranked = sorted(local_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    if not ranked:
        return {"agree": not hosted, "outside": [i for i, _ in hosted], "missing": []}
    kth = ranked[-1][1]
    hosted_ids = {i for i, _ in hosted}
    outside = [i for i, _ in hosted if local_scores.get(i, 0.0) < kth * (1 - RELATIVE_TOLERANCE)]
    missing = [i for i, s in ranked if s > kth * (1 + RELATIVE_TOLERANCE) and i not in hosted_ids]
    return {"agree": len(hosted) == len(ranked) and not outside and not missing, "outside": outside, "missing": missing}
