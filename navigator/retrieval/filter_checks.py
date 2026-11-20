"""The live checks of the filters: nothing leaks, a reader's own filter keeps the answer, an empty match stays empty.

`filters.py` says what a filter means. This module proves, on the live index, that the hosted search obeys it.
Four checks, each with its rule written here in code before any live call:

0. Identity control: a few main questions through an EMPTY filter must give exactly the final five that the sealed
   scores recorded. It proves the optional `filter` argument added to the search functions changed nothing.
1. Leak check: seeded filter combinations (one field and several, with a journal and year ranges), each asked a few
   seeded main questions. Every id in the meaning list, the keyword list and the final five must belong to an
   article the filter allows. Pass means zero leaks. A control makes a zero believable: the same detector run over
   UNFILTERED lists must find violations for narrow filters, otherwise the detector is blind and the run stops.
2. Own-filter sanity: each main question is asked with the filter of its own gold article (its topic, study type
   and year). The result is compared with the sealed unfiltered result. Every question found without the filter
   and lost with it is listed, with where it was lost. This check reports; it never decides a pass.
3. Empty matches: planted combinations that no article satisfies must return no ids and no passages, and must not
   fetch anything (never an unfiltered fallback).

The truth the checks compare against does not come from the index: article metadata from the manifest, and which
article a chunk belongs to from the frozen chunks file. An index whose stored metadata were wrong would therefore
be caught, not trusted.
"""

from __future__ import annotations

# collections.Counter: how many articles each journal has (to pick the most common and the single-article ones)
import collections

# hashlib: the module's own SHA-256 goes into the record, so the rules it ran under are identifiable
import hashlib

# json: the chunks file, the sealed scores record and the written record
import json

# random: seeded sampling of questions (a string seed makes each combination's draw independent of the others)
import random

# time: how long the live run took
import time

# dataclass: a case is a named, frozen filter
from dataclasses import dataclass

# pathlib.Path: where the chunks file and the sealed scores live (a test can point at its own)
from pathlib import Path

# typing.Any: the hosted index handle (the real client, or a fake in tests)
from typing import Any

from navigator import retrieval as cfg
from navigator.embeddings.seal import gold_of
from navigator.retrieval import citations, filters, hybrid_pipeline, index

SEED = 20261119  # fixed here, before any live call; a string "SEED:label" seeds each draw
RECORD_FILE = "results/retrieval_filters.json"
CHUNKS_FILE = index.CHUNKS_FILE
SCORES_FILE = "results/retrieval_scores_main.json"

QUESTIONS_PER_COMBINATION = 5
IDENTITY_QUESTIONS = 5
PLANTED_EMPTY = 6
NARROW_SHARE = 0.5  # a filter matching at most this share of the articles is "narrow" (the control must fire)

DIABETES = "type-2-diabetes"
RCT = "randomized-controlled-trial"
REVIEW = "review"
META = "meta-analysis-or-systematic-review"


@dataclass(frozen=True)
class Case:
    """One named filter combination."""

    name: str
    flt: filters.Filter


@dataclass(frozen=True)
class Truth:
    """What the checks compare against: the manifest articles and the chunk-to-article map (never the index)."""

    articles: dict[str, dict]  # pmcid -> manifest article
    chunk_article: dict[str, str]  # chunk id -> pmcid


def load_truth(root: Path = index.ROOT) -> Truth:
    """Manifest articles by pmcid and every chunk's article, read from the frozen local files."""
    articles = {a["pmcid"]: a for a in filters.load_articles(filters.MANIFEST_FILE)}
    chunk_article = {}
    with (root / CHUNKS_FILE).open(encoding="utf-8") as handle:
        for line in handle:
            chunk = json.loads(line)
            chunk_article[chunk["id"]] = chunk["pmcid"]
    return Truth(articles, chunk_article)


def match_count(flt: filters.Filter, truth: Truth) -> int:
    """How many manifest articles satisfy the filter (local truth)."""
    return sum(filters.matches(flt, a) for a in truth.articles.values())


# --- the cases (fixed by rule, derived from the manifest so no value can be mistyped) ---------------------------------


def leak_cases(vocab: filters.Vocabulary, truth: Truth) -> list[Case]:
    """The twenty filter combinations of the leak check: 13 on one field, 7 on several."""
    per_journal = collections.Counter(a["journal"] for a in truth.articles.values())
    ranked = sorted(per_journal, key=lambda j: (-per_journal[j], j))
    top, second = ranked[0], ranked[1]
    single = min(j for j, n in per_journal.items() if n == 1)
    fatty = next(t for t in vocab.topics if t != DIABETES)

    def case(name: str, **choice) -> Case:
        return Case(name, filters.build(vocab, **choice))

    cases = [case(f"topic {t}", topics=[t]) for t in vocab.topics]
    cases += [case(f"study type {s}", study_types=[s]) for s in vocab.study_types]
    cases += [
        case("years up to 2012", year_max=2012),
        case("years 2013 to 2019", year_min=2013, year_max=2019),
        case("years 2020 or later", year_min=2020),
        case("journal most common", journals=[top]),
        case("journal with one article", journals=[single]),
        case("two journals", journals=[top, second]),
        case("diabetes and trials", topics=[DIABETES], study_types=[RCT]),
        case("fatty liver and reviews", topics=[fatty], study_types=[REVIEW]),
        case("trials from 2020", study_types=[RCT], year_min=2020),
        case("reviews up to 2019", study_types=[REVIEW], year_max=2019),
        case("most common journal from 2020", journals=[top], year_min=2020),
        case(
            "diabetes meta-analyses 2015 to 2022", topics=[DIABETES], study_types=[META], year_min=2015, year_max=2022
        ),
        case(
            "fatty liver trials or meta-analyses 2013 to 2019",
            topics=[fatty],
            study_types=[RCT, META],
            year_min=2013,
            year_max=2019,
        ),
    ]
    return cases


def planted_empty_cases(vocab: filters.Vocabulary, truth: Truth) -> list[Case]:
    """Combinations no article satisfies: a journal with ONE article, plus a study type that article does not have."""
    per_journal = collections.Counter(a["journal"] for a in truth.articles.values())
    cases = []
    for journal in sorted(j for j, n in per_journal.items() if n == 1)[:PLANTED_EMPTY]:
        article = next(a for a in truth.articles.values() if a["journal"] == journal)
        others = [s for s in vocab.study_types if s != article["bucket"]]
        other = others[len(cases) % len(others)]  # rotate, so the planted cases do not all use one study type
        cases.append(Case(f"empty {len(cases) + 1}", filters.build(vocab, journals=[journal], study_types=[other])))
    return cases


def own_filter(vocab: filters.Vocabulary, article: dict) -> filters.Filter:
    """The filter of a question's own gold article: its sampled topic, its study type, exactly its year."""
    year = int(article["year"])
    return filters.build(
        vocab, topics=[article["topic"]], study_types=[article["bucket"]], year_min=year, year_max=year
    )


def seeded_ids(question_ids: list[str], label: str, count: int) -> list[str]:
    """`count` question ids drawn with a seed that depends on the label only (the same draw on every run)."""
    return random.Random(f"{SEED}:{label}").sample(sorted(question_ids), count)


# --- the detector -----------------------------------------------------------------------------------------------------


def violations(ids: list[str], flt: filters.Filter, truth: Truth) -> list[str]:
    """Ids whose article the filter does not allow. An id the local files do not know counts as a violation."""
    bad = []
    for chunk_id in ids:
        pmcid = truth.chunk_article.get(chunk_id)
        if pmcid is None or not filters.matches(flt, truth.articles[pmcid]):
            bad.append(chunk_id)
    return bad


class Recorder:
    """A first stage that applies a filter and remembers the two lists it returned (cited_search hides them)."""

    def __init__(self, flt: filters.Filter) -> None:
        self.flt = flt
        self.dense: list[str] = []
        self.keyword: list[str] = []

    def __call__(self, ix: Any, question: str, vector, number: dict[str, int]):
        dense, keyword, steps = filters.filtered_first_stage(ix, question, vector, number, self.flt)
        self.dense, self.keyword = dense, keyword
        return dense, keyword, steps


@dataclass
class Live:
    """Everything a live query needs, so the same objects serve every check (and a test can supply fakes)."""

    ix: Any
    encode: Any  # question text -> its vector (all vectors were made once beforehand)
    number: dict[str, int]
    reranker: Any  # a loaded reranker; cited_search gets it behind a no-op release
    setup: str
    truth: Truth


def ask(live: Live, question: str, flt: filters.Filter) -> dict:
    """One filtered query through the shared live path; the two lists, the final five and the stage names."""
    recorder = Recorder(flt)
    result = citations.cited_search(
        question,
        live.setup,
        live.ix,
        live.encode,
        live.number,
        lambda key: citations.Resident(live.reranker),
        first_stage=recorder,
    )
    return {
        "dense": recorder.dense,
        "keyword": recorder.keyword,
        "final": [cite.chunk_id for cite, _ in result.passages],
        "stages": [step.name for step in result.steps],
        "seconds": round(result.seconds, 3),
    }


# --- the four checks --------------------------------------------------------------------------------------------------


def check_identity(live: Live, questions: list[dict], sealed: dict) -> dict:
    """Check 0: an empty filter reproduces the sealed final five on the seeded questions."""
    rows = []
    for question in questions:
        got = ask(live, question["question"], filters.Filter())["final"]
        want = sealed[question["id"]]["top_ids"][: cfg.ANSWER_K]
        rows.append({"id": question["id"], "same": got == want, "got": got, "want": want})
    return {"questions": len(rows), "all_same": all(r["same"] for r in rows), "rows": rows}


def check_leaks(live: Live, cases: list[Case], questions: list[dict]) -> dict:
    """Check 1 and its control: zero violations in filtered lists; violations found in unfiltered ones when narrow."""
    by_id = {q["id"]: q for q in questions}
    rows, controls = [], []
    for case in cases:
        share = match_count(case.flt, live.truth) / len(live.truth.articles)
        for number, qid in enumerate(seeded_ids(list(by_id), case.name, QUESTIONS_PER_COMBINATION)):
            question = by_id[qid]["question"]
            got = ask(live, question, case.flt)
            bad = {
                "dense": violations(got["dense"], case.flt, live.truth),
                "keyword": violations(got["keyword"], case.flt, live.truth),
                "final": violations(got["final"], case.flt, live.truth),
            }
            rows.append(
                {
                    "case": case.name,
                    "id": qid,
                    "counts": {"dense": len(got["dense"]), "keyword": len(got["keyword"]), "final": len(got["final"])},
                    "violations": {k: len(v) for k, v in bad.items()},
                    "violating_ids": sorted({i for v in bad.values() for i in v}),
                }
            )
            if number == 0:  # the control: the same detector over this question's UNFILTERED lists
                vector = live.encode(question)
                dense, keyword, _ = hybrid_pipeline.first_stage(live.ix, question, vector, live.number)
                controls.append(
                    {
                        "case": case.name,
                        "share_of_articles": round(share, 4),
                        "narrow": share <= NARROW_SHARE,
                        "unfiltered_violations": len(
                            violations(list(dict.fromkeys(dense + keyword)), case.flt, live.truth)
                        ),
                    }
                )
    leaks = sum(sum(r["violations"].values()) for r in rows)
    narrow = [c for c in controls if c["narrow"]]
    blind = [c["case"] for c in narrow if c["unfiltered_violations"] == 0]
    return {
        "combinations": len(cases),
        "queries": len(rows),
        "leaks": leaks,
        "passed": leaks == 0 and not blind,
        "control_blind_cases": blind,
        "controls": controls,
        "rows": rows,
    }


def check_own_filter(live: Live, questions: list[dict], sealed: dict, vocab: filters.Vocabulary) -> dict:
    """Check 2: every main question with its own article's filter, against the sealed unfiltered result."""
    kept, gained, lost = [], [], []
    rows = []
    for question in questions:
        article = live.truth.articles[question["pmcid"]]
        flt = own_filter(vocab, article)
        got = ask(live, question["question"], flt)
        gold = gold_of(question)
        sealed_top = sealed[question["id"]]["top_ids"][:5]
        was_hit = bool(gold & set(sealed_top))
        is_hit = bool(gold & set(got["final"]))
        row = {
            "id": question["id"],
            "matching_articles": match_count(flt, live.truth),
            "counts": {"dense": len(got["dense"]), "keyword": len(got["keyword"]), "final": len(got["final"])},
            "sealed_hit": was_hit,
            "filtered_hit": is_hit,
        }
        if was_hit and not is_hit:
            found_before = gold & set(sealed_top)
            only_elsewhere = all(live.truth.chunk_article[g] != question["pmcid"] for g in found_before)
            retrieved = bool(gold & (set(got["dense"]) | set(got["keyword"])))
            row["loss"] = {
                "by_design": only_elsewhere,  # the only gold it found was in another article the filter excludes
                "gold_in_filtered_lists": retrieved,
                "where": "ranked below the final five" if retrieved else "not returned by either filtered search",
            }
            lost.append(question["id"])
        elif is_hit and not was_hit:
            gained.append(question["id"])
        else:
            kept.append(question["id"])
        rows.append(row)
    return {
        "questions": len(rows),
        "sealed_hits": sum(r["sealed_hit"] for r in rows),
        "filtered_hits": sum(r["filtered_hit"] for r in rows),
        "unchanged": len(kept),
        "gained": gained,
        "lost": lost,
        "lost_not_by_design": [r["id"] for r in rows if "loss" in r and not r["loss"]["by_design"]],
        "rows": rows,
    }


def check_empty(live: Live, cases: list[Case], questions: list[dict]) -> dict:
    """Check 3: planted combinations that match no article return no ids, no passages and no fetch."""
    ids = sorted(q["id"] for q in questions)
    by_id = {q["id"]: q for q in questions}
    rows = []
    for number, case in enumerate(cases):
        got = ask(live, by_id[ids[number]]["question"], case.flt)
        rows.append(
            {
                "case": case.name,
                "matching_articles": match_count(case.flt, live.truth),
                "ids": len(got["dense"]) + len(got["keyword"]) + len(got["final"]),
                "fetched": "fetch" in got["stages"],
            }
        )
    return {
        "combinations": len(rows),
        "passed": all(r["matching_articles"] == 0 and r["ids"] == 0 and not r["fetched"] for r in rows),
        "rows": rows,
    }


# --- the offline preview and the record -------------------------------------------------------------------------------


def sealed_hits(scores: dict, questions: list[dict]) -> tuple[str, dict, int]:
    """The chosen setup, its per-question rows, and its hit-at-five count RE-DERIVED from the rows' final ids."""
    setup = scores["winner"]["winner"]
    rows = scores["per_question"][setup]
    count = sum(bool(gold_of(q) & set(rows[q["id"]]["top_ids"][:5])) for q in questions)
    return setup, rows, count


def preview(questions: list[dict], scores: dict, truth: Truth) -> dict:
    """Everything that can be said before a live call: the cases, their local match counts, the draws, 83 of 85."""
    vocab = filters.vocabulary(list(truth.articles.values()))
    leak, planted = leak_cases(vocab, truth), planted_empty_cases(vocab, truth)
    ids = [q["id"] for q in questions]
    setup, _, hits = sealed_hits(scores, questions)
    return {
        "seed": SEED,
        "setup": setup,
        "sealed_hit_at_five_rederived": hits,
        "questions": len(questions),
        "leak_cases": [
            {
                "name": c.name,
                "filter": filters.to_pinecone(c.flt),
                "articles": match_count(c.flt, truth),
                "narrow": match_count(c.flt, truth) / len(truth.articles) <= NARROW_SHARE,
                "questions": seeded_ids(ids, c.name, QUESTIONS_PER_COMBINATION),
            }
            for c in leak
        ],
        "planted_empty": [
            {"name": c.name, "filter": filters.to_pinecone(c.flt), "articles": match_count(c.flt, truth)}
            for c in planted
        ],
        "identity_questions": seeded_ids(ids, "identity", IDENTITY_QUESTIONS),
    }


def rules() -> dict:
    """The rules the run is judged by, with the module's own hash (so the record names the code it ran under)."""
    return {
        "seed": SEED,
        "questions_per_combination": QUESTIONS_PER_COMBINATION,
        "identity_questions": IDENTITY_QUESTIONS,
        "planted_empty": PLANTED_EMPTY,
        "narrow_share": NARROW_SHARE,
        "pass_identity": "an empty filter returns the sealed final five on every seeded question",
        "pass_leaks": "zero ids outside the filter in the meaning list, the keyword list and the final five",
        "pass_leak_control": "unfiltered lists show at least one violation for every narrow filter, else the detector is blind",
        "report_own_filter": "every question found without its own filter and lost with it is listed with where it was lost",
        "pass_empty": "a filter that no article satisfies returns no ids, no passages and fetches nothing",
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def run_all(live: Live, questions: list[dict], sealed: dict, vocab: filters.Vocabulary) -> dict:
    """Run the four checks in order and build the record (written by the caller, once)."""
    started = time.perf_counter()
    ids = [q["id"] for q in questions]
    by_id = {q["id"]: q for q in questions}
    identity = check_identity(live, [by_id[i] for i in seeded_ids(ids, "identity", IDENTITY_QUESTIONS)], sealed)
    leaks = check_leaks(live, leak_cases(vocab, live.truth), questions)
    own = check_own_filter(live, questions, sealed, vocab)
    empty = check_empty(live, planted_empty_cases(vocab, live.truth), questions)
    return {
        "what": "live checks of the filters: identity with no filter, leaks, each question's own filter, empty matches",
        "setup": live.setup,
        "rules": rules(),
        "identity": identity,
        "leaks": leaks,
        "own_filter": own,
        "empty": empty,
        "passed": identity["all_same"] and leaks["passed"] and empty["passed"],
        "seconds": round(time.perf_counter() - started, 1),
    }
