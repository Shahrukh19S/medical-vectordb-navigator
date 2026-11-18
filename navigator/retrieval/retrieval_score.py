"""Score every retrieval setup on the 85 main questions, under the retrieval seal, and pick the pipeline.

Nothing here runs without the seal: `run_score` first proves the seal and every file it pins are unchanged
(including this file and the embedding comparison's scoring code it imports), and reads every rule's numbers
FROM the seal, so the rules the score uses are the rules written down before it.

How a score is made, per question and per setup: the frozen first-stage lists (meaning top 30, keyword top
25) go through the one pipeline runner; the setup's WHOLE order is scored (hit at 5 and the descriptive
depths, the reciprocal rank to depth 10, the unjudged share and the article-level hit) by the embedding
comparison's row and summary functions, imported unchanged. Then the winner by the sealed rule, the three
pairwise differences with their intervals, the reranker cut counts, the repeatability check and the time per
question.

The pure functions are tested on made-up lists; `run_score` adds the rerankers (injectable, so its paths are
tested without a GPU) and the files.
"""

from __future__ import annotations

# json: read the seal's inputs; the framing check on the record
import json

# statistics.median: the time per question used as a tie-break
import statistics

# Callable: the reranker factory a caller (or a test) passes in
from collections.abc import Callable

# fractions.Fraction: exact MRR sums, so an exact tie is a real tie
from fractions import Fraction

# pathlib.Path: every path is relative to a project root, so tests can use a small root of their own
from pathlib import Path

# typing.Any: the reranker the factory returns (a real model, or a fake in tests)
from typing import Any

from navigator.answer_key.bm25 import passage
from navigator.embeddings.build import framing_words
from navigator.embeddings.score import question_row, summarise
from navigator.embeddings.seal import gold_of
from navigator.embeddings.significance import bootstrap_delta, discordance, mcnemar_exact
from navigator.records import write_once
from navigator.retrieval import hybrid_pipeline
from navigator.retrieval.retrieval_seal import RANKINGS_FILE, ROOT, SEAL_FILE, SealError, verify_seal

SCORES_FILE = "results/retrieval_scores_main.json"


def hits(rows: dict[str, dict], k: int) -> dict[str, bool]:
    """Question id -> found among the k handed on, for one setup."""
    return {qid: row["hit"][str(k)] for qid, row in rows.items()}


def mrr_sum(rows: dict[str, dict]) -> Fraction:
    """The exact sum of reciprocal ranks (the mean times n: comparing sums over the same questions is the same)."""
    return sum((row["reciprocal_rank"] for row in rows.values()), Fraction(0))


def pick_winner(rows_by_setup: dict[str, dict], seconds: dict[str, float], rules: dict) -> dict:
    """Apply the sealed winner rule over the contestants; return the winner and every step that decided it."""
    k = rules["k"]["value"]
    contestants = rules["winner"]["contestants"]
    count = {name: sum(hits(rows_by_setup[name], k).values()) for name in contestants}
    best = max(count.values())
    tied = [name for name in contestants if count[name] == best]
    steps = [f"hit@{k} counts {', '.join(f'{n} {count[n]}' for n in contestants)}: highest {best}"]
    if len(tied) > 1:
        mrr = {name: mrr_sum(rows_by_setup[name]) for name in tied}
        top = max(mrr.values())
        tied = [name for name in tied if mrr[name] == top]
        steps.append(f"tied on hit@{k}; MRR highest for {', '.join(tied)}")
    if len(tied) > 1:
        fastest = min(seconds[name] for name in tied)
        tied = [name for name in tied if seconds[name] == fastest]
        steps.append(f"tied on MRR; lowest median seconds per question for {', '.join(tied)}")
    if len(tied) > 1:
        steps.append(f"still tied; the earlier in the contestant order: {tied[0]}")
    return {"winner": tied[0], "steps": steps}


def pair_statistics(rows_by_setup: dict[str, dict], rules: dict) -> dict:
    """For each sealed pair: the discordant counts, exact McNemar p and the bootstrap difference (second - first)."""
    k = rules["k"]["value"]
    stats = rules["statistics"]["difference"]
    result = {}
    for first, second in rules["statistics"]["pairs"]:
        a, b = hits(rows_by_setup[first], k), hits(rows_by_setup[second], k)
        only_first, only_second = discordance(a, b)
        delta = bootstrap_delta(
            {q: float(v) for q, v in a.items()},
            {q: float(v) for q, v in b.items()},
            resamples=stats["resamples"],
            seed=stats["seed"],
        )
        result[f"{first} vs {second}"] = {
            "order": f"{second} minus {first}",
            "only_first": only_first,
            "only_second": only_second,
            "mcnemar_p": round(mcnemar_exact(only_first, only_second), 6),
            **{key: round(value, 4) for key, value in delta.items()},
        }
    return result


def score_rows(
    ranked_by_question: dict[str, list[str]], questions: list[dict], judged: dict, pmcid_of: dict, rules: dict
) -> dict[str, dict]:
    """One setup's per-question rows, through the embedding comparison's row function (imported unchanged)."""
    rows = {}
    for question in questions:
        gold = gold_of(question)
        articles = {pmcid_of[g] for g in gold}
        rows[question["id"]] = question_row(
            ranked_by_question[question["id"]], gold, set(judged[question["id"]]), articles, pmcid_of, rules
        )
    return rows


def run_setups(
    questions: list[dict],
    frozen: dict,
    passage_of: dict[str, str],
    load_reranker: Callable[[str], Any],
) -> tuple[dict[str, dict[str, hybrid_pipeline.Result]], dict[str, int]]:
    """Every setup over every question; each reranker loaded alone, warmed, run twice, released.

    Returns the first pass's results per setup and question, and per reranked setup the number of questions
    whose second-pass order differed from the first.
    """
    results: dict[str, dict[str, hybrid_pipeline.Result]] = {}
    differing: dict[str, int] = {}

    def one_pass(setup: str, rerankers: dict | None) -> dict[str, hybrid_pipeline.Result]:
        return {
            q["id"]: hybrid_pipeline.run(
                setup,
                frozen[q["id"]]["dense"],
                frozen[q["id"]]["keyword"],
                q["question"],
                passage_of,
                rerankers,
            )
            for q in questions
        }

    for setup, key in hybrid_pipeline.SETUPS.items():
        if key is None:
            results[setup] = one_pass(setup, None)
            continue
        reranker = load_reranker(key)
        try:
            reranker.warm()
            first = one_pass(setup, {key: reranker})
            second = one_pass(setup, {key: reranker})
        finally:
            reranker.close()
        results[setup] = first
        differing[setup] = sum(1 for qid in first if first[qid].ranked != second[qid].ranked)
    return results, differing


def run_score(
    questions: list[dict], chunks: list[dict], load_reranker: Callable[[str], Any], root: Path = ROOT
) -> dict:
    """Score every setup under the seal and write the scores record once; return the record."""
    body = verify_seal(root)  # first: nothing is read or run unless the seal and its files are intact
    path = root / SCORES_FILE
    if path.exists():
        raise SealError(f"{path.name} already exists: the main score is written once")
    rules = body["rules"]
    judged = json.loads((root / "results/key_judged_ids.json").read_text(encoding="utf-8"))["questions"]
    if sorted(judged) != sorted(q["id"] for q in questions):
        raise SealError("the questions given are not the sealed main questions")
    frozen = json.loads((root / RANKINGS_FILE).read_text(encoding="utf-8"))["questions"]
    pmcid_of = {c["id"]: c["pmcid"] for c in chunks}
    passage_of = {c["id"]: passage(c) for c in chunks}

    results, differing = run_setups(questions, frozen, passage_of, load_reranker)
    rows_by_setup = {
        setup: score_rows({qid: r.ranked for qid, r in by_q.items()}, questions, judged, pmcid_of, rules)
        for setup, by_q in results.items()
    }
    seconds = {setup: statistics.median(r.seconds for r in by_q.values()) for setup, by_q in results.items()}
    cuts = {setup: sum(r.passages_cut for r in by_q.values()) for setup, by_q in results.items() if setup in differing}
    record = {
        "what": "main-key scores for every retrieval setup under the retrieval seal; held-out confirmation later",
        "seal_body_sha256": json.loads((root / SEAL_FILE).read_text(encoding="utf-8"))["body_sha256"],
        "summaries": {setup: summarise(rows, rules) for setup, rows in rows_by_setup.items()},
        "winner": pick_winner(rows_by_setup, seconds, rules),
        "pairs": pair_statistics(rows_by_setup, rules),
        "median_seconds_per_question": {setup: round(s, 6) for setup, s in seconds.items()},
        "reranker_cut_pairs": cuts,
        "repeatability_questions_with_a_different_second_order": differing,
        "per_question": {
            setup: {
                qid: {
                    **row,
                    "reciprocal_rank": f"{row['reciprocal_rank']}",
                    "unjudged_share": f"{row['unjudged_share']}",
                    "passages_cut": results[setup][qid].passages_cut,
                    "seconds": round(results[setup][qid].seconds, 6),
                }
                for qid, row in rows.items()
            }
            for setup, rows in rows_by_setup.items()
        },
    }
    found = framing_words(json.dumps(record))
    if found:
        raise SealError(f"the scores record holds framing words {sorted(set(found))}: not written")
    write_once(record, path, SealError)
    return record
