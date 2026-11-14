"""Score every search on the 85 main questions, under the seal, and pick the winner by the sealed rule.

Nothing here runs without the seal: `run_score` first proves the seal and every file it pins (inputs,
vectors, this very file) are unchanged, and reads every rule's numbers FROM the seal, so the rules the score
used are the rules that were written down before it.

Per question and per search, the record keeps the rank of every gold chunk in the top 50, the top-50 ids,
hit at 5 / 10 / k / 50, the reciprocal rank at 10, the unjudged share and the article-level hit. Per search:
the counts, an exact MRR (a fraction, so ties are exact), the Wilson interval, the mean unjudged share. Then
the primary difference with its bootstrap interval, the McNemar p-values, the trigger, the winner and the
winner's Pinecone cost line.

The pure functions (no GPU, no files) are tested on made-up data; `run_score` adds the GPU question encoding
and the files.
"""

# hashlib: a SHA-256 of the question vectors' bytes (they are never written, so the hash identifies them)
import hashlib

# json: read the judged ids and the seal; the framing check on the record
import json

# math: the square root in the trigger's half-width
import math

# fractions.Fraction: exact MRR, so an exact tie is a real tie, not float rounding
from fractions import Fraction

# pathlib.Path: every path is relative to a project root, so tests can use a small root of their own
from pathlib import Path

# numpy: the vector files and the question vectors
import numpy as np

from navigator.answer_key.bm25 import chunk_index
from navigator.chunks.models import QUERY_SIDE
from navigator.embeddings import CONTESTANTS
from navigator.embeddings.build import framing_words, ids_sha256
from navigator.embeddings.encoders import Encoder, query_input, token_counts
from navigator.embeddings.seal import ROOT, SealError, gold_of, verify_seal
from navigator.embeddings.search import exact_top_k, keyword_top_k
from navigator.embeddings.significance import bootstrap_delta, discordance, mcnemar_exact, wilson_interval
from navigator.embeddings.weights import snapshot_folder, verify
from navigator.records import write_once

SCORES_FILE = "results/embedding_scores_main.json"
QUERY_CARD_LIMIT = {spec.key: spec.card_limit for spec in QUERY_SIDE}  # medcpt-query: 64


def first_gold_rank(ranked: list[str], gold: set[str]) -> int | None:
    """1-based rank of the first gold chunk in `ranked`, or None when there is none."""
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in gold:
            return position
    return None


def question_row(
    ranked: list[str], gold: set[str], judged: set[str], gold_articles: set[str], pmcid_of: dict, rules: dict
) -> dict:
    """One question's results for one search (`ranked` = its top ids, deepest stored depth)."""
    k = rules["k"]["value"]
    depths = sorted({*rules["metrics"]["descriptive"]["hit_at"], k})
    first = first_gold_rank(ranked, gold)
    mrr_depth = rules["metrics"]["descriptive"]["mrr_depth"]
    top_k = ranked[:k]
    return {
        "hit": {str(d): first is not None and first <= d for d in depths},
        "first_gold_rank": first,
        "gold_ranks": {g: (ranked.index(g) + 1 if g in ranked else None) for g in sorted(gold)},
        "reciprocal_rank": Fraction(1, first) if first is not None and first <= mrr_depth else Fraction(0),
        "unjudged_share": Fraction(sum(1 for c in top_k if c not in judged), len(top_k)) if top_k else Fraction(0),
        "article_hit": any(pmcid_of[c] in gold_articles for c in top_k),
        "top_ids": ranked,
    }


def summarise(rows: dict[str, dict], rules: dict) -> dict:
    """Counts, exact MRR, Wilson interval and mean unjudged share over every question of one search."""
    n = len(rows)
    k = str(rules["k"]["value"])
    hits = {d: sum(1 for r in rows.values() if r["hit"][d]) for d in next(iter(rows.values()))["hit"]}
    mrr = sum((r["reciprocal_rank"] for r in rows.values()), Fraction(0)) / n
    unjudged = sum((r["unjudged_share"] for r in rows.values()), Fraction(0)) / n
    low, high = wilson_interval(hits[k], n)
    return {
        "questions": n,
        "hit_counts": hits,
        "hit_rates": {d: round(c / n, 4) for d, c in hits.items()},
        "primary_hit_count": hits[k],
        "primary_wilson_95": [round(low, 4), round(high, 4)],
        "mrr": f"{mrr.numerator}/{mrr.denominator}",
        "mrr_value": round(float(mrr), 4),
        "mean_unjudged_share": round(float(unjudged), 4),
        "article_hit_count": sum(1 for r in rows.values() if r["article_hit"]),
    }


def trigger_half_width(only_first: int, only_second: int, n: int) -> float:
    """The frozen trigger's half-width: 1.96 x sqrt(((b + c) / n - ((b - c) / n) squared) / n)."""
    b, c = only_first, only_second
    return 1.96 * math.sqrt(((b + c) / n - ((b - c) / n) ** 2) / n)


def primary_hits(rows: dict[str, dict], k: int) -> dict[str, bool]:
    """Question id -> found at the primary depth, for one search."""
    return {qid: row["hit"][str(k)] for qid, row in rows.items()}


def pick_winner(rows_by_search: dict[str, dict], seconds: dict[str, float], rules: dict) -> dict:
    """Apply the sealed winner rule; return the winner and every step that decided it, in order."""
    k = rules["k"]["value"]
    first, second = rules["winner"]["primary_pair"]
    challenger = rules["winner"]["challenger"]
    alpha = rules["statistics"]["significance"]["alpha"]

    def count(name: str) -> int:
        return sum(primary_hits(rows_by_search[name], k).values())

    def mrr(name: str) -> Fraction:
        return sum((r["reciprocal_rank"] for r in rows_by_search[name].values()), Fraction(0))

    steps = []
    if count(first) != count(second):
        winner = first if count(first) > count(second) else second
        steps.append(f"hit@{k} count {count(first)} vs {count(second)}: {winner} higher")
    elif mrr(first) != mrr(second):
        winner = first if mrr(first) > mrr(second) else second
        steps.append(f"hit@{k} tied at {count(first)}; MRR higher for {winner}")
    else:
        winner = min((first, second), key=lambda name: seconds[name])
        steps.append(f"hit@{k} and MRR tied; lower embedding time: {winner}")
    only_winner, only_challenger = discordance(
        primary_hits(rows_by_search[winner], k), primary_hits(rows_by_search[challenger], k)
    )
    p = mcnemar_exact(only_winner, only_challenger)
    replaces = count(challenger) > count(winner) and p < alpha
    steps.append(
        f"{challenger}: hit@{k} count {count(challenger)} vs {count(winner)}, McNemar p {p:.4f}: "
        + ("higher and significant, it replaces the winner" if replaces else "does not replace the winner")
    )
    return {"winner": challenger if replaces else winner, "steps": steps}


def comparisons(rows_by_search: dict[str, dict], rules: dict) -> dict:
    """The primary difference with its bootstrap interval, the McNemar p-values, and the trigger."""
    k = rules["k"]["value"]
    first, second = rules["winner"]["primary_pair"]
    stats = rules["statistics"]["difference"]
    a, b = primary_hits(rows_by_search[first], k), primary_hits(rows_by_search[second], k)
    delta = bootstrap_delta(
        {q: float(v) for q, v in a.items()},
        {q: float(v) for q, v in b.items()},
        resamples=stats["resamples"],
        seed=stats["seed"],
    )
    only_first, only_second = discordance(a, b)
    width = trigger_half_width(only_first, only_second, rules["trigger"]["n"])
    pairs = {}
    for name, rows in rows_by_search.items():
        if name == first:
            continue
        x, y = discordance(a, primary_hits(rows, k))
        pairs[f"{first} vs {name}"] = {"only_first": x, "only_second": y, "mcnemar_p": round(mcnemar_exact(x, y), 6)}
    return {
        "primary_difference": {"order": stats["order"], **{key: round(v, 4) for key, v in delta.items()}},
        "primary_discordant": {"only_first": only_first, "only_second": only_second},
        "primary_mcnemar_p": round(mcnemar_exact(only_first, only_second), 6),
        "pairwise": pairs,
        "trigger": {
            "half_width": round(width, 4),
            "threshold": rules["trigger"]["threshold"],
            "fired": width > rules["trigger"]["threshold"],
        },
    }


def check_query_lengths(key: str, tokenizer, texts: list[str]) -> int:
    """Refuse a question longer than the query encoder's card limit (MedCPT: 64); return the longest count."""
    counts = token_counts(tokenizer, texts)
    limit = QUERY_CARD_LIMIT.get(key)
    if limit is not None and max(counts) > limit:
        raise SealError(f"a question is {max(counts)} tokens for {key}, over its card limit of {limit}")
    return max(counts)


def encode_questions(contestant: str, questions: list[dict]) -> tuple[np.ndarray, dict]:
    """The question vectors for one contestant (GPU when present), and facts that identify how they were made."""
    key = CONTESTANTS[contestant][1]
    pin = verify(snapshot_folder(key), key)
    encoder = Encoder(key)
    try:
        texts = [query_input(key, q["question"]) for q in questions]
        longest = check_query_lengths(key, encoder.tokenizer, texts)
        vectors = encoder.encode(texts, 16)
    finally:
        encoder.close()
    return vectors, {
        "query_encoder": key,
        "weight_sha256": pin.sha256,
        "longest_question_tokens": longest,
        "question_vectors_sha256": hashlib.sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest(),
    }


def run_score(questions: list[dict], chunks: list[dict], root: Path = ROOT, encode=encode_questions) -> dict:
    """Score every search under the seal and write the scores record once; return the record.

    `encode` is injectable so the refusal paths can be tested without a GPU.
    """
    body = verify_seal(root)  # first: nothing is read or encoded unless the seal and its files are intact
    path = root / SCORES_FILE
    if path.exists():
        raise SealError(f"{path.name} already exists: the main score is written once")
    rules = body["rules"]
    judged = json.loads((root / body["judged_ids"]["file"]).read_text(encoding="utf-8"))["questions"]
    if sorted(judged) != sorted(q["id"] for q in questions):
        raise SealError("the questions given are not the sealed main questions")
    depth = rules["k"]["max_stored_depth"]
    ids = [c["id"] for c in chunks]
    pmcid_of = {c["id"]: c["pmcid"] for c in chunks}
    rankings, encoding = {}, {}
    for name, run in body["inputs"]["runs"].items():
        if ids_sha256(chunks) != run["ids_sha256_in_row_order"]:
            raise SealError(f"the chunk order differs from the order {name}'s vectors were built in")
        vectors = np.load(root / run["vector_file"])
        query_vectors, encoding[name] = encode(name, questions)
        rankings[name] = exact_top_k(vectors, ids, query_vectors, depth)
    rankings[rules["winner"]["control"]] = keyword_top_k(chunk_index(chunks), [q["question"] for q in questions], depth)
    rows_by_search = {}
    for name, ranked in rankings.items():
        rows_by_search[name] = {}
        for question, top in zip(questions, ranked, strict=True):
            gold = gold_of(question)
            articles = {pmcid_of[g] for g in gold}
            rows_by_search[name][question["id"]] = question_row(
                top, gold, set(judged[question["id"]]), articles, pmcid_of, rules
            )
    seconds = body["tie_break_embedding_seconds"]
    winner = pick_winner(rows_by_search, seconds, rules)
    dims = str(body["inputs"]["runs"][winner["winner"]]["dimensions"])
    if dims not in body["feasibility"]["per_dimensions"]:
        raise SealError(f"the sealed cost table has no row for {dims} dimensions")
    record = {
        "what": "main-key scores for every search under the seal; selected on main, held-out confirmation later",
        "seal_body_sha256": json.loads((root / "results/embedding_seal.json").read_text(encoding="utf-8"))[
            "body_sha256"
        ],
        "question_encoding": encoding,
        "summaries": {name: summarise(rows, rules) for name, rows in rows_by_search.items()},
        "comparisons": comparisons(rows_by_search, rules),
        "winner": {**winner, "cost_line": body["feasibility"]["per_dimensions"][dims]},
        "per_question": {
            name: {
                qid: {
                    **row,
                    "reciprocal_rank": f"{row['reciprocal_rank']}",
                    "unjudged_share": f"{row['unjudged_share']}",
                }
                for qid, row in rows.items()
            }
            for name, rows in rows_by_search.items()
        },
    }
    found = framing_words(json.dumps(record))
    if found:
        raise SealError(f"the scores record holds framing words {sorted(set(found))}: not written")
    write_once(record, path, SealError)
    return record
