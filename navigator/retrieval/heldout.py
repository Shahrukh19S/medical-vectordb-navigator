"""Held-out scoring, retrieval half: the code that will score the 20 held-out questions, proven on the main 85 first.

Why this file exists: every choice in the project (embedding model, keyword engine, reranker, answer depth) was
made on the 85 main questions, so their scores flatter the winners. The 20 held-out questions were never seen
by any choice; scored once, at the very end, they show whether the system still works on questions it was not
tuned on. Their rules were sealed before any main score (`retrieval_seal.held_out_plan`); this file is the code
that applies them.

What it scores (the sealed held-out plan):
- the embedding comparison: the three embedding models by exact search over their stored vectors, and the BM25
  keyword control, through that comparison's own functions imported unchanged (its question handling, depths,
  rows and summaries), after its seal is verified;
- the hosted pipeline, from a LIVE first stage (held-out questions have no frozen lists): the hosted meaning
  search alone (30 deep, so its hit@50 is its hit@30), the merged list with no reranker, and the setup chosen on
  the main questions (read from the main scores record, never written here), after the retrieval seal is
  verified. The chosen reranker scores every question twice, as the seal states; the first pass counts.

What it never does: open a key. The questions are always passed in. This file holds no call that opens a gated
key group, and it never names the file holding the held-out questions (both enforced by tests): the opening is
separate code (`navigator/evaluation/heldout_answers.py` and `python -m navigator.evaluation heldout-open`), which
refuses to run unless this file's hash still equals the one in its pin record.

The rehearsal (`rehearse`) runs everything on the main 85, whose results are already sealed, and passes only on
two checks fixed before it ran:
- check (i), frozen lists: fed the frozen main lists, the code must reproduce the sealed numbers exactly (every
  embedding comparison hit count and MRR, every pipeline setup's hit count and MRR, the judged ids, the bge-m3
  question-vector hash);
- check (ii), live lists: the same 85 searched live; each list must equal its frozen list, or differ only by an
  explained boundary swap (keyword: the live list agrees with the exact local BM25 scores within the stored
  weights' precision; dense: every id that entered or left ranks 21 to 40 in the exact local order), and every
  hit that changed must be on a question whose lists differ that way.
It also checks, by ids only, that each held-out question appears exactly once in the review maps the judged
ids are built from, and records the SHA-256 of every project module it ran, so later code can refuse to run if
any of them changed after the rehearsal.
"""

from __future__ import annotations

# hashlib: hashes of the question vectors and of every module the rehearsal ran
# json: the sealed records this file reads
import json

# sys: the loaded modules, to hash the project files the rehearsal actually ran
import sys

# Callable: the injectable encoder, token counter, reranker factory and live search (tests pass fakes)
from collections.abc import Callable

# pathlib.Path: every path is relative to a project root, so tests can build a small root of their own
from pathlib import Path

# typing.Any: the hosted index handle and the reranker (real objects, or fakes in tests)
from typing import Any

# numpy: the stored chunk vectors and the exact local scores for the dense swap check
import numpy as np

from navigator.answer_key.bm25 import chunk_index, passage
from navigator.answer_key.stages import STEP5, replacement_round
from navigator.embeddings import seal as embedding_seal
from navigator.embeddings.build import framing_words, ids_sha256
from navigator.embeddings.score import QUERY_CARD_LIMIT, summarise
from navigator.embeddings.search import exact_top_k, keyword_top_k
from navigator.records import write_record
from navigator.retrieval import hybrid_pipeline, keywords
from navigator.retrieval import retrieval_seal as seal
from navigator.retrieval.retrieval_score import SCORES_FILE as RETRIEVAL_SCORES_FILE
from navigator.retrieval.retrieval_score import score_rows

ROOT = seal.ROOT
EMBEDDING_SCORES_FILE = "results/embedding_scores_main.json"
SPLIT_RECORD = "results/key_seal_split.json"  # question ids per group only, no question text
REPLACEMENTS_RECORD = "results/key_seal_replacements_1.json"  # which ids replaced which, ids only
REHEARSAL_FILE = "results/scratch/heldout_rehearsal.json"
HOSTED_DENSE = "dense"
HYBRID = "hybrid"
DENSE_SWAP_RANKS = (21, 40)  # an id entering or leaving the 30-deep meaning list must rank here, exactly
DENSE_KEY = "bge-m3"  # the model behind the hosted meaning search
MEDCPT = "medcpt-article"  # the contestant whose query encoder has a 64-token card limit


class HeldOutError(Exception):
    """A sealed input changed, a rule cannot be applied, or a rehearsal check failed."""


# --- 1. Sealed inputs ------------------------------------------------------------------------------------------


def sealed_inputs(root: Path = ROOT) -> dict:
    """Both seals verified, and what the held-out plan needs from them: rules, runs and the chosen setup.

    The chosen setup is read from the main scores record, after proving that record was scored under this very
    retrieval seal, so it can never be typed in by hand.
    """
    try:
        embedding_body = embedding_seal.verify_seal(root)
    except embedding_seal.SealError as error:
        raise HeldOutError(f"embedding seal: {error}") from error
    try:
        retrieval_body = seal.verify_seal(root)
    except seal.SealError as error:
        raise HeldOutError(f"retrieval seal: {error}") from error
    retrieval_seal_hash = json.loads((root / seal.SEAL_FILE).read_text(encoding="utf-8"))["body_sha256"]
    scores = json.loads((root / RETRIEVAL_SCORES_FILE).read_text(encoding="utf-8"))
    if scores["seal_body_sha256"] != retrieval_seal_hash:
        raise HeldOutError("the main pipeline scores were not made under the current retrieval seal")
    chosen = scores["winner"]["winner"]
    if chosen not in seal.CONTESTANTS:
        raise HeldOutError(f"the recorded winner {chosen!r} is not a sealed contestant")
    return {
        "embedding_rules": embedding_body["rules"],
        "embedding_runs": embedding_body["inputs"]["runs"],
        "retrieval_rules": retrieval_body["rules"],
        "chosen": chosen,
        "setups": (HOSTED_DENSE, HYBRID, chosen),
    }


def final_ids(group: str, root: Path = ROOT) -> list[str]:
    """One group's question ids as frozen, read from the split and replacement records (ids only, no questions)."""
    groups = json.loads((root / SPLIT_RECORD).read_text(encoding="utf-8"))["groups"]
    replacements = json.loads((root / REPLACEMENTS_RECORD).read_text(encoding="utf-8"))
    replaced_by = {old: new for new, old in replacements["replaces"].items()}
    return sorted(replaced_by.get(qid, qid) for qid in groups[group])


def map_coverage(ids: list[str], root: Path = ROOT) -> dict:
    """How many review maps hold each id, over the checks the judged ids are built from (ids only)."""
    found = dict.fromkeys(ids, 0)
    for stage in (STEP5, replacement_round(1)):
        entries = json.loads((root / stage.map_file.relative_to(ROOT)).read_text(encoding="utf-8"))
        for entry in entries.values():
            if entry["item"] in found:
                found[entry["item"]] += 1
    return {
        "questions": len(ids),
        "in_exactly_one_check": sum(1 for n in found.values() if n == 1),
        "not_found": sorted(q for q, n in found.items() if n == 0),
        "found_twice_or_more": sorted(q for q, n in found.items() if n > 1),
    }


# --- 2. The embedding comparison -------------------------------------------------------------------------------


def medcpt_scorable(questions: list[dict], count_tokens: Callable[[list[str]], list[int]]) -> dict:
    """Is every question within the MedCPT query encoder's card limit? Counted BEFORE any encoding.

    The comparison's own encoder stops the whole run on an over-long question; the sealed held-out rule instead
    marks that one model "not scored" and scores every other system, so the count comes first.
    """
    limit = QUERY_CARD_LIMIT["medcpt-query"]
    counts = count_tokens([q["question"] for q in questions])
    over = [q["id"] for q, n in zip(questions, counts, strict=True) if n > limit]
    return {"limit": limit, "longest": max(counts), "over_limit": over, "scorable": not over}


def embedding_rankings(
    questions: list[dict],
    chunks: list[dict],
    runs: dict,
    rules: dict,
    encode: Callable,
    load_vectors: Callable[[str], np.ndarray],
    scorable: dict,
) -> tuple[dict[str, list[list[str]] | None], dict]:
    """Each contestant's exact top lists (None for a model marked not scored) and the BM25 control's lists.

    Mirrors the comparison's own scoring loop (its search functions imported unchanged), without its main-only
    record write.
    """
    depth = rules["k"]["max_stored_depth"]
    ids = [c["id"] for c in chunks]
    rankings: dict[str, list[list[str]] | None] = {}
    encoding: dict[str, dict] = {}
    for name, run in runs.items():
        if ids_sha256(chunks) != run["ids_sha256_in_row_order"]:
            raise HeldOutError(f"the chunk order differs from the order {name}'s vectors were built in")
        if name == MEDCPT and not scorable["scorable"]:
            rankings[name] = None
            encoding[name] = {"not_scored": f"questions over {scorable['limit']} tokens: {scorable['over_limit']}"}
            continue
        query_vectors, encoding[name] = encode(name, questions)
        rankings[name] = exact_top_k(load_vectors(run["vector_file"]), ids, query_vectors, depth)
    control = rules["winner"]["control"]
    rankings[control] = keyword_top_k(chunk_index(chunks), [q["question"] for q in questions], depth)
    return rankings, encoding


def rows_for(ranked: list[list[str]], questions: list[dict], judged: dict, pmcid_of: dict, rules: dict) -> dict:
    """Per-question rows for one search, through the comparison's row function (imported unchanged)."""
    return score_rows(
        {q["id"]: top for q, top in zip(questions, ranked, strict=True)}, questions, judged, pmcid_of, rules
    )


# --- 3. The hosted pipeline ------------------------------------------------------------------------------------


def live_lists(
    questions: list[dict], vectors: np.ndarray, first_stage: Callable[[str, np.ndarray], tuple]
) -> dict[str, dict]:
    """Each question's live meaning top 30 and keyword top 25 from the hosted index."""
    lists = {}
    for question, vector in zip(questions, vectors, strict=True):
        dense, keyword, _ = first_stage(question["question"], vector)
        lists[question["id"]] = {"dense": dense, "keyword": keyword}
    return lists


def pipeline_results(
    questions: list[dict],
    lists: dict[str, dict],
    passage_of: dict[str, str],
    setups: tuple[str, ...],
    load_reranker: Callable[[str], Any],
    only: set[str] | None = None,
) -> tuple[dict[str, dict[str, hybrid_pipeline.Result]], dict[str, int]]:
    """The held-out setups over the given lists; a reranked setup is warmed, run twice, and released.

    `only` limits the run to those question ids (the rehearsal re-runs only questions whose live lists differ
    from the frozen ones: the same lists into the same pipeline give the same result, which the repeatability
    count shows). Returns the first pass per setup and question, and per reranked setup the number of questions
    whose second order differed.
    """
    chosen_questions = [q for q in questions if only is None or q["id"] in only]
    results: dict[str, dict[str, hybrid_pipeline.Result]] = {}
    differing: dict[str, int] = {}

    def one_pass(setup: str, rerankers: dict | None) -> dict[str, hybrid_pipeline.Result]:
        return {
            q["id"]: hybrid_pipeline.run(
                setup, lists[q["id"]]["dense"], lists[q["id"]]["keyword"], q["question"], passage_of, rerankers
            )
            for q in chosen_questions
        }

    for setup in setups:
        key = hybrid_pipeline.SETUPS[setup]
        if key is None or not chosen_questions:
            results[setup] = one_pass(setup, None) if key is None else {}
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


def summaries_of(rows_by_name: dict[str, dict | None], rules: dict) -> dict:
    """Each system's summary (hit counts, exact MRR, Wilson interval); a model not scored says so."""
    return {name: ("not scored" if rows is None else summarise(rows, rules)) for name, rows in rows_by_name.items()}


# --- 4. The rehearsal checks -----------------------------------------------------------------------------------


def compare_summaries(produced: dict, sealed: dict) -> list[str]:
    """Check (i): every system's hit count and exact MRR must equal the sealed record's; return the differences."""
    differences = []
    for name, summary in produced.items():
        if name not in sealed:
            differences.append(f"{name}: not in the sealed record")
            continue
        if summary == "not scored":
            differences.append(f"{name}: not scored, but the sealed record scored it")
            continue
        for field in ("primary_hit_count", "mrr", "hit_counts"):
            if summary[field] != sealed[name][field]:
                differences.append(f"{name} {field}: {summary[field]} vs sealed {sealed[name][field]}")
    return differences


def dense_swap_explained(live: list[str], frozen: list[str], exact_order: list[str]) -> dict:
    """Is a meaning-list difference only a boundary swap? Every id that entered or left must rank 21 to 40 exactly."""
    low, high = DENSE_SWAP_RANKS
    rank = {chunk_id: position for position, chunk_id in enumerate(exact_order, start=1)}
    changed = sorted(set(live) ^ set(frozen))
    outside = [c for c in changed if not low <= rank.get(c, high + 1) <= high]
    return {"ids_changed": len(changed), "outside_boundary": outside, "explained": not outside}


def keyword_swap_explained(live: list[str], local_scores: dict[str, float], depth: int) -> dict:
    """Is a keyword-list difference only a near-tie? The live list must agree with the exact local BM25 scores."""
    agreement = keywords.lists_agree([(chunk_id, 0.0) for chunk_id in live], local_scores, depth)
    return {"explained": agreement["agree"], "outside": agreement["outside"], "missing": agreement["missing"]}


def compare_lists(
    live: dict[str, dict],
    frozen: dict[str, dict],
    exact_dense: Callable[[str], list[str]],
    keyword_scores: Callable[[str], dict[str, float]],
    keyword_depth: int,
) -> dict:
    """Check (ii), first half: per question, equal lists or an explained boundary swap; anything else is listed."""
    rows = {}
    for qid in sorted(frozen):
        row = {"dense_equal": live[qid]["dense"] == frozen[qid]["dense"]}
        row["keyword_equal"] = live[qid]["keyword"] == frozen[qid]["keyword"]
        if not row["dense_equal"]:
            row["dense"] = dense_swap_explained(live[qid]["dense"], frozen[qid]["dense"], exact_dense(qid))
        if not row["keyword_equal"]:
            row["keyword"] = keyword_swap_explained(live[qid]["keyword"], keyword_scores(qid), keyword_depth)
        rows[qid] = row
    differing = sorted(q for q, r in rows.items() if not (r["dense_equal"] and r["keyword_equal"]))
    unexplained = sorted(
        q
        for q in differing
        if not rows[q].get("dense", {"explained": True})["explained"]
        or not rows[q].get("keyword", {"explained": True})["explained"]
    )
    return {"questions_differing": differing, "unexplained": unexplained, "per_question": rows}


def compare_hits(live_rows: dict[str, dict], frozen_rows: dict[str, dict], k: int, explained: set[str]) -> dict:
    """Check (ii), second half: every question whose hit at k changed must have explained, differing lists."""
    changed = {}
    for setup, rows in live_rows.items():
        moved = sorted(q for q in rows if rows[q]["hit"][str(k)] != frozen_rows[setup][q]["hit"][str(k)])
        if moved:
            changed[setup] = moved
    untraced = sorted({q for moved in changed.values() for q in moved} - explained)
    return {"hits_changed": changed, "untraced": untraced}


def module_hashes(root: Path = ROOT) -> dict[str, str]:
    """SHA-256 of every project module loaded in this process (what the rehearsal actually ran).

    `root` is where the code lives (the project root), never a test's data folder: the code is hashed in place.
    """
    hashes = {}
    package_dir = (root / "navigator").resolve()
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        resolved = Path(path).resolve()
        if package_dir in resolved.parents and resolved.suffix == ".py":
            hashes[resolved.relative_to(root.resolve()).as_posix()] = embedding_seal.sha256_file(resolved)
    return dict(sorted(hashes.items()))


def refuse_framing(record: dict) -> None:
    """Refuse a record that holds process words (who decided, which stage): records describe behaviour."""
    found = framing_words(json.dumps(record))
    if found:
        raise HeldOutError(f"the rehearsal record holds framing words {found}: not written")


# --- 5. The rehearsal ------------------------------------------------------------------------------------------


def rehearse(
    questions: list[dict],
    chunks: list[dict],
    *,
    encode: Callable,
    count_tokens: Callable[[list[str]], list[int]],
    load_vectors: Callable[[str], np.ndarray],
    first_stage: Callable[[str, np.ndarray], tuple],
    keyword_scores: Callable[[str], dict[str, float]],
    load_reranker: Callable[[str], Any],
    root: Path = ROOT,
) -> dict:
    """Run the held-out scoring on the main questions and apply checks (i) and (ii); return the record.

    Every service and model is injected, so tests run it on synthetic data; the command passes the real ones.
    Raises HeldOutError before any work if a seal or sealed input changed, or if the questions are not main.
    """
    sealed = sealed_inputs(root)
    main_scores = json.loads((root / RETRIEVAL_SCORES_FILE).read_text(encoding="utf-8"))
    embedding_scores = json.loads((root / EMBEDDING_SCORES_FILE).read_text(encoding="utf-8"))
    judged_sealed = json.loads((root / embedding_seal.JUDGED_FILE).read_text(encoding="utf-8"))["questions"]
    if sorted(q["id"] for q in questions) != sorted(judged_sealed):
        raise HeldOutError("the rehearsal runs on exactly the main questions")
    frozen = json.loads((root / seal.RANKINGS_FILE).read_text(encoding="utf-8"))["questions"]
    pmcid_of = {c["id"]: c["pmcid"] for c in chunks}
    passage_of = {c["id"]: passage(c) for c in chunks}

    # Judged ids through the comparison's own function, compared with the sealed list.
    judged, _ = embedding_seal.judged_ids(questions, {c["id"] for c in chunks}, root)
    judged_equal = judged == judged_sealed

    # Embedding comparison, then check (i) on it.
    erules = sealed["embedding_rules"]
    scorable = medcpt_scorable(questions, count_tokens)
    rankings, encoding = embedding_rankings(
        questions, chunks, sealed["embedding_runs"], erules, encode, load_vectors, scorable
    )
    embedding_rows = {
        name: None if ranked is None else rows_for(ranked, questions, judged, pmcid_of, erules)
        for name, ranked in rankings.items()
    }
    embedding_summaries = summaries_of(embedding_rows, erules)
    vector_hashes = {
        name: (
            info.get("question_vectors_sha256"),
            embedding_scores["question_encoding"][name]["question_vectors_sha256"],
        )
        for name, info in encoding.items()
        if "question_vectors_sha256" in info
    }

    # Pipeline through the frozen lists, then check (i) on it.
    rrules = sealed["retrieval_rules"]
    frozen_results, frozen_differing = pipeline_results(questions, frozen, passage_of, sealed["setups"], load_reranker)
    frozen_rows = {
        setup: score_rows({q: r.ranked for q, r in by_q.items()}, questions, judged, pmcid_of, rrules)
        for setup, by_q in frozen_results.items()
    }
    pipeline_summaries = summaries_of(frozen_rows, rrules)
    check_i = {
        "embedding_comparison": compare_summaries(embedding_summaries, embedding_scores["summaries"]),
        "pipeline": compare_summaries(pipeline_summaries, main_scores["summaries"]),
        # the produced numbers themselves, so the record can be re-checked against the sealed ones on its own
        "produced_embedding_summaries": embedding_summaries,
        "produced_pipeline_summaries": pipeline_summaries,
        "judged_ids_equal": judged_equal,
        "dense_question_vectors_equal": DENSE_KEY in vector_hashes
        and vector_hashes[DENSE_KEY][0] == vector_hashes[DENSE_KEY][1],
        "question_vector_hashes": {name: {"produced": p, "sealed": s} for name, (p, s) in vector_hashes.items()},
    }
    check_i["passed"] = (
        not check_i["embedding_comparison"]
        and not check_i["pipeline"]
        and check_i["judged_ids_equal"]
        and check_i["dense_question_vectors_equal"]
    )

    # Check (ii): live lists against the frozen ones, then the hits on the questions that differ.
    dense_vectors, _ = encode(DENSE_KEY, questions)
    live = live_lists(questions, dense_vectors, first_stage)
    ids = [c["id"] for c in chunks]
    dense_run = sealed["embedding_runs"][DENSE_KEY]
    chunk_vectors = load_vectors(dense_run["vector_file"])
    position = {q["id"]: i for i, q in enumerate(questions)}

    depth = min(DENSE_SWAP_RANKS[1] + 10, len(ids))  # deep enough to see past the swap band's far end

    def exact_dense(qid: str) -> list[str]:
        return exact_top_k(chunk_vectors, ids, dense_vectors[position[qid] : position[qid] + 1], depth)[0]

    text_of = {q["id"]: q["question"] for q in questions}
    lists = compare_lists(
        live, frozen, exact_dense, lambda qid: keyword_scores(text_of[qid]), rrules["depths"]["keyword"]
    )
    differing = set(lists["questions_differing"])
    live_results, live_differing = pipeline_results(
        questions, live, passage_of, sealed["setups"], load_reranker, only=differing
    )
    live_rows = {}
    for setup in sealed["setups"]:
        merged = {q: r.ranked for q, r in frozen_results[setup].items()}
        merged.update({q: r.ranked for q, r in live_results[setup].items()})
        live_rows[setup] = score_rows(merged, questions, judged, pmcid_of, rrules)
    explained = differing - set(lists["unexplained"])
    hits = compare_hits(live_rows, frozen_rows, rrules["k"]["value"], explained)
    check_ii = {
        "questions_with_differing_lists": len(differing),
        "unexplained": lists["unexplained"],
        "hits_changed": hits["hits_changed"],
        "untraced_hit_changes": hits["untraced"],
        "live_summaries": summaries_of(live_rows, rrules),
        "per_question_lists": {q: r for q, r in lists["per_question"].items() if q in differing},
    }
    check_ii["passed"] = not lists["unexplained"] and not hits["untraced"]

    heldout_ids = final_ids("heldout", root)
    coverage = map_coverage(heldout_ids, root)
    record = {
        "what": "rehearsal of the held-out scoring code on the main questions, whose results are sealed",
        "questions": len(questions),
        "setups": list(sealed["setups"]),
        "medcpt_query_lengths": scorable,
        "check_frozen_lists": check_i,
        "check_live_lists": check_ii,
        "reranker_second_pass_orders_differing": {"frozen_lists": frozen_differing, "live_lists": live_differing},
        "heldout_ids_in_review_maps": coverage,
        "modules": module_hashes(),
        "passed": check_i["passed"] and check_ii["passed"] and coverage["in_exactly_one_check"] == len(heldout_ids),
    }
    refuse_framing(record)
    return record


def write_rehearsal(record: dict, root: Path = ROOT) -> Path:
    """Write the rehearsal record to the git-ignored scratch folder (replaceable: a rehearsal may be re-run)."""
    path = root / REHEARSAL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    write_record(record, path, True, HeldOutError)
    return path
