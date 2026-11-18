"""The retrieval seal: every rule for choosing the retrieval pipeline, fixed before any pipeline is scored.

Why a seal (the same reasoning as the embedding comparison's seal in `navigator/embeddings/seal.py`): once
scores exist, every choice still open (which setups may win, the depth, the tie-breaks, which statistic
counts) could drift toward the result someone hoped for. So all of them are written first, in a record
written once, and the score command refuses to run unless the seal is intact and every file it names is
byte-for-byte what it was when the seal was written. That includes the scoring code, so the rules and the
code that applies them are fixed together.

What the seal pins:
- the rules, in plain words beside the numbers the score code reads (`rules()`);
- the input records by SHA-256: the frozen first-stage lists of the main questions (that one record already
  carries the keyword engine, its vocabulary hash, the keyword parity tolerance and result, and the
  question-vector hash, so pinning it pins them all), the index build record, the keyword fill record, the
  main key, the judged ids, and the chunks file the rerankers read their passages from;
- the two reranker weight files (size and SHA-256, also re-checked every time a reranker loads);
- the scoring code by SHA-256;
- the earlier embedding seal's body hash: the score code imports that comparison's row and summary
  functions, so verifying this seal also proves the six files that seal pins are unchanged.

It also states the plan for the held-out questions (which systems, metrics and depths), fixed before any main
score. The held-out scoring code is written later and fingerprinted in its own record just before the
held-out set is opened, so the rules here cannot be shaped by any score.

`--preview` writes the seal to the git-ignored `results/scratch/` (replaceable), to be read before the real,
permanent write. Nothing is scored, searched or loaded on the GPU here: the seal reads records and files only.
"""

from __future__ import annotations

# json: read the records the seal checks
import json

# pathlib.Path: every path is relative to a project root, so tests can build a small root of their own
from pathlib import Path

import navigator
from navigator import retrieval as cfg
from navigator.answer_key import CHUNKS_FINGERPRINT
from navigator.embeddings.build import framing_words
from navigator.embeddings.seal import SEAL_FILE as EMBEDDING_SEAL_FILE
from navigator.embeddings.seal import body_hash, sha256_file
from navigator.embeddings.significance import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
from navigator.records import write_once, write_record
from navigator.retrieval.hybrid_pipeline import SETUPS
from navigator.retrieval.rerankers import PINNED

ROOT = navigator.PROJECT_ROOT

# Which setups may be chosen, and which are scored only as a reference point.
CONTESTANTS = ("hybrid", "hybrid+minilm-cross", "hybrid+medcpt-cross")  # no reranker, then each reranker
REFERENCES = ("dense", "keyword")  # each search alone: shows what the merge and the rerankers add, never chosen

# The pairs that get an interval for their difference (second minus first): is reranking worth it at all,
# and which reranker is better.
PAIRS = (
    ("hybrid", "hybrid+minilm-cross"),
    ("hybrid", "hybrid+medcpt-cross"),
    ("hybrid+minilm-cross", "hybrid+medcpt-cross"),
)

# Descriptive depths: hit counts below the answer depth k, where a setup's list is that deep. A list shorter
# than a depth (the keyword list is 25 deep) reports its own full depth there.
DESCRIPTIVE_DEPTHS = (10, 25, 30, 50)
MRR_DEPTH = 10
ALPHA = 0.05  # the exact McNemar test's significance level, as in the embedding comparison

# The files the seal pins, relative to the project root.
RANKINGS_FILE = "results/retrieval_rankings_main.json"
INPUT_RECORDS = (
    RANKINGS_FILE,
    "results/retrieval_index.json",
    "results/retrieval_terms_fallback.json",
    "results/key_main.json",
    "results/key_judged_ids.json",
)
CHUNKS_FILE = "data/chunks/chunks.jsonl"
SCORING_CODE = (
    "navigator/retrieval/__init__.py",
    "navigator/retrieval/fusion_rrf.py",
    "navigator/retrieval/hybrid_pipeline.py",
    "navigator/retrieval/rerankers.py",
    "navigator/retrieval/retrieval_score.py",
    "navigator/retrieval/retrieval_seal.py",
)
SEAL_FILE = "results/retrieval_seal.json"
PREVIEW_DIR = "results/scratch"


class SealError(Exception):
    """The seal cannot be written, or a file it pins no longer matches it."""


def rules() -> dict:
    """The rules for choosing the pipeline, in plain words beside the numbers the score code reads.

    The keys `k`, `metrics.descriptive.hit_at` and `metrics.descriptive.mrr_depth` have the shape the imported
    row and summary functions read.
    """
    k = cfg.ANSWER_K
    return {
        "k": {
            "value": k,
            "evidence": (
                "the number of passages the answer model reads, taken from the earlier retrieval pipeline's "
                "setting (read at source before this seal); every setup hands on exactly this many"
            ),
        },
        "setups": {
            "all": list(SETUPS),
            "contestants": list(CONTESTANTS),
            "references": list(REFERENCES),
            "how": {
                "dense": f"the meaning search's top {cfg.DENSE_DEPTH} alone",
                "keyword": f"the keyword search's top {cfg.KEYWORD_DEPTH} alone",
                "hybrid": (
                    f"both lists merged by reciprocal rank fusion (constant {cfg.RRF_K}) into the top "
                    f"{cfg.FUSED_DEPTH}, no reranker"
                ),
                "hybrid+minilm-cross": f"the merged {cfg.FUSED_DEPTH} re-scored by the MiniLM L6 v2 cross-encoder",
                "hybrid+medcpt-cross": f"the merged {cfg.FUSED_DEPTH} re-scored by the MedCPT cross-encoder",
            },
            "first_stage": (
                "the meaning and keyword lists come from the frozen record of the main questions, so no score "
                "depends on a live service"
            ),
        },
        "depths": {
            "dense": cfg.DENSE_DEPTH,
            "keyword": cfg.KEYWORD_DEPTH,
            "fused": cfg.FUSED_DEPTH,
            "rrf_k": cfg.RRF_K,
        },
        "metrics": {
            "primary": f"hit@{k}: a question counts as found when any of its gold chunks is among the {k} handed on",
            "gold": "the main gold chunk plus every confirmed extra gold chunk, as frozen in the main key",
            "descriptive": {
                "hit_at": list(DESCRIPTIVE_DEPTHS),
                "mrr_depth": MRR_DEPTH,
                "mrr": f"mean over questions of 1 / rank of the first gold chunk in the whole order, 0 below {MRR_DEPTH}",
                "unjudged_share": (
                    f"per question, the share of the {k} handed on that no reviewer was shown for that question "
                    "(key_judged_ids.json); reported as the mean over questions"
                ),
                "article_hit": (
                    f"a question counts when any of the {k} comes from an article holding one of its gold chunks; "
                    "generous by design, descriptive only"
                ),
                "short_lists": "a list shorter than a depth reports its full length there (keyword: 25)",
            },
            "exact_ties": "hit counts are whole numbers and MRR is an exact fraction, so a tie is never rounding",
        },
        "rerankers": {
            "input": "the pair [question, passage], the passage being exactly the text the index holds",
            "precision": "float32",
            "max_length": 512,
            "truncation": "only the passage is ever cut, never the question; cut pairs are counted and reported",
            "too_long_question": "a question too long to leave room for a passage stops the score: never skipped",
            "one_at_a_time": "one reranker on the GPU at a time, released before the next loads",
            "repeatability": (
                "each reranker scores every question twice; the two orders are compared and the number of "
                "questions whose order differs is reported; the first pass counts"
            ),
        },
        "winner": {
            "contestants": list(CONTESTANTS),
            "steps": [
                f"the highest hit@{k} count wins, significant or not; its Wilson interval is reported beside it",
                f"on an exact tie: the higher MRR@{MRR_DEPTH}",
                (
                    "on a further tie: the lower median seconds per question for the merge and rerank stages, "
                    "measured in the same run, after each reranker's warm-up call"
                ),
                "on a still further tie: the earlier setup in the contestant order above (fewer moving parts first)",
                "a reference setup is never chosen",
            ],
        },
        "statistics": {
            "per_setup": f"95% Wilson score interval around hit@{k}",
            "pairs": [list(pair) for pair in PAIRS],
            "difference": {
                "method": "seeded paired bootstrap, 95% percentile interval",
                "order": "second minus first, per pair",
                "resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "values": f"per-question hit at {k}, 1 or 0, over the same question ids",
            },
            "significance": {"test": "exact McNemar on the discordant questions, two-sided", "alpha": ALPHA},
            "use": "descriptive only: the winner rule above decides, these show how sure the difference is",
        },
        "latency": (
            "the merge and rerank seconds per question are measured here; the live first-stage search time is "
            "measured separately by the query command"
        ),
        "held_out": held_out_plan(),
    }


def held_out_plan() -> dict:
    """What the 20 held-out questions will be scored on, fixed now, before any main score."""
    return {
        "questions": 20,
        "opening": (
            "opened once, by name with a reason, after every retrieval and answer choice is fixed; the scoring "
            "code is rehearsed on the main questions first and its SHA-256 written in a record just before "
            "the opening, which the reason names"
        ),
        "systems": {
            "embedding_comparison": (
                "the three embedding models by exact search and the BM25 keyword search, through the earlier "
                "comparison's own functions imported unchanged (its question handling, depths and scoring)"
            ),
            "hosted_dense": f"the hosted meaning search, top {cfg.DENSE_DEPTH}",
            "hybrid": "the merged list with no reranker, from a live first stage",
            "chosen_pipeline": "the setup chosen on the main questions under this seal, from a live first stage",
        },
        "metrics": (
            "for the embedding comparison, its own primary depth and descriptive depths; for the hosted and "
            f"pipeline setups, hit@{cfg.ANSWER_K} plus the descriptive depths above, MRR@{MRR_DEPTH} and the "
            "unjudged share; a list 30 deep reports its hit@50 as its hit@30"
        ),
        "judged_ids": (
            "the held-out questions' judged ids built by the same function that built the main questions' list "
            "(navigator/embeddings/seal.py judged_ids), imported unchanged, after the opening"
        ),
        "statistics": "95% Wilson interval per system; n = 20, so a sanity check, not a second selection",
        "failures": (
            "a question over the MedCPT query encoder's 64-token limit makes that model 'not scored' while every "
            "other system is scored; any other failure: a bug fix only, one re-run under a second recorded "
            "opening whose reason names the failure, disclosed; a second failure ends the held-out check"
        ),
    }


def check_rankings(rankings: dict, main_ids: list[str]) -> None:
    """Refuse a frozen-lists record that does not match the settings and questions this seal states."""
    depths = rankings["depths"]
    if depths != {"dense": cfg.DENSE_DEPTH, "keyword": cfg.KEYWORD_DEPTH}:
        raise SealError(f"the frozen lists are {depths} deep, not the sealed depths")
    if sorted(rankings["questions"]) != sorted(main_ids):
        raise SealError("the frozen lists do not cover exactly the main questions")
    if rankings["keyword_parity"]["disagreements"]:
        raise SealError("the frozen lists record shows keyword parity disagreements")
    for qid, lists in rankings["questions"].items():
        if len(lists["dense"]) != cfg.DENSE_DEPTH or len(lists["keyword"]) != cfg.KEYWORD_DEPTH:
            raise SealError(f"question {qid}: a frozen list is not at its sealed depth")


def collect_inputs(root: Path) -> dict:
    """The SHA-256 of every input file and the facts the seal checks before pinning them."""
    main = json.loads((root / "results/key_main.json").read_text(encoding="utf-8"))
    main_ids = [q["id"] for q in main["questions"]]
    rankings = json.loads((root / RANKINGS_FILE).read_text(encoding="utf-8"))
    check_rankings(rankings, main_ids)
    judged = json.loads((root / "results/key_judged_ids.json").read_text(encoding="utf-8"))
    if sorted(judged["questions"]) != sorted(main_ids):
        raise SealError("the judged ids do not cover exactly the main questions")
    if judged["chunks_fingerprint"] != CHUNKS_FINGERPRINT:
        raise SealError("the judged ids were built from other chunks")
    return {
        "records": {name: sha256_file(root / name) for name in INPUT_RECORDS},
        "chunks": {"fingerprint": CHUNKS_FINGERPRINT, "file": CHUNKS_FILE, "sha256": sha256_file(root / CHUNKS_FILE)},
        "first_stage": {
            "keyword_engine": rankings["keyword_engine"],
            "vocabulary_sha256": rankings["vocabulary_sha256"],
            "keyword_parity_relative_tolerance": rankings["keyword_parity"]["relative_tolerance"],
            "question_vectors_sha256": rankings["question_vectors_sha256"],
        },
        "rerankers": {key: {"file": pin.file, "size": pin.size, "sha256": pin.sha256} for key, pin in PINNED.items()},
    }


def embedding_seal_check(root: Path) -> dict:
    """The earlier embedding seal's body hash, after proving it and the six scoring files it pins are unchanged.

    Only the source files are re-hashed here (not the git-ignored vector files that seal also pins): the
    retrieval score imports that comparison's code, never its vectors.
    """
    seal = json.loads((root / EMBEDDING_SEAL_FILE).read_text(encoding="utf-8"))
    if body_hash(seal["body"]) != seal["body_sha256"]:
        raise SealError("the embedding seal's body does not match its own hash")
    changed = [name for name, digest in seal["body"]["scoring_code"].items() if sha256_file(root / name) != digest]
    if changed:
        raise SealError(f"files pinned by the embedding seal changed: {', '.join(changed)}")
    return {"file": EMBEDDING_SEAL_FILE, "body_sha256": seal["body_sha256"]}


def seal_body(root: Path) -> dict:
    """Everything the seal fixes: rules, inputs, the scoring code's hashes and the embedding seal it relies on."""
    if not 0 < cfg.ANSWER_K <= cfg.FUSED_DEPTH:
        raise SealError(f"k = {cfg.ANSWER_K} must be between 1 and the merged depth {cfg.FUSED_DEPTH}")
    if set(CONTESTANTS) | set(REFERENCES) != set(SETUPS) or set(CONTESTANTS) & set(REFERENCES):
        raise SealError("every setup must be exactly one of contestant or reference")
    return {
        "rules": rules(),
        "inputs": collect_inputs(root),
        "scoring_code": {name: sha256_file(root / name) for name in SCORING_CODE},
        "embedding_seal": embedding_seal_check(root),
    }


def refuse_framing(record: dict, name: str) -> None:
    """Refuse a record that holds process words (who decided, which stage): records describe behaviour."""
    found = framing_words(json.dumps(record))
    if found:
        raise SealError(f"{name} holds framing words {sorted(set(found))}: not written")


def write_seal(root: Path = ROOT, preview: bool = False) -> dict:
    """Build and write the seal; return a short summary for printing.

    The real write (preview False) refuses BEFORE any work if the seal exists. A preview writes to
    results/scratch/ and may replace an earlier preview.
    """
    path = root / (f"{PREVIEW_DIR}/retrieval_seal.json" if preview else SEAL_FILE)
    if not preview and path.exists():
        raise SealError(f"{path.name} already exists: the seal is written once and never replaced")
    body = seal_body(root)
    seal = {
        "what": "the rules, inputs and code for choosing the retrieval pipeline, fixed before any of it was scored",
        "body": body,
        "body_sha256": body_hash(body),
    }
    refuse_framing(seal, path.name)
    if preview:
        write_record(seal, path, True, SealError)
    else:
        write_once(seal, path, SealError)
    return {"seal": path, "body_sha256": seal["body_sha256"]}


def verify_seal(root: Path = ROOT) -> dict:
    """The seal's body, after proving it and every file it pins are unchanged. `score` calls this first.

    Raises:
        SealError: no seal, an edited seal, or any pinned record, chunks file, reranker pin, scoring source,
            or a file the embedding seal pins changed.
    """
    path = root / SEAL_FILE
    if not path.exists():
        raise SealError("no seal: the rules are written before any score (python -m navigator.retrieval seal)")
    seal = json.loads(path.read_text(encoding="utf-8"))
    body = seal["body"]
    if body_hash(body) != seal["body_sha256"]:
        raise SealError("the seal's body does not match its own hash: it was edited")
    changed = [name for name, digest in body["scoring_code"].items() if sha256_file(root / name) != digest]
    changed += [name for name, digest in body["inputs"]["records"].items() if sha256_file(root / name) != digest]
    chunks = body["inputs"]["chunks"]
    if sha256_file(root / chunks["file"]) != chunks["sha256"]:
        changed.append(chunks["file"])
    pins = {key: {"file": pin.file, "size": pin.size, "sha256": pin.sha256} for key, pin in PINNED.items()}
    if pins != body["inputs"]["rerankers"]:
        changed.append("reranker pins")
    if changed:
        raise SealError(f"changed since the seal: {', '.join(changed)}")
    if embedding_seal_check(root) != body["embedding_seal"]:
        raise SealError("the embedding seal differs from the one this seal relied on")
    return body
