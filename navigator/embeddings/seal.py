"""The pre-registration seal: every scoring rule, every input and the scoring code itself, fixed before any score.

Why a seal: once results exist, every choice still open (the depth k, the tie-breaks, which statistic counts)
could drift toward the result someone hoped for, even without meaning to. So all of them are written down
FIRST, in a record written once, and the score command refuses to run unless the seal is present and every
file it names is byte-for-byte what it was when the seal was written. That includes the scoring code: the
rules and the code that applies them are fixed together.

Two records are written, both once:
- `results/key_judged_ids.json`: for each of the 85 main questions, every chunk id a reviewer was shown
  while the key was built (its gold chunks plus every candidate in its review file). Ids only, no text. It
  lets anyone recompute the "unjudged share" (how many of a model's results no reviewer ever looked at) from
  committed files alone.
- `results/embedding_seal.json`: the rules (in plain words and as the numbers the code reads), the SHA-256
  of every input record and vector file, and the SHA-256 of every scoring source file. Its `body_sha256`
  covers all of that, so an edit anywhere in the record is detected too.

`--preview` writes the same two records to the git-ignored `results/scratch/` (replaceable) so they can be
read before the real, permanent write.

No model is run and no question is scored here: the seal reads records and files only.
"""

# hashlib: SHA-256 of every file the seal pins
import hashlib

# json: read the key, the review files and the run records
import json

# pathlib.Path: every path is relative to a project root, so tests can build a small root of their own
from pathlib import Path

import navigator
from navigator.answer_key import CHUNKS_FINGERPRINT, CHUNKS_SHA256
from navigator.answer_key.stages import STEP5, Stage, replacement_round
from navigator.embeddings import CONTESTANTS
from navigator.embeddings.build import framing_words
from navigator.embeddings.encoders import BGE_SMALL_INSTRUCTION
from navigator.records import serialise, write_once, write_record

ROOT = navigator.PROJECT_ROOT

# The depth the comparison scores, fixed from the pipeline it feeds, not from any score (see K_EVIDENCE).
K = 30
STORED_DEPTH = 50  # the deepest list scored and stored per question; k may never exceed it
MRR_DEPTH = 10
DESCRIPTIVE_DEPTHS = (5, 10, 50)
ALPHA = 0.05  # the exact McNemar test's significance level
TRIGGER_THRESHOLD = 0.09  # copied from the frozen key report, and checked against it when sealing
PRIMARY_PAIR = ("medcpt-article", "bge-m3")  # (first, second): the reported difference is second minus first
CHALLENGER = "bge-small"  # replaces the winner only with a higher score AND a significant McNemar result
CONTROL = "bm25"  # the keyword search: scored as a reference, never chosen

# Where k comes from: the earlier project's dense candidate depth, read at source (repo and commit public).
K_EVIDENCE = {
    "stands_for": (
        "the dense candidate list: how many passages the meaning search hands to the later merge (with keyword "
        "search) and reranking stages, so a passage the model ranks below this depth can never reach an answer"
    ),
    "source": {
        "repository": "adaptive-rag-docs",
        "commit": "84ab7ae",
        "file": "src/adaptive_rag/config.py",
        "line": 91,
        "text": "DENSE_POOL = 30  # passages the meaning search contributes before merging",
    },
    "single_dense_depth": True,
    "fixed_without": "no model was scored on any key question before k was fixed, and no pooled number was used",
}

# Pinecone Starter, per month (PINECONE-FACTS, VERIFIED 2026-11-02 against the pricing page).
STARTER_MONTHLY_READ_UNITS = 1_000_000
STARTER_MONTHLY_WRITE_UNITS = 2_000_000
MIN_READ_UNITS_PER_SEARCH = 0.25
# The busiest month assumed for the later stages (an estimate: those stages are not planned yet).
ASSUMED_MONTH = {
    "full_ingests": 1,
    "full_reingests": 2,  # a re-ingest of the same ids also pays for the records it replaces: about double
    "questions": 105,  # main 85 + held-out 20
    "searches_per_question": 2,  # dense and keyword
    "evaluation_runs": 20,
    "demo_read_units": 1_000,
}

# The source files whose behaviour decides a score. Any edit after the seal makes `score` refuse.
SCORING_CODE = (
    "navigator/answer_key/bm25.py",
    "navigator/embeddings/encoders.py",
    "navigator/embeddings/score.py",
    "navigator/embeddings/seal.py",
    "navigator/embeddings/search.py",
    "navigator/embeddings/significance.py",
)
KEY_FILES = ("results/key_main.json", "results/key_report.json", "results/chunk_report.json")
JUDGED_FILE = "results/key_judged_ids.json"
SEAL_FILE = "results/embedding_seal.json"
PREVIEW_DIR = "results/scratch"


class SealError(Exception):
    """The seal cannot be written, or a file it pins no longer matches it."""


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes with line endings made LF, so a Windows checkout hashes like a Linux one."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha256_raw(path: Path) -> str:
    """SHA-256 of a binary file's exact bytes (the vector files)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_record_name(key: str) -> str:
    """Where the full run of one chunk encoder left its record."""
    return f"results/embedding_run_{key}.json"


def gold_of(question: dict) -> set[str]:
    """Every chunk that counts as an answer: the main gold chunk plus each confirmed extra one."""
    return {question["gold_main"]} | {extra["chunk_id"] for extra in question["gold_also"]}


def judged_ids(
    questions: list[dict],
    frozen_ids: set[str],
    root: Path = ROOT,
    stages: tuple[Stage, ...] | None = None,
) -> tuple[dict[str, list[str]], dict]:
    """For each question: its gold chunks plus every chunk its reviewer was shown, as sorted ids; and counts.

    A review file lists candidates by label (C01, C02, ...); the private map turns each label into a chunk id.
    The question's own source chunk was shown too (it is the passage the question was written from).
    Each main question must be found in exactly one check (the whole-corpus check, or the replacement round
    for a replaced question). Only labels and ids are read here; no passage text is ever printed.

    Raises:
        SealError: a question is missing or found twice, or a gold chunk is not a frozen chunk.
    """
    stages = stages if stages is not None else (STEP5, replacement_round(1))
    wanted = {q["id"]: q for q in questions}
    shown: dict[str, set[str]] = {}
    unresolved = 0
    for stage in stages:
        map_file = root / stage.map_file.relative_to(ROOT)
        filtered_dir = root / stage.filtered_dir.relative_to(ROOT)
        for alias, entry in json.loads(map_file.read_text(encoding="utf-8")).items():
            qid = entry["item"]
            if qid not in wanted:
                continue  # a held-out, extension or planted item: never resolved
            if qid in shown:
                raise SealError(f"question {qid} appears in more than one check")
            review = json.loads((filtered_dir / f"{alias}.json").read_text(encoding="utf-8"))
            ids = {entry["chunk_id"]}
            for candidate in review["candidates"]:
                chunk = entry["candidates"].get(candidate["label"], {}).get("chunk_id")
                if chunk in frozen_ids:
                    ids.add(chunk)
                else:
                    unresolved += 1
            shown[qid] = ids
    missing = sorted(set(wanted) - set(shown))
    if missing:
        raise SealError(f"{len(missing)} main questions have no review file: {missing[:5]}")
    result = {}
    for qid, question in sorted(wanted.items()):
        gold = gold_of(question)
        if not gold <= frozen_ids:
            raise SealError(f"question {qid} has a gold chunk that is not a frozen chunk")
        result[qid] = sorted(shown[qid] | gold)
    sizes = sorted(len(ids) for ids in result.values())
    counts = {
        "questions": len(result),
        "judged_ids_total": sum(sizes),
        "per_question_min": sizes[0],
        "per_question_median": sizes[len(sizes) // 2],
        "per_question_max": sizes[-1],
        "labels_resolving_to_no_frozen_chunk": unresolved,
    }
    return result, counts


def feasibility(cost_rows: list[dict]) -> dict:
    """Each model's Pinecone cost line and whether the assumed busiest month fits Starter (an estimate)."""
    month = ASSUMED_MONTH
    lines = {}
    for row in cost_rows:
        read_per_search = max(MIN_READ_UNITS_PER_SEARCH, row["storage_gb"])
        writes = (
            month["full_ingests"] * row["write_units_full_ingest"]
            + month["full_reingests"] * row["write_units_reingest"]
        )
        reads = (
            month["questions"] * month["searches_per_question"] * month["evaluation_runs"] * read_per_search
            + month["demo_read_units"]
        )
        lines[str(row["dimensions"])] = {
            "write_units_per_ingest": row["write_units_full_ingest"],
            "read_units_per_search": read_per_search,
            "storage_gb": round(row["storage_gb"], 3),
            "busiest_month_write_units": writes,
            "busiest_month_write_share": round(writes / STARTER_MONTHLY_WRITE_UNITS, 4),
            "busiest_month_read_units": reads,
            "busiest_month_read_share": round(reads / STARTER_MONTHLY_READ_UNITS, 4),
            "fits_starter": writes <= STARTER_MONTHLY_WRITE_UNITS and reads <= STARTER_MONTHLY_READ_UNITS,
        }
    return {
        "status": "INFERRED: the run counts are assumptions for stages not yet planned",
        "starter_month": {"read_units": STARTER_MONTHLY_READ_UNITS, "write_units": STARTER_MONTHLY_WRITE_UNITS},
        "assumed_busiest_month": month,
        "per_dimensions": lines,
        "use": "a checked cost line for the winner, never a tie-break",
    }


def rules() -> dict:
    """The scoring rules, in plain words beside the numbers the score code reads."""
    return {
        "k": {"value": K, "max_stored_depth": STORED_DEPTH, **K_EVIDENCE},
        "metrics": {
            "primary": f"hit@{K}: a question counts as found when any of its gold chunks is in the top {K}",
            "gold": "the main gold chunk plus every confirmed extra gold chunk, as frozen in the main key",
            "descriptive": {
                "hit_at": list(DESCRIPTIVE_DEPTHS),
                "mrr_depth": MRR_DEPTH,
                "mrr": "mean over questions of 1 / rank of the first gold chunk, 0 when none is in the top 10",
                "unjudged_share": (
                    f"per question, the share of the top {K} ids that no reviewer was shown for that question "
                    "(key_judged_ids.json); reported as the mean over questions"
                ),
                "article_hit": (
                    f"a question counts when any top-{K} chunk comes from an article that holds one of its gold "
                    "chunks; generous by design, descriptive only"
                ),
            },
            "exact_ties": "hit counts are whole numbers and MRR is an exact fraction, so a tie is never rounding",
        },
        "search": {
            "method": "exact dot product of each question vector with every chunk vector, no approximate index",
            "vectors": "both BGE models unit length (their cards normalise); MedCPT raw (its card's training)",
            "equal_scores": "ordered by chunk id",
            "control": "BM25 over header, blank line, body; k1 1.2, b 0.75; scored, never chosen",
        },
        "questions": {
            "medcpt-article": "the MedCPT query encoder; every question at most 64 tokens (its card's limit)",
            "bge-small": f"the card's instruction in front of each question: {BGE_SMALL_INSTRUCTION!r}",
            "bge-m3": "the question alone (its card: no instruction needed)",
            "precision": "float32 for every encoder (measured faster than float16 on this card)",
            "stored": "question vectors are never written; the scores record holds a SHA-256 of their bytes",
        },
        "statistics": {
            "per_model": "95% Wilson score interval around hit@k",
            "difference": {
                "method": "seeded paired bootstrap, 95% percentile interval",
                "order": f"{PRIMARY_PAIR[1]} minus {PRIMARY_PAIR[0]}",
                "resamples": 20_000,
                "seed": 20260914,
                "values": "per-question hit at k, 1 or 0, over the same 85 question ids",
            },
            "significance": {"test": "exact McNemar on the discordant questions, two-sided", "alpha": ALPHA},
            "naming_note": "the key report's word 'exact' names the McNemar test; McNemar gives a p-value, not an interval",
        },
        "winner": {
            "primary_pair": list(PRIMARY_PAIR),
            "steps": [
                f"the higher hit@{K} count wins, significant or not; the interval is reported beside it",
                f"on an exact tie: the higher MRR@{MRR_DEPTH}",
                "on a further tie: the lower measured chunk embedding time (copied below from the run records)",
                (
                    f"{CHALLENGER} replaces the winner only when its hit@{K} count is HIGHER and the exact McNemar "
                    f"p against the winner is below {ALPHA} (the test is two-sided, so the direction is checked too)"
                ),
                "the keyword control is never chosen",
            ],
            "challenger": CHALLENGER,
            "control": CONTROL,
        },
        "trigger": {
            "pair": list(PRIMARY_PAIR),
            "depth": K,
            "formula": "half-width = 1.96 x sqrt(((b + c) / n - ((b - c) / n) squared) / n)",
            "n": 85,
            "threshold": TRIGGER_THRESHOLD,
            "if_fired": (
                "the 45 extension questions are checked by a separate, reviewed step before anything is re-scored;"
                " no code for that step exists when this seal is written"
            ),
        },
        "held_out": "the 20 held-out questions are not opened at this stage; they open once, after every later choice",
    }


def collect_inputs(root: Path) -> dict:
    """The SHA-256 of every input record and vector file the score will read, plus the chunk identity."""
    runs = {}
    for key in CONTESTANTS:
        record_path = root / run_record_name(key)
        if not record_path.exists():
            raise SealError(f"{record_path.name} is missing: every encoder's full run comes before the seal")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        vector_path = root / record["vectors"]["file"]
        if not vector_path.exists():
            raise SealError(f"{record['vectors']['file']} is missing")
        if sha256_raw(vector_path) != record["vectors"]["sha256"]:
            raise SealError(f"{record['vectors']['file']} does not match its run record")
        if record["chunks"]["fingerprint"] != CHUNKS_FINGERPRINT:
            raise SealError(f"{record_path.name} was built from other chunks")
        runs[key] = {
            "record": run_record_name(key),
            "record_sha256": sha256_file(record_path),
            "vector_file": record["vectors"]["file"],
            "vector_sha256": record["vectors"]["sha256"],
            "ids_sha256_in_row_order": record["chunks"]["ids_sha256_in_row_order"],
            "embedding_seconds": record["run"]["embedding_seconds"],
            "dimensions": record["vectors"]["shape"][1],
        }
    return {
        "chunks": {"fingerprint": CHUNKS_FINGERPRINT, "chunks_jsonl_sha256": CHUNKS_SHA256},
        "runs": runs,
        "records": {name: sha256_file(root / name) for name in KEY_FILES},
    }


def seal_body(root: Path, judged_sha256: str) -> dict:
    """Everything the seal fixes: rules, inputs, the judged-ids file's hash and the scoring code's hashes."""
    report = json.loads((root / "results/key_report.json").read_text(encoding="utf-8"))
    if report["trigger_rule"]["threshold"] != TRIGGER_THRESHOLD or report["trigger_rule"]["n"] != 85:
        raise SealError("the trigger rule in key_report.json differs from the one this seal states")
    if not 0 < K <= STORED_DEPTH:
        raise SealError(f"k = {K} must be between 1 and the stored depth {STORED_DEPTH}")
    inputs = collect_inputs(root)
    cost_rows = json.loads((root / "results/chunk_report.json").read_text(encoding="utf-8"))["sizing"]
    body = {
        "rules": rules(),
        "tie_break_embedding_seconds": {k: v["embedding_seconds"] for k, v in inputs["runs"].items()},
        "inputs": inputs,
        "judged_ids": {"file": JUDGED_FILE, "sha256": judged_sha256},
        "scoring_code": {name: sha256_file(root / name) for name in SCORING_CODE},
        "feasibility": feasibility(cost_rows["rows_at_mean_sizes"]),
    }
    return body


def body_hash(body: dict) -> str:
    """SHA-256 of the body exactly as every writer serialises it."""
    return hashlib.sha256(serialise(body).encode("utf-8")).hexdigest()


def refuse_framing(record: dict, name: str) -> None:
    """Refuse a record that holds process words (who decided, which stage): records describe behaviour."""
    found = framing_words(json.dumps(record))
    if found:
        raise SealError(f"{name} holds framing words {sorted(set(found))}: not written")


def write_seal(questions: list[dict], frozen_ids: set[str], root: Path = ROOT, preview: bool = False) -> dict:
    """Build and write the judged-ids record, then the seal; return a short summary for printing.

    The real write (preview False) refuses if either record exists, BEFORE any work. A preview writes both to
    results/scratch/ and may replace an earlier preview.
    """
    judged_path = root / (f"{PREVIEW_DIR}/key_judged_ids.json" if preview else JUDGED_FILE)
    seal_path = root / (f"{PREVIEW_DIR}/embedding_seal.json" if preview else SEAL_FILE)
    if not preview:
        for path in (judged_path, seal_path):
            if path.exists():
                raise SealError(f"{path.name} already exists: the seal is written once and never replaced")
    ids, counts = judged_ids(questions, frozen_ids, root)
    if sorted(ids) != sorted(q["id"] for q in questions):
        raise SealError("the judged ids do not cover exactly the main questions")
    main = json.loads((root / "results/key_main.json").read_text(encoding="utf-8"))
    judged = {
        "what": "for each main question, every chunk id a reviewer was shown while the key was built, gold included",
        "key_main_fingerprint": main["fingerprint"],
        "chunks_fingerprint": CHUNKS_FINGERPRINT,
        "counts": counts,
        "questions": ids,
    }
    refuse_framing(judged, judged_path.name)
    if preview:
        write_record(judged, judged_path, True, SealError)
    else:
        write_once(judged, judged_path, SealError)
    try:
        body = seal_body(root, sha256_file(judged_path))
        seal = {
            "what": "the scoring rules, inputs and code, fixed before any question was scored",
            "body": body,
            "body_sha256": body_hash(body),
        }
        refuse_framing(seal, seal_path.name)
        if preview:
            write_record(seal, seal_path, True, SealError)
        else:
            write_once(seal, seal_path, SealError)
    except SealError:
        # judged ids without their seal would block every later attempt and fix nothing: remove them
        if not preview:
            judged_path.unlink(missing_ok=True)
        raise
    return {"judged": judged_path, "seal": seal_path, "counts": counts, "body_sha256": seal["body_sha256"]}


def verify_seal(root: Path = ROOT) -> dict:
    """The seal's body, after proving that it and every file it pins are unchanged. `score` calls this first.

    Raises:
        SealError: no seal, an edited seal, or any pinned input, vector file or scoring source changed.
    """
    path = root / SEAL_FILE
    if not path.exists():
        raise SealError("no seal: the rules are written before any score (python -m navigator.embeddings seal)")
    seal = json.loads(path.read_text(encoding="utf-8"))
    body = seal["body"]
    if body_hash(body) != seal["body_sha256"]:
        raise SealError("the seal's body does not match its own hash: it was edited")
    changed = [name for name, digest in body["scoring_code"].items() if sha256_file(root / name) != digest]
    changed += [name for name, digest in body["inputs"]["records"].items() if sha256_file(root / name) != digest]
    for run in body["inputs"]["runs"].values():
        if sha256_file(root / run["record"]) != run["record_sha256"]:
            changed.append(run["record"])
        if sha256_raw(root / run["vector_file"]) != run["vector_sha256"]:
            changed.append(run["vector_file"])
    if sha256_file(root / body["judged_ids"]["file"]) != body["judged_ids"]["sha256"]:
        changed.append(body["judged_ids"]["file"])
    if changed:
        raise SealError(f"changed since the seal: {', '.join(changed)}")
    return body
