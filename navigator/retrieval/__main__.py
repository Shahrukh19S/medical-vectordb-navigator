"""Command line for the retrieval package: `python -m navigator.retrieval <command>`.

Commands so far:
- `index --pilot`: create the index and upload the first PILOT_SIZE chunks, then stop, so the write units can
  be read on the Pinecone console before the full upload. Writes a scratch record only.
- `index`: upload the remaining chunks, wait for the count, run the canary and the parity check, and write
  `results/retrieval_index.json` once. A failed parity check writes its record to the scratch folder instead
  and exits with status 2: nothing is built on an index that does not search correctly.
- `terms`: the keyword checks (sampled corpus terms, then the main questions against the stored BM25 lists),
  written to `results/retrieval_terms.json`; if Pinecone's word search is kept, the main questions' meaning
  top 30 and keyword top 25 are frozen into `results/retrieval_rankings_main.json`. If a check fails it
  stops with status 2 before anything is filled.
- `seal [--preview]`: write the retrieval seal, `results/retrieval_seal.json`, once: the rules for choosing the
  pipeline, the SHA-256 of every input and of the scoring code, fixed before any setup is scored. `--preview`
  writes the same record to the git-ignored `results/scratch/` to be read first. Reads files only.
- `score`: score every setup on the main questions from the frozen lists, under the seal (it refuses if the seal
  or any file it pins changed), rerankers on the GPU, and write `results/retrieval_scores_main.json` once.
- `ask "question" [--setup NAME]`: the ranked passages for one question with their citations, through the
  setup chosen under the seal (or another, for comparison), with each stage's time. Live index, local GPU.
- `latency [--record PATH]`: time the live first stage (meaning search, keyword search, passage fetch) over the
  main questions, the part of a query's time that does not depend on the local GPU; scratch only unless a
  record path is given.
- `heldout --rehearse`: run the held-out scoring code on the main questions (whose results are sealed) and apply
  its two checks: the frozen lists must reproduce every sealed number exactly, and the live lists may differ
  only by explained boundary swaps. Writes `results/scratch/heldout_rehearsal.json` only; opens no gated key.

Needs PINECONE_API_KEY in `.env`.
"""

from __future__ import annotations

# argparse: the command line
import argparse

# json: read the pilot record
import json

# os: the API key from the environment (loaded from .env by `navigator`)
import os

# sys: the exit status
import sys

from navigator import retrieval as cfg
from navigator.retrieval import index


def connect():
    """The Pinecone client; refuses to start without a key."""
    from pinecone import Pinecone  # imported here so `--help` works offline

    key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not key:
        raise SystemExit("PINECONE_API_KEY is not set: add it to .env")
    return Pinecone(api_key=key)


def run_pilot() -> int:
    chunks, vectors, _ = index.load_inputs()
    docs = index.documents(chunks, vectors, index.load_articles())
    pc = connect()
    create_s = index.create(pc)
    ix = pc.index(name=cfg.INDEX_NAME)
    counts = index.upload(ix, docs[: cfg.PILOT_SIZE])
    seconds = index.wait_for_count(ix, cfg.PILOT_SIZE)
    canary = index.canary(ix, chunks, vectors, rows=(0, cfg.PILOT_SIZE // 2, cfg.PILOT_SIZE - 1))
    record = {
        "what": "pilot upload: the first chunks only, so write units can be read before the full upload",
        "index": cfg.INDEX_NAME,
        "namespace": cfg.NAMESPACE,
        "upload": counts,
        "timings": {"create_seconds": create_s, "seconds_to_count": seconds},
        "canary": canary,
    }
    index.write_record(record, index.ROOT / index.PILOT_RECORD)
    print(json.dumps(record, indent=1))
    print("Pilot done. Read the write units on the Pinecone console, then run `index` for the rest.")
    return 0


def run_full() -> int:
    from navigator.answer_key.key_loader import load_key
    from navigator.embeddings.score import encode_questions
    from navigator.embeddings.seal import gold_of
    from navigator.embeddings.search import exact_top_k

    pilot_path = index.ROOT / index.PILOT_RECORD
    if not pilot_path.exists():
        raise SystemExit("run `index --pilot` first")
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    chunks, vectors, run = index.load_inputs()
    docs = index.documents(chunks, vectors, index.load_articles())
    pc = connect()
    ix = pc.index(name=cfg.INDEX_NAME)
    if index.namespace_count(ix) != pilot["upload"]["sent"]:
        raise SystemExit("the namespace does not hold exactly the pilot's documents: stopping")
    counts = index.upload(ix, docs[cfg.PILOT_SIZE :])
    seconds = index.wait_for_count(ix, len(docs))
    canary = index.canary(ix, chunks, vectors)

    # Parity on the main questions, encoded exactly as the embedding comparison encoded them.
    questions = load_key("main")
    query_vectors, _ = encode_questions("bge-m3", questions)
    question_hash = index.check_question_vectors(query_vectors)
    hosted = [index.dense_search(ix, v, cfg.DENSE_DEPTH) for v in query_vectors]
    exact = exact_top_k(vectors, [c["id"] for c in chunks], query_vectors, cfg.DENSE_DEPTH)
    result = index.parity(hosted, exact, [gold_of(q) for q in questions], cfg.DENSE_DEPTH)
    result["question_vectors_sha256"] = question_hash

    record = index.build_record(
        run=run,
        counts={
            "pilot": pilot["upload"],
            "rest": counts,
            "total_documents": len(docs),
        },
        timings={**pilot["timings"], "rest_seconds_to_count": seconds},
        canary_rows=canary,
        parity_result=result,
    )
    print(json.dumps(result, indent=1))
    if not result["passed"]:
        index.write_record(record, index.ROOT / index.SCRATCH_DIR / "retrieval_index_parity_stop.json")
        print("PARITY STOP: the record went to the scratch folder; nothing is built on this index.")
        return 2
    index.write_record(record, index.ROOT / index.RECORD_FILE)
    print(f"Index built and checked: {index.RECORD_FILE} written.")
    return 0


def run_terms() -> int:
    """The keyword checks, then (only if Pinecone's word search is kept) the frozen rankings of the main questions."""
    import hashlib

    from navigator.answer_key.bm25 import passage
    from navigator.answer_key.key_loader import load_key
    from navigator.embeddings.score import encode_questions
    from navigator.embeddings.seal import gold_of
    from navigator.records import write_text
    from navigator.retrieval import keywords

    chunks = [json.loads(line) for line in (index.ROOT / index.CHUNKS_FILE).open(encoding="utf-8")]
    texts = [passage(c) for c in chunks]
    ids = [c["id"] for c in chunks]
    questions = load_key("main")

    # 1. The sample, written down before any search runs.
    sample = keywords.draw_sample(texts, [q["question"] for q in questions])
    sample_text = json.dumps({"seed": keywords.SEED, "sample": sample}, indent=1, ensure_ascii=False)
    write_text(sample_text, index.ROOT / index.SCRATCH_DIR / "retrieval_terms_sample.json", overwrite=True)
    sample_sha = hashlib.sha256(sample_text.encode("utf-8")).hexdigest()
    print("sample (written before searching):", json.dumps(sample, ensure_ascii=False))

    ix = connect().index(name=cfg.INDEX_NAME)
    if index.namespace_count(ix) != len(chunks):
        raise SystemExit("the index does not hold every chunk: stopping")

    # 2. The term check.
    rows = []
    for shape, terms in sample.items():
        for term in terms:
            true_ids = {ids[r] for r in keywords.truth_rows(term, texts)}
            rows.append(keywords.term_row(term, shape, true_ids, keywords.text_search(ix, term, len(true_ids))))
    terms_verdict = keywords.term_verdict(rows)

    # 3. The ranking check, against the BM25 lists the embedding comparison stored (depth 50, cut to 25).
    stored = json.loads((index.ROOT / index.SCORES_RECORD).read_text(encoding="utf-8"))["per_question"]["bm25"]
    keyword_lists = [keywords.text_search(ix, q["question"], cfg.KEYWORD_DEPTH) for q in questions]
    local_lists = [stored[q["id"]]["top_ids"][: cfg.KEYWORD_DEPTH] for q in questions]
    gold = [gold_of(q) for q in questions]
    ranking = keywords.ranking_check(keyword_lists, local_lists, gold, cfg.KEYWORD_DEPTH)
    decision = keywords.keyword_decision(terms_verdict, ranking)

    terms_record = {
        "what": "keyword checks: Pinecone's word search on sampled corpus terms and on the main questions",
        "settings": {
            "seed": keywords.SEED,
            "terms_per_shape": keywords.TERMS_PER_SHAPE,
            "min_chunks": keywords.MIN_CHUNKS,
            "term_pass_share": keywords.TERM_PASS_SHARE,
            "rule_shapes": list(keywords.RULE_SHAPES),
            "ranking_max_shortfall": keywords.RANKING_MAX_SHORTFALL,
            "keyword_depth": cfg.KEYWORD_DEPTH,
            "text_field_settings": cfg.TEXT_SETTINGS,
        },
        "sample_sha256": sample_sha,
        "terms": rows,
        "term_check": terms_verdict,
        "ranking_check": ranking,
        "decision": decision,
    }
    index.write_record(terms_record, index.ROOT / "results/retrieval_terms.json")
    print(json.dumps({"term_check": terms_verdict, "ranking_check": ranking, "decision": decision}, indent=1))
    if not decision["keep_pinecone_word_search"]:
        print("STOP: the fallback fires; filling the reserved field needs the go first. No rankings frozen.")
        return 2

    # 4. Freeze the main questions' dense top 30 and keyword top 25 (step 5 scores offline from this).
    query_vectors, _ = encode_questions("bge-m3", questions)
    question_hash = index.check_question_vectors(query_vectors)
    dense_lists = [index.dense_search(ix, v, cfg.DENSE_DEPTH) for v in query_vectors]
    built = (index.ROOT / index.RECORD_FILE).read_bytes()
    rankings = {
        "what": "frozen first-stage lists for the main questions: meaning top 30 and keyword top 25 from the index",
        "index": {"name": cfg.INDEX_NAME, "namespace": cfg.NAMESPACE},
        "build_record_sha256": hashlib.sha256(built).hexdigest(),
        "question_vectors_sha256": question_hash,
        "keyword_engine": "pinecone word search (passage field)",
        "depths": {"dense": cfg.DENSE_DEPTH, "keyword": cfg.KEYWORD_DEPTH},
        "questions": {
            q["id"]: {"dense": d, "keyword": k} for q, d, k in zip(questions, dense_lists, keyword_lists, strict=True)
        },
    }
    index.write_record(rankings, index.ROOT / "results/retrieval_rankings_main.json")
    print("Frozen: results/retrieval_terms.json and results/retrieval_rankings_main.json written.")
    return 0


def run_fallback_preview() -> int:
    """The fallback's checks computed locally, free, before anything is written to the index.

    The fallback's search is BM25 over our own weights, which a sparse search reproduces as a dot product, so
    the same two checks can run here first. The engine is then chosen by the fixed rules (keywords.choose_engine).
    Writes only to the scratch folder.
    """
    from navigator.answer_key.bm25 import passage
    from navigator.answer_key.key_loader import load_key
    from navigator.embeddings.seal import gold_of
    from navigator.records import write_record
    from navigator.retrieval import keywords

    pinecone = json.loads((index.ROOT / "results/retrieval_terms.json").read_text(encoding="utf-8"))
    chunks = [json.loads(line) for line in (index.ROOT / index.CHUNKS_FILE).open(encoding="utf-8")]
    texts = [passage(c) for c in chunks]
    ids = [c["id"] for c in chunks]
    engine = keywords.FallbackBM25(dict(zip(ids, texts, strict=True)))
    widest = max(len(set(keywords.fallback_tokens(t))) for t in texts)

    rows = []
    for row in pinecone["terms"]:
        true_ids = {ids[r] for r in keywords.truth_rows(row["term"], texts)}
        rows.append(keywords.term_row(row["term"], row["shape"], true_ids, engine.search(row["term"], len(true_ids))))
    terms_verdict = keywords.term_verdict(rows)

    questions = load_key("main")
    stored = json.loads((index.ROOT / index.SCORES_RECORD).read_text(encoding="utf-8"))["per_question"]["bm25"]
    fallback_lists = [engine.search(q["question"], cfg.KEYWORD_DEPTH) for q in questions]
    local_lists = [stored[q["id"]]["top_ids"][: cfg.KEYWORD_DEPTH] for q in questions]
    ranking = keywords.ranking_check(
        fallback_lists, local_lists, [gold_of(q) for q in questions], cfg.KEYWORD_DEPTH, engine="fallback"
    )
    choice = keywords.choose_engine(pinecone["term_check"], pinecone["ranking_check"], terms_verdict, ranking)

    record = {
        "what": "local preview of the fallback keyword weights on the same two checks, before any fill",
        "max_distinct_words_per_chunk": widest,
        "sparse_limit": 2048,
        "terms": rows,
        "term_check": terms_verdict,
        "ranking_check": ranking,
        "pinecone_term_check": pinecone["term_check"],
        "choice": choice,
    }
    write_record(record, index.ROOT / index.SCRATCH_DIR / "retrieval_fallback_preview.json", overwrite=True)
    for r in rows:
        print(f"{r['shape']:10s} {r['term']:16s} R {r['R']:>3d}  in top R {r['true_in_top_R']:>3d}  share {r['share']}")
    print(json.dumps({"term_check": terms_verdict, "ranking_check": ranking, "choice": choice}, indent=1))
    print(f"widest chunk: {widest} distinct words (sparse limit 2,048)")
    return 0


VOCABULARY_FILE = "data/retrieval/vocabulary.json"
FALLBACK_RECORD = "results/retrieval_terms_fallback.json"


def run_fill() -> int:
    """Fill the reserved field with our own keyword weights, prove it in Pinecone, then freeze the rankings.

    Runs only when the local preview chose the fallback. In order: weights and vocabulary; updates; a coverage
    check (every chunk carries exactly its weights: an update naming a missing id is a silent no-op); parity of
    Pinecone's sparse search with the local scores (ties only may reorder); the term check and ranking floor
    on Pinecone's results; the engine choice re-applied; the frozen rankings.
    """
    import hashlib
    import time

    from navigator.answer_key.bm25 import passage
    from navigator.answer_key.key_loader import load_key
    from navigator.embeddings.seal import gold_of
    from navigator.records import write_text
    from navigator.retrieval import keywords

    root = index.ROOT
    preview = json.loads((root / index.SCRATCH_DIR / "retrieval_fallback_preview.json").read_text(encoding="utf-8"))
    if preview["choice"]["engine"] != "fallback":
        raise SystemExit("the local preview did not choose the fallback: nothing to fill")
    for path in (root / VOCABULARY_FILE, root / FALLBACK_RECORD):
        if path.exists():
            raise SystemExit(f"{path.name} already exists: the fill runs once")
    pinecone = json.loads((root / "results/retrieval_terms.json").read_text(encoding="utf-8"))

    chunks = [json.loads(line) for line in (root / index.CHUNKS_FILE).open(encoding="utf-8")]
    texts = [passage(c) for c in chunks]
    ids = [c["id"] for c in chunks]
    engine = keywords.FallbackBM25(dict(zip(ids, texts, strict=True)))
    vocab = keywords.vocabulary(engine)
    number = {w: i for i, w in enumerate(vocab)}
    vectors = keywords.chunk_sparse_vectors(engine, vocab)
    if set(vectors) != set(ids):
        raise SystemExit("some chunks have no keyword weights: stopping before any write")
    widest = max(len(v["indices"]) for v in vectors.values())
    if widest > 2048:
        raise SystemExit(f"a chunk has {widest} weights, over Pinecone's 2,048 limit")
    vocab_text = json.dumps(vocab, ensure_ascii=False)
    write_text(vocab_text, root / VOCABULARY_FILE, overwrite=False)
    vocab_sha = hashlib.sha256(vocab_text.encode("utf-8")).hexdigest()
    print(f"vocabulary: {len(vocab)} words (sha256 {vocab_sha[:12]}), widest chunk {widest} weights")

    # The updates.
    ix = connect().index(name=cfg.INDEX_NAME)
    start = time.monotonic()
    requests = 0
    patches = [{"_id": i, cfg.SPARSE_FIELD: vectors[i]} for i in ids]
    for batch in index.batches(patches):
        ix.documents.update(namespace=cfg.NAMESPACE, documents=batch)
        requests += 1
    update_seconds = round(time.monotonic() - start, 1)
    print(f"updates: {len(patches)} in {requests} requests, {update_seconds} s")

    # Coverage: fetch every chunk's sparse field and compare it with what was sent (updates land asynchronously).
    def fetch_sparse(batch_ids):
        found = ix.documents.fetch(namespace=cfg.NAMESPACE, ids=batch_ids, include_fields=[cfg.SPARSE_FIELD])
        return {i: d.get(cfg.SPARSE_FIELD) for i, d in found.documents.items()}

    deadline = time.monotonic() + 300
    pending = list(ids)
    while pending and time.monotonic() < deadline:
        still = []
        for s in range(0, len(pending), 100):
            batch_ids = pending[s : s + 100]
            got = fetch_sparse(batch_ids)
            for i in batch_ids:
                field = got.get(i)
                stored = (
                    (field.get("indices") if isinstance(field, dict) else getattr(field, "indices", None))
                    if field
                    else None
                )
                if stored != vectors[i]["indices"]:
                    still.append(i)
        pending = still
        if pending:
            time.sleep(5)
    coverage = {"chunks": len(ids), "carrying_exact_word_numbers": len(ids) - len(pending), "missing": pending[:5]}
    print("coverage:", coverage)
    if pending:
        raise SystemExit(f"{len(pending)} chunks do not carry their weights after 300 s: stopping")

    # Parity and the two checks on Pinecone's own results.
    rows, disagreements = [], []
    for row in pinecone["terms"]:
        term = row["term"]
        true_ids = {ids[r] for r in keywords.truth_rows(term, texts)}
        hosted = keywords.sparse_search(ix, keywords.query_sparse(term, number), len(true_ids))
        agreement = keywords.lists_agree(hosted, engine.scores(term), len(true_ids))
        if not agreement["agree"]:
            disagreements.append({"query": term, **agreement})
        rows.append(keywords.term_row(term, row["shape"], true_ids, [i for i, _ in hosted]))
    terms_verdict = keywords.term_verdict(rows)

    questions = load_key("main")
    stored = json.loads((root / index.SCORES_RECORD).read_text(encoding="utf-8"))["per_question"]["bm25"]
    keyword_lists = []
    for q in questions:
        hosted = keywords.sparse_search(ix, keywords.query_sparse(q["question"], number), cfg.KEYWORD_DEPTH)
        agreement = keywords.lists_agree(hosted, engine.scores(q["question"]), cfg.KEYWORD_DEPTH)
        if not agreement["agree"]:
            disagreements.append({"query": q["id"], **agreement})
        keyword_lists.append([i for i, _ in hosted])
    local_lists = [stored[q["id"]]["top_ids"][: cfg.KEYWORD_DEPTH] for q in questions]
    gold = [gold_of(q) for q in questions]
    ranking = keywords.ranking_check(keyword_lists, local_lists, gold, cfg.KEYWORD_DEPTH, engine="fallback")
    choice = keywords.choose_engine(pinecone["term_check"], pinecone["ranking_check"], terms_verdict, ranking)

    record = {
        "what": "the fallback keyword weights: filled into the sparse field, then checked in Pinecone",
        "vocabulary": {"file": VOCABULARY_FILE, "words": len(vocab), "sha256": vocab_sha},
        "splitter": "the sealed BM25 words plus every hyphen-joined term kept whole, lowercased",
        "scoring": "the sealed BM25 formula (same idf, k1, b); query weight 1 per distinct word",
        "fill": {"chunks": len(patches), "requests": requests, "seconds": update_seconds, "widest_chunk": widest},
        "coverage": coverage,
        "parity": {"queries": len(rows) + len(questions), "disagreements": disagreements},
        "terms": rows,
        "term_check": terms_verdict,
        "ranking_check": ranking,
        "choice": choice,
        "write_units": "read from the console (see the project notes)",
    }
    index.write_record(record, root / FALLBACK_RECORD)
    print(json.dumps({"term_check": terms_verdict, "ranking_check": ranking, "choice": choice}, indent=1))
    print(f"parity: {len(disagreements)} disagreeing queries of {len(rows) + len(questions)}")
    if disagreements or choice["engine"] != "fallback":
        print("STOP: parity or the engine choice did not hold in Pinecone; no rankings frozen.")
        return 2

    freeze_rankings(ix, questions, keyword_lists, vocab_sha, {"tolerance": "as filled", "disagreements": 0})
    return 0


def freeze_rankings(ix, questions: list[dict], keyword_lists: list[list[str]], vocab_sha: str, parity: dict) -> None:
    """Write the main questions' meaning top 30 and keyword top 25 once (step 5 scores offline from them)."""
    import hashlib

    from navigator.embeddings.score import encode_questions

    root = index.ROOT
    query_vectors, _ = encode_questions("bge-m3", questions)
    question_hash = index.check_question_vectors(query_vectors)
    dense_lists = [index.dense_search(ix, v, cfg.DENSE_DEPTH) for v in query_vectors]
    rankings = {
        "what": "frozen first-stage lists for the main questions: meaning top 30 and keyword top 25 from the index",
        "index": {"name": cfg.INDEX_NAME, "namespace": cfg.NAMESPACE},
        "build_record_sha256": hashlib.sha256((root / index.RECORD_FILE).read_bytes()).hexdigest(),
        "fallback_record_sha256": hashlib.sha256((root / FALLBACK_RECORD).read_bytes()).hexdigest(),
        "question_vectors_sha256": question_hash,
        "keyword_engine": "own BM25 weights in the sparse field",
        "vocabulary_sha256": vocab_sha,
        "keyword_parity": parity,
        "depths": {"dense": cfg.DENSE_DEPTH, "keyword": cfg.KEYWORD_DEPTH},
        "questions": {
            q["id"]: {"dense": d, "keyword": k} for q, d, k in zip(questions, dense_lists, keyword_lists, strict=True)
        },
    }
    index.write_record(rankings, root / "results/retrieval_rankings_main.json")
    print("Frozen: results/retrieval_rankings_main.json written.")


def run_freeze() -> int:
    """After a fill: re-run keyword parity with the tie tolerance set from Pinecone's measured precision, then freeze.

    The fill record stays as written (it shows the strict-tolerance disagreements); this step reads it, checks
    its coverage and engine choice, searches the main questions and terms again, and freezes Pinecone's lists.
    """
    import hashlib

    from navigator.answer_key.bm25 import passage
    from navigator.answer_key.key_loader import load_key
    from navigator.retrieval import keywords

    root = index.ROOT
    fill = json.loads((root / FALLBACK_RECORD).read_text(encoding="utf-8"))
    if fill["choice"]["engine"] != "fallback" or fill["coverage"]["missing"]:
        raise SystemExit("the fill record does not show a complete fallback fill: stopping")
    vocab_text = (root / VOCABULARY_FILE).read_text(encoding="utf-8")
    if hashlib.sha256(vocab_text.encode("utf-8")).hexdigest() != fill["vocabulary"]["sha256"]:
        raise SystemExit("the vocabulary file differs from the one the fill used: stopping")
    number = {w: i for i, w in enumerate(json.loads(vocab_text))}
    chunks = [json.loads(line) for line in (root / index.CHUNKS_FILE).open(encoding="utf-8")]
    texts = [passage(c) for c in chunks]
    ids = [c["id"] for c in chunks]
    engine = keywords.FallbackBM25(dict(zip(ids, texts, strict=True)))
    ix = connect().index(name=cfg.INDEX_NAME)

    disagreements = []
    for row in fill["terms"]:
        r = row["R"]
        hosted = keywords.sparse_search(ix, keywords.query_sparse(row["term"], number), r)
        agreement = keywords.lists_agree(hosted, engine.scores(row["term"]), r)
        if not agreement["agree"]:
            disagreements.append({"query": row["term"], **agreement})
    questions = load_key("main")
    keyword_lists = []
    for q in questions:
        hosted = keywords.sparse_search(ix, keywords.query_sparse(q["question"], number), cfg.KEYWORD_DEPTH)
        agreement = keywords.lists_agree(hosted, engine.scores(q["question"]), cfg.KEYWORD_DEPTH)
        if not agreement["agree"]:
            disagreements.append({"query": q["id"], **agreement})
        keyword_lists.append([i for i, _ in hosted])
    parity = {
        "relative_tolerance": keywords.RELATIVE_TOLERANCE,
        "queries": len(fill["terms"]) + len(questions),
        "disagreements": disagreements,
        "strict_tolerance_disagreements_at_fill": len(fill["parity"]["disagreements"]),
    }
    print(f"parity at relative tolerance {keywords.RELATIVE_TOLERANCE}: {len(disagreements)} disagreeing queries")
    if disagreements:
        print(json.dumps(disagreements, indent=1))
        print("STOP: parity does not hold even within Pinecone's precision; nothing frozen.")
        return 2
    freeze_rankings(ix, questions, keyword_lists, fill["vocabulary"]["sha256"], parity)
    return 0


def run_seal(preview: bool) -> int:
    """Write the retrieval seal (or its preview) and print where it went; reads files only, no service call."""
    from navigator.retrieval import retrieval_seal

    try:
        summary = retrieval_seal.write_seal(preview=preview)
    except retrieval_seal.SealError as error:
        print(f"STOP: {error}")
        return 2
    print(f"{'Preview' if preview else 'Seal'} written: {summary['seal'].relative_to(index.ROOT).as_posix()}")
    print(f"body sha256: {summary['body_sha256']}")
    return 0


def run_score_main() -> int:
    """Score every setup on the main questions under the retrieval seal (GPU for the rerankers; no service call)."""
    from navigator.answer_key.key_loader import load_key
    from navigator.retrieval import retrieval_seal
    from navigator.retrieval.rerankers import Reranker
    from navigator.retrieval.retrieval_score import SCORES_FILE, run_score

    chunks = [json.loads(line) for line in (index.ROOT / index.CHUNKS_FILE).open(encoding="utf-8")]
    try:
        record = run_score(load_key("main"), chunks, Reranker)
    except retrieval_seal.SealError as error:
        print(f"STOP: {error}")
        return 2
    for setup, summary in record["summaries"].items():
        wilson = summary["primary_wilson_95"]
        print(f"{setup:22} hit@5 {summary['primary_hit_count']:2d}/85  Wilson {wilson}  MRR@10 {summary['mrr_value']}")
    print("winner:", record["winner"]["winner"])
    for line in record["winner"]["steps"]:
        print("  ", line)
    print("cut pairs:", record["reranker_cut_pairs"])
    print("second-pass orders differing:", record["repeatability_questions_with_a_different_second_order"])
    print("median seconds per question:", record["median_seconds_per_question"])
    print(f"{SCORES_FILE} written.")
    return 0


SCORES_RECORD = "results/retrieval_scores_main.json"


def load_number() -> dict[str, int]:
    """The keyword vocabulary as word -> position (the sparse query is built from it)."""
    words = json.loads((index.ROOT / VOCABULARY_FILE).read_text(encoding="utf-8"))
    return {w: i for i, w in enumerate(words)}


def chosen_setup() -> str:
    """The setup chosen on the main questions under the seal (read from the written scores record)."""
    return json.loads((index.ROOT / SCORES_RECORD).read_text(encoding="utf-8"))["winner"]["winner"]


def run_ask(question: str, setup: str | None, answer: bool = False) -> int:
    """Print the ranked passages for one question with their citations and each stage's time.

    With `answer`, the answer model also writes a cited answer from those passages (the full fallback chain:
    the hosted model first; a fallback answer is labelled with the model that wrote it).
    """
    from navigator.embeddings.score import encode_questions
    from navigator.retrieval.citations import (
        EXCERPT_CHARACTERS,
        NON_DIAGNOSTIC_STATEMENT,
        cited_search,
        format_citation,
    )
    from navigator.retrieval.rerankers import Reranker

    setup = setup or chosen_setup()
    ix = connect().index(name=cfg.INDEX_NAME)

    def encode(text: str):
        vectors, _ = encode_questions("bge-m3", [{"question": text}])  # loads, encodes, releases the encoder
        return vectors[0]

    result = cited_search(question, setup, ix, encode, load_number(), Reranker)
    print(f"Question: {question}")
    if answer:
        from navigator.generation import prompt, providers

        try:
            generation = providers.ProviderChain().generate(prompt.build_messages(question, result.passages))
        except providers.ProvidersExhausted as error:
            print(f"No answer: {error}")
        else:
            outcome = prompt.classify(generation.text, len(result.passages))
            print()
            print(generation.text.strip())
            print()
            label = f"{generation.model} (fallback)" if generation.fell_back else generation.model
            cost = "free" if generation.cost_usd is None else f"${generation.cost_usd:.4f}"
            print(f"Answer: {outcome.kind} | written by {label} | {generation.seconds:.1f} s | {cost}")
            if outcome.invalid:
                print(f"Warning: cites passage numbers that were not given: {outcome.invalid}")
        print()
        print("Passages the answer cites by number:")
    print(f"Setup: {setup} (the {len(result.passages)} passages the answer model would read)")
    for rank, (cite, text) in enumerate(result.passages, start=1):
        print()
        print(format_citation(cite, rank))
        excerpt = " ".join(text.split())[:EXCERPT_CHARACTERS]
        print(f"   {excerpt}...")
    print()
    print("Time per stage (s): " + ", ".join(f"{s.name} {s.seconds:.3f}" for s in result.steps))
    print(NON_DIAGNOSTIC_STATEMENT)
    return 0


def run_latency(record_path: str | None) -> int:
    """Time the live first stage over the main questions (vectors made first); print, and write if a path is given."""
    from navigator.answer_key.key_loader import load_key
    from navigator.embeddings.score import encode_questions
    from navigator.retrieval.citations import time_first_stage

    questions = [q["question"] for q in load_key("main")]
    vectors, _ = encode_questions("bge-m3", [{"question": q} for q in questions])
    ix = connect().index(name=cfg.INDEX_NAME)
    timing = time_first_stage(ix, questions, list(vectors), load_number())
    record = {
        "what": "live first-stage time per main question: hosted meaning search, keyword search, passage fetch",
        "index": {"name": cfg.INDEX_NAME, "namespace": cfg.NAMESPACE},
        "depths": {"dense": cfg.DENSE_DEPTH, "keyword": cfg.KEYWORD_DEPTH},
        **timing,
    }
    print(json.dumps(record["seconds"], indent=1))
    path = index.ROOT / (record_path or f"{index.SCRATCH_DIR}/retrieval_latency_preview.json")
    if record_path:
        index.write_record(record, path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"written: {path.relative_to(index.ROOT).as_posix()}")
    return 0


def verify_both_seals() -> None:
    """Prove both seals and every file they pin are unchanged (raises SealError, which the caller turns into STOP)."""
    from navigator.embeddings import seal as embedding_seal
    from navigator.retrieval import retrieval_seal

    embedding_seal.verify_seal()
    retrieval_seal.verify_seal()


def run_filters(preview: bool) -> int:
    """The live filter checks (or, with --preview, everything that can be said before them, offline).

    The preview reads files only: no service call, no model, nothing written. The live run encodes every main
    question once, loads the reranker once, runs the four checks, verifies both seals again and writes
    `results/retrieval_filters.json` once (it refuses to start if that record exists).
    """
    from navigator.answer_key.key_loader import load_key
    from navigator.embeddings import seal as embedding_seal
    from navigator.retrieval import filter_checks, filters, retrieval_seal

    try:
        verify_both_seals()
    except (retrieval_seal.SealError, embedding_seal.SealError) as error:
        print(f"STOP: {error}")
        return 2
    record_path = index.ROOT / filter_checks.RECORD_FILE
    questions = load_key("main")
    scores = json.loads((index.ROOT / filter_checks.SCORES_FILE).read_text(encoding="utf-8"))
    truth = filter_checks.load_truth()
    if preview:
        shown = filter_checks.preview(questions, scores, truth)
        print(f"seed {shown['seed']}; chosen setup {shown['setup']}")
        print(
            f"sealed hit at five, re-derived from the final ids: {shown['sealed_hit_at_five_rederived']} of {shown['questions']}"
        )
        for case in shown["leak_cases"]:
            kind = "narrow" if case["narrow"] else "broad"
            print(
                f"  leak case {case['name']:52} {case['articles']:3d} articles ({kind})  questions {case['questions']}"
            )
        for case in shown["planted_empty"]:
            print(f"  planted empty {case['name']:12} {case['articles']} articles  {case['filter']}")
        print(f"identity questions: {shown['identity_questions']}")
        return 0
    if record_path.exists():
        print(
            f"STOP: {filter_checks.RECORD_FILE} already exists; it is written once (a re-run needs a new record name)."
        )
        return 2

    from navigator.embeddings.score import encode_questions
    from navigator.retrieval import hybrid_pipeline
    from navigator.retrieval.rerankers import Reranker

    setup, sealed_rows, _ = filter_checks.sealed_hits(scores, questions)
    vectors, _ = encode_questions("bge-m3", [{"question": q["question"]} for q in questions])  # once, up front
    vector_of = {q["question"]: vectors[i] for i, q in enumerate(questions)}
    reranker = Reranker(hybrid_pipeline.SETUPS[setup])
    reranker.warm()
    live = filter_checks.Live(
        ix=connect().index(name=cfg.INDEX_NAME),
        encode=vector_of.__getitem__,
        number=load_number(),
        reranker=reranker,
        setup=setup,
        truth=truth,
    )
    try:
        record = filter_checks.run_all(live, questions, sealed_rows, filters.vocabulary(list(truth.articles.values())))
    finally:
        reranker.close()
    try:
        verify_both_seals()
    except (retrieval_seal.SealError, embedding_seal.SealError) as error:
        print(f"STOP: a seal no longer verifies after the run: {error}")
        return 2
    index.write_record(record, record_path)
    own = record["own_filter"]
    print(f"identity same: {record['identity']['all_same']}")
    print(
        f"leaks: {record['leaks']['leaks']} over {record['leaks']['queries']} queries; control blind: {record['leaks']['control_blind_cases']}"
    )
    print(
        f"own filter: sealed hits {own['sealed_hits']}, filtered hits {own['filtered_hits']}, lost {own['lost']}, gained {own['gained']}"
    )
    print(f"empty matches passed: {record['empty']['passed']}")
    print(f"overall passed: {record['passed']}; {record['seconds']} s; {filter_checks.RECORD_FILE} written.")
    return 0 if record["passed"] else 2


def heldout_services(chunks: list[dict]) -> dict:
    """The real models and services the held-out scoring code takes as arguments (tests pass fakes instead).

    One factory for both callers, the retrieval rehearsal here and the held-out opening in the evaluation package,
    so the opening searches exactly as the rehearsal that proved it: the question encoders (GPU when present), the
    MedCPT query token counter, the stored chunk vectors, the live first stage on the hosted index, the exact local
    keyword scores and the reranker.
    """
    # numpy: the stored chunk vectors are .npy files
    import numpy as np

    from navigator.answer_key.bm25 import passage
    from navigator.embeddings.encoders import load_tokenizer, query_input, token_counts
    from navigator.embeddings.score import encode_questions
    from navigator.retrieval import hybrid_pipeline, keywords
    from navigator.retrieval.rerankers import Reranker

    number = load_number()
    engine = keywords.FallbackBM25({c["id"]: passage(c) for c in chunks})
    ix = connect().index(name=cfg.INDEX_NAME)

    def count_tokens(texts: list[str]) -> list[int]:
        tokenizer = load_tokenizer("medcpt-query")
        return token_counts(tokenizer, [query_input("medcpt-query", t) for t in texts])

    return {
        "encode": encode_questions,
        "count_tokens": count_tokens,
        "load_vectors": lambda name: np.load(index.ROOT / name),
        "first_stage": lambda text, vector: hybrid_pipeline.first_stage(ix, text, vector, number),
        "keyword_scores": engine.scores,
        "load_reranker": Reranker,
    }


def run_heldout(rehearse: bool) -> int:
    """`heldout --rehearse`: the held-out scoring code on the main questions, both checks, a scratch record.

    Without `--rehearse` nothing runs: the held-out questions are opened by `python -m navigator.evaluation heldout-open`.
    """
    if not rehearse:
        print("Only `heldout --rehearse` exists here: the held-out questions are opened by `evaluation heldout-open`.")
        return 2
    from navigator.answer_key.key_loader import load_key
    from navigator.retrieval import heldout

    chunks = [json.loads(line) for line in (index.ROOT / index.CHUNKS_FILE).open(encoding="utf-8")]
    try:
        record = heldout.rehearse(load_key("main"), chunks, **heldout_services(chunks))
    except heldout.HeldOutError as error:
        print(f"STOP: {error}")
        return 2
    path = heldout.write_rehearsal(record)
    check_i, check_ii = record["check_frozen_lists"], record["check_live_lists"]
    print("check (i) frozen lists:", "PASSED" if check_i["passed"] else "FAILED")
    for line in check_i["embedding_comparison"] + check_i["pipeline"]:
        print("  ", line)
    print(
        "   judged ids equal:",
        check_i["judged_ids_equal"],
        "| bge-m3 vectors equal:",
        check_i["dense_question_vectors_equal"],
    )
    print("check (ii) live lists:", "PASSED" if check_ii["passed"] else "FAILED")
    print(
        f"   questions with differing lists: {check_ii['questions_with_differing_lists']}, unexplained:"
        f" {check_ii['unexplained']}, hits changed: {check_ii['hits_changed']}, untraced:"
        f" {check_ii['untraced_hit_changes']}"
    )
    print("held-out ids in the review maps:", record["heldout_ids_in_review_maps"])
    print("second-pass orders differing:", record["reranker_second_pass_orders_differing"])
    print(
        "REHEARSAL", "PASSED" if record["passed"] else "FAILED", f"- written: {path.relative_to(index.ROOT).as_posix()}"
    )
    return 0 if record["passed"] else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m navigator.retrieval")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("index", help="build the Pinecone index (run with --pilot first)")
    build.add_argument("--pilot", action="store_true", help="create the index and upload the first chunks only")
    terms = sub.add_parser("terms", help="keyword checks, then freeze the main questions' first-stage rankings")
    terms.add_argument(
        "--fallback-preview", action="store_true", help="check the fallback weights locally (writes scratch only)"
    )
    terms.add_argument("--fill", action="store_true", help="fill the reserved field with the fallback weights")
    terms.add_argument("--freeze", action="store_true", help="after a fill: re-run keyword parity, then freeze")
    seal = sub.add_parser("seal", help="write the retrieval seal (rules, inputs and code) before any score")
    seal.add_argument("--preview", action="store_true", help="write to results/scratch/ instead (replaceable)")
    sub.add_parser("score", help="score every setup on the main questions under the retrieval seal (writes once)")
    ask = sub.add_parser("ask", help="ranked passages with citations for one question (live index, local GPU)")
    ask.add_argument("question", help="the question, in quotes")
    ask.add_argument("--setup", help="a setup other than the one chosen under the seal (for comparison)")
    ask.add_argument("--answer", action="store_true", help="also write a cited answer from the passages")
    latency = sub.add_parser("latency", help="time the live first stage over the main questions")
    latency.add_argument("--record", help="write the timing record once to this path (default: scratch only)")
    checks = sub.add_parser("filters", help="the live filter checks (identity, leaks, own filter, empty matches)")
    checks.add_argument("--preview", action="store_true", help="offline: show the cases and counts, call nothing")
    held = sub.add_parser("heldout", help="the held-out scoring code; only --rehearse (main questions) exists")
    held.add_argument("--rehearse", action="store_true", help="run it on the main questions and check it")
    args = parser.parse_args(argv)
    if args.command == "heldout":
        return run_heldout(args.rehearse)
    if args.command == "filters":
        return run_filters(args.preview)
    if args.command == "ask":
        return run_ask(args.question, args.setup, args.answer)
    if args.command == "latency":
        return run_latency(args.record)
    if args.command == "score":
        return run_score_main()
    if args.command == "seal":
        return run_seal(args.preview)
    if args.command == "index":
        return run_pilot() if args.pilot else run_full()
    if args.command == "terms":
        if args.freeze:
            return run_freeze()
        if args.fill:
            return run_fill()
        return run_fallback_preview() if args.fallback_preview else run_terms()
    return 1


if __name__ == "__main__":
    sys.exit(main())
