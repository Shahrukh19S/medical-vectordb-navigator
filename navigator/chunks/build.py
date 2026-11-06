"""The full chunk build: all 500 articles into frozen chunks, every check on every chunk, a report, a fingerprint.

Order, each a stop that writes nothing:
1. the clean text on disk must be byte for byte the text the clean-text stage froze (its SHA-256 is read from that stage's committed
   report), so the chunks are cut from exactly the approved text;
2. the stop window must already be recorded (`results/chunk_window.json`): it was set before this run, from
   the 10 probe articles, so the total below is judged against a number nobody could fit to it;
3. every chunk passes every guarantee and per-model check (`run.chunk_and_check`);
4. the total lies inside the window, and at most 2 percent of chunks needed a token-window (whole-word) cut.
Only then are the two files written: `data/chunks/chunks.jsonl` (git-ignored: it is article text) and the
committed `results/chunk_report.json` (counts, ids and settings only).

The fingerprint follows the clean-text stage's pattern: SHA-256 of the chunk file, SHA-256 of the chunker settings (every
constant and rule that shapes a chunk, the model set and the library versions), and one over both. It never
covers derived counts, so it changes exactly when a chunk or a chunk-shaping setting changes.
"""

# hashlib: the fingerprint and the clean-text check
import hashlib

# json: read the clean-text report, the window and the manifest; serialise the chunk records
import json

# statistics: medians for the report
import statistics

# collections.Counter: per-group totals
from collections import Counter

# importlib.metadata.version: library versions in the settings (a tokenizer library change can change counts)
from importlib.metadata import version

# pathlib.Path: input and output locations
from pathlib import Path

# navigator: PROJECT_ROOT (the manifest lives at the repo root); records: the leak-scanning, no-overwrite writers
import navigator
from navigator import records
from navigator import sizing as sizes
from navigator.chunks import (
    BLOCK_JOINER,
    BODY_TOKENS,
    CHUNKS_DIR,
    HEADER_TOKENS,
    JOINED_TOKENS,
    LINE_JOINER,
    QUERY_TOKENS,
    RESULTS_DIR,
    SECTION_SEPARATOR,
    SHORT_TOKENS,
)
from navigator.chunks.audit import SHORT_FLAG_TOKENS, SYMBOL_SHARE, flag_summary
from navigator.chunks.header import LINE_BREAK, MORE, SPAN_SEPARATOR
from navigator.chunks.models import CANDIDATES
from navigator.chunks.run import WINDOW_FILE, Checked, Context, RunError, chunk_and_check, read_articles
from navigator.chunks.split import SENTENCE_GUARDS
from navigator.text import ARTICLES_FILE
from navigator.text import REPORT_FILE as TEXT_REPORT_FILE

CHUNKS_FILE = CHUNKS_DIR / "chunks.jsonl"
REPORT_FILE = RESULTS_DIR / "chunk_report.json"
MANIFEST_FILE = navigator.PROJECT_ROOT / "manifest" / "manifest.json"
MAX_WINDOW_CUT_SHARE = 0.02  # stop rule: more than 2 percent of chunks needing a whole-word cut

# Storage sizing inputs. The record builder (field list, names) is the indexing stage's to decide, so this list
# is a stated ASSUMPTION used only to size metadata: the fields a search filter or a citation is likely to need.
SIZING_METADATA_FIELDS = (
    "pmcid", "pmid", "doi", "title", "journal", "year", "topic", "bucket", "licence_family", "licence_version",
)  # fmt: skip
CHUNK_METADATA_FIELDS = ("path", "order")  # taken from the chunk itself
ID_BYTES = 32  # the chunk ID: 32 hex characters
METADATA_LIMIT_BYTES = 40 * 1024  # Pinecone's per-record metadata limit (40 KB)


def frozen_text() -> dict:
    """The clean-text stage's frozen fingerprint, as committed in its report."""
    return json.loads(Path(TEXT_REPORT_FILE).read_text(encoding="utf-8"))["frozen"]


def check_clean_text(articles_file: Path = ARTICLES_FILE) -> str:
    """The clean text's SHA-256, after checking it is the one the clean-text stage froze (a stop if not)."""
    actual = hashlib.sha256(articles_file.read_bytes()).hexdigest()
    expected = frozen_text()["articles_jsonl_sha256"]
    if actual != expected:
        raise RunError(f"clean text changed since it was frozen: {actual[:12]} is not {expected[:12]}")
    return actual


def chunker_settings(context: Context) -> dict:
    """Everything that shapes a chunk, so the fingerprint changes whenever any of it does."""
    return {
        "clean_text_fingerprint": frozen_text()["fingerprint"],
        "budgets": {
            "body": BODY_TOKENS,
            "header": HEADER_TOKENS,
            "joined_with_specials": JOINED_TOKENS,
            "query": QUERY_TOKENS,
            "short": SHORT_TOKENS,
        },
        "short_tails": "counted, never merged",
        "joiners": {"block": BLOCK_JOINER, "line": LINE_JOINER, "section_path": SECTION_SEPARATOR},
        "header": {
            "layout": "title, line break, section line",
            "line_break": LINE_BREAK,
            "span_separator": SPAN_SEPARATOR,
            "more": MORE,
            "cut_order": "later sub-sections, first sub-section, top-level section; title cut only alone over",
        },
        "id": "sha256 over compact JSON [pmcid, path, body(, occurrence)], UTF-8, first 32 hex",
        "split_order": "block, lines, sentences, token window; greedy packing re-counted on the joined slice",
        "sentence_guards": sorted(SENTENCE_GUARDS),
        "models": [
            {
                "key": spec.key,
                "repo": spec.repo_id,
                "revision": spec.revision,
                "input_form": spec.input_form,
                "limit": context.limits[spec.key],
            }
            for spec in CANDIDATES
        ],
        "binding": sorted(check.key for check in context.checks if check.binds),
        "libraries": {name: version(name) for name in ("tokenizers", "transformers")},
    }


def chunks_jsonl(checked: Checked) -> str:
    """One JSON line per chunk (keys sorted), with each model's real-input token count."""
    lines = []
    for chunk, tokens in zip(checked.chunks, checked.tokens, strict=True):
        record = chunk.record() | {"tokens": tokens}
        lines.append(json.dumps(record, sort_keys=True, ensure_ascii=False))
    return "".join(line + "\n" for line in lines)


def fingerprint(jsonl: str, settings: dict) -> dict:
    data = hashlib.sha256(jsonl.encode("utf-8")).hexdigest()
    rules = hashlib.sha256(records.serialise(settings).encode("utf-8")).hexdigest()
    return {
        "chunks_jsonl_sha256": data,
        "settings_sha256": rules,
        "fingerprint": hashlib.sha256(f"{data} {rules}".encode()).hexdigest(),
    }


def sizing(chunks: list, manifest: dict) -> dict:
    """Pinecone storage and write units at each candidate vector size, from the MEASURED chunk sizes.

    Text stored per record is the header, blank line and body (what is embedded and shown). Metadata is the
    stated field list serialised as compact JSON, nulls left out. Rows use the mean sizes (totals); the largest
    record and the largest metadata are reported too, the latter against Pinecone's per-record limit.
    """
    text_bytes, meta_bytes = [], []
    for chunk in chunks:
        text_bytes.append(len((chunk.header + BLOCK_JOINER + chunk.body).encode("utf-8")))
        article = manifest[chunk.pmcid]
        fields = {name: article.get(name) for name in SIZING_METADATA_FIELDS}
        fields |= {"path": chunk.path, "order": chunk.order}
        compact = json.dumps(
            {k: v for k, v in fields.items() if v is not None}, ensure_ascii=False, separators=(",", ":")
        )
        meta_bytes.append(len(compact.encode("utf-8")))
    mean_text, mean_meta = round(statistics.mean(text_bytes)), round(statistics.mean(meta_bytes))
    return {
        "status": "INFERRED from measured chunk sizes; the metadata field list is an assumption until indexing",
        "metadata_fields": [*SIZING_METADATA_FIELDS, *CHUNK_METADATA_FIELDS],
        "text_bytes": spread(text_bytes),
        "metadata_bytes": spread(meta_bytes),
        "id_bytes": ID_BYTES,
        "sparse_values": "not counted (a keyword vector, if the index adds one, is sized at indexing)",
        "metadata_limit_bytes": METADATA_LIMIT_BYTES,
        "largest_metadata_within_limit": max(meta_bytes) <= METADATA_LIMIT_BYTES,
        "rows_at_mean_sizes": sizes.fit_table(
            len(chunks), text_bytes=mean_text, metadata_bytes=mean_meta, id_bytes=ID_BYTES
        ),
        "largest_record_bytes": {
            d: sizes.record_bytes(d, text_bytes=max(text_bytes), metadata_bytes=max(meta_bytes), id_bytes=ID_BYTES)
            for d in sizes.CANDIDATE_DIMENSIONS
        },
    }


def spread(values: list[int]) -> dict:
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
        "mean": round(statistics.mean(values), 1),
    }


def build_report(checked: Checked, articles: list[dict], window: dict, context: Context, frozen: dict) -> dict:
    """The committed report: counts, distributions, every confirm-at number, and the fingerprint."""
    total, tally = len(checked.chunks), checked.tally
    per_article = Counter(chunk.pmcid for chunk in checked.chunks)
    manifest = {a["pmcid"]: a for a in json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))["articles"]}
    by_topic, by_bucket = Counter(), Counter()
    for pmcid, n in per_article.items():
        by_topic[manifest[pmcid]["topic"]] += n
        by_bucket[manifest[pmcid]["bucket"]] += n
    window_cut = tally["chunks with a token-window piece"]
    short = sum(n < SHORT_TOKENS for n in checked.body_tokens)
    return {
        "articles": len(articles),
        "chunks": total,
        "window": {
            "expected": window["expected_total"],
            "allowed": window["window"],
            "total_inside": True,
            "total_vs_expected_percent": round(100 * (total - window["expected_total"]) / window["expected_total"], 2),
        },
        "chunks_per_article": spread(list(per_article.values())),
        "chunks_by_topic": dict(sorted(by_topic.items())),
        "chunks_by_bucket": dict(sorted(by_bucket.items())),
        "body_tokens_counting_rule": spread(checked.body_tokens),
        "header_tokens_counting_rule": spread(checked.header_tokens),
        "real_input_tokens_per_model": {
            check.key: spread([t[check.key] for t in checked.tokens]) for check in context.checks
        },
        "limits": {
            check.key: {
                "limit": check.limit,
                "source": context.limit_sources.get(check.key, "unknown"),
                "binds": check.binds,
                "specials": check.specials,
            }
            for check in context.checks
        },
        "over_own_limit_per_model": {check.key: 0 for check in context.checks},  # fit_all stops on any
        "smallest_headroom_per_model": checked.headroom,
        "highest_body_count_by_tokenizer": {
            k.split(": ", 1)[1]: v for k, v in sorted(tally.items()) if k.startswith("highest body count")
        },
        "join_adds_tokens_per_tokenizer": {
            k.split(": ", 1)[1]: v for k, v in sorted(tally.items()) if k.startswith("join adds tokens")
        },
        "pieces": {kind: tally[kind] for kind in ("block", "line", "sentence", "window")},
        "blocks_over_budget": tally["blocks over the budget"],
        "chunks_with_token_window_piece": {
            "count": window_cut,
            "share": round(window_cut / total, 5),
            "stop_above": MAX_WINDOW_CUT_SHARE,
        },
        "cuts_inside_a_block": tally["cuts inside a block"],
        "short_chunks": {
            "under_short_tokens": short,
            "section_tails": tally["short chunks: a section tail"],
            "whole_sections": tally["short chunks: a whole section"],
        },
        "headers": {
            "shortened": tally["shortened headers"],
            "share": round(tally["shortened headers"] / total, 4),
            "cut_titles": tally["cut titles"],
        },
        "repeated_bodies": tally["repeated bodies"],
        "sizing": sizing(checked.chunks, manifest),
        "flags": {
            "thresholds": {"short_tokens": SHORT_FLAG_TOKENS, "digit_or_symbol_share": SYMBOL_SHARE},
            **flag_summary(checked.chunks, checked.body_tokens, articles)[0],
        },
        "input_string": "header, blank line, body (the single text and the reranker passage); MedCPT gets [header, body]",
        "frozen": frozen,
    }


def build(context: Context, articles_file: Path = ARTICLES_FILE) -> tuple[str, dict]:
    """Run every stop, then return the chunk file's text and the report (nothing is written here)."""
    check_clean_text(articles_file)
    if not WINDOW_FILE.exists():
        raise RunError(f"{WINDOW_FILE.name} is missing: the window must be recorded before the full run")
    window = json.loads(WINDOW_FILE.read_text(encoding="utf-8"))
    articles = read_articles(articles_file)
    checked = chunk_and_check(articles, context)
    total = len(checked.chunks)
    low, high = window["window"]
    if not low <= total <= high:
        raise RunError(f"total {total} is outside the pre-registered window {low} to {high}")
    window_cut = checked.tally["chunks with a token-window piece"]
    if window_cut > MAX_WINDOW_CUT_SHARE * total:
        raise RunError(f"{window_cut} of {total} chunks needed a whole-word cut, over {MAX_WINDOW_CUT_SHARE:.0%}")
    jsonl = chunks_jsonl(checked)
    frozen = fingerprint(jsonl, chunker_settings(context))
    return jsonl, build_report(checked, articles, window, context, frozen)


def write(jsonl: str, report: dict, overwrite: bool, out: Path | None = None) -> tuple[Path, Path]:
    """Write both files (to `out` for the freeze re-run); both are checked before either is written."""
    chunks_file = out / CHUNKS_FILE.name if out else CHUNKS_FILE
    report_file = out / REPORT_FILE.name if out else REPORT_FILE
    for path in (chunks_file, report_file):
        if path.exists() and not overwrite:
            raise RunError(f"{path.name} already exists; pass --overwrite to replace it")
    records.write_text(jsonl, chunks_file, overwrite, RunError)
    records.write_record(report, report_file, overwrite)
    return chunks_file, report_file
