"""The gate's committed outputs and the report computed from them.

Files written to the output folder (default `manifest/`, or `gate --out <dir>` for the reproducibility check):
- `manifest.json`: the rules in force (snapshot date, queries, seed, quotas, settings, pool SHA-256) and one
  entry per included article. No wall-clock time anywhere, so a second run from the cache gives the same bytes.
- `exclusions.csv`: every examined article that was left out, with its one reason and a short detail.
- `ATTRIBUTION.md`: one line per article (authors, title, journal, year, licence, link), as CC licences require.

The report (`results/corpus_gate.json`) is COMPUTED FROM those files plus the gate's run facts (date, call
counts, the licence comparison counters), never typed by hand, so every number in it can be re-derived.
"""

# csv, io: exclusions.csv built in memory, then written through the shared writer (leak scan, no overwrite)
import csv
import io

# statistics: median body length
import statistics

# collections.Counter: counts per topic, bucket, licence and reason
from collections import Counter

# dataclasses.asdict: the bucket settings as plain data in the manifest
from dataclasses import asdict

# pathlib: output paths
from pathlib import Path

# project modules
from navigator import records
from navigator.corpus import gate, licences, sample, sources, topics

EXCLUSION_FIELDS = ("pmcid", "topic", "bucket", "reason", "detail")

# ESTIMATED chunk range as an early warning (the real count is measured when the text is chunked): the
# planned chunk size is 384 tokens, and English biomedical text runs at roughly 1.3 to 1.6 tokens per word
# (INFERRED, typical for subword tokenizers on technical prose; the chunking stage measures it exactly).
CHUNK_TOKENS = 384
TOKENS_PER_WORD = (1.3, 1.6)


def build_manifest(result: gate.GateResult, pool_meta: dict) -> dict:
    """The manifest: rules in force plus the included articles sorted by PMCID."""
    articles = sorted(result.included, key=lambda a: sources.pmcid_key(a["pmcid"]))
    counts = Counter((a["topic"], a["bucket"]) for a in articles)
    return {
        "snapshot_date_utc": pool_meta["snapshot_date_utc"],
        "pool_sha256": pool_meta["sha256"],
        "queries": {topic: info["query"] for topic, info in pool_meta["topics"].items()},
        "rules": {
            "seed": sample.SEED,
            "reserve": sample.RESERVE,
            "reserve_extension": "if a bucket's draw cannot fill its quota, the rest of that bucket is examined "
            "in a second seeded order; never another bucket",
            "quotas_per_topic": sample.QUOTAS,
            "bucket_settings": asdict(sample.SETTINGS),
            "allowed_licence_families": sorted(licences.ALLOWED_FAMILIES),
            "min_body_words": gate.MIN_BODY_WORDS,
            "pmc_version_rule": "highest version in the PMC Cloud bucket",
            "xml_licence_order": ["ali:license_ref", "license@xlink:href", "license-p/ext-link"],
            "exclusion_reasons": list(gate.REASONS),
        },
        "complete": not result.shortfalls,
        "counts": {
            topic: {bucket: counts.get((topic, bucket), 0) for bucket in sample.QUOTAS} for topic in topics.TOPIC_TERMS
        },
        "articles": articles,
    }


def exclusions_csv(result: gate.GateResult) -> str:
    """exclusions.csv text, sorted by PMCID (LF line endings, so the bytes are the same on every platform)."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=EXCLUSION_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in sorted(result.excluded, key=lambda r: sources.pmcid_key(r["pmcid"])):
        writer.writerow({k: row[k] for k in EXCLUSION_FIELDS})
    return buffer.getvalue()


def attribution_md(manifest: dict) -> str:
    """ATTRIBUTION.md: one line per article, in manifest order."""
    lines = [
        "# Attribution",
        "",
        "The corpus is built from these open-access articles in PubMed Central. Each one is used under the",
        "Creative Commons licence named on its line; the link leads to the article and its licence statement.",
        "",
    ]
    for article in manifest["articles"]:
        a = article["attribution"]
        authors = (a["authors"] or "Authors not listed").rstrip(".")
        title = (a["title"] or "").rstrip(".")
        lines.append(f"- {authors}. {title}. {a['journal']}. {a['year']}. {a['licence']}. {a['pmc_url']}")
    return "\n".join(lines) + "\n"


def write_outputs(result: gate.GateResult, pool_meta: dict, out_dir: Path, overwrite: bool) -> dict:
    """Write the three files (each leak-scanned, none overwritten without `overwrite`); return the manifest."""
    manifest = build_manifest(result, pool_meta)
    records.write_record(manifest, out_dir / "manifest.json", overwrite)
    records.write_text(exclusions_csv(result), out_dir / "exclusions.csv", overwrite)
    records.write_text(attribution_md(manifest), out_dir / "ATTRIBUTION.md", overwrite)
    return manifest


def read_exclusions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def compute_report(manifest: dict, exclusions: list[dict], run_facts: dict) -> dict:
    """Every report number, computed from the manifest, the exclusions and the gate's run facts."""
    articles = manifest["articles"]
    n = len(articles)
    counters = run_facts.get("counters", {})
    words = sorted(a["body_words"] for a in articles)
    low = [max(1, round(w * TOKENS_PER_WORD[0] / CHUNK_TOKENS)) for w in words]
    high = [max(1, round(w * TOKENS_PER_WORD[1] / CHUNK_TOKENS)) for w in words]
    reasons = Counter(row["reason"] for row in exclusions)
    xml_compared = counters.get("xml_licence_compared", 0)
    return {
        "run_date_utc": run_facts.get("run_date_utc"),
        "network_calls_per_host": run_facts.get("network_calls_per_host"),
        "seconds": run_facts.get("seconds"),
        "request_timing_per_host": run_facts.get("request_timing_per_host"),
        "complete": manifest["complete"],
        "shortfalls": run_facts.get("shortfalls", []),
        "included": n,
        "included_per_topic": dict(Counter(a["topic"] for a in articles)),
        "included_per_topic_and_bucket": manifest["counts"],
        "licence_families": dict(Counter(a["licence_family"] for a in articles)),
        "cc_by_sa_share": _share(sum(a["licence_family"] == "cc-by-sa" for a in articles), n),
        "unspecified_share": _share(sum(a["bucket"] == "unspecified" for a in articles), n),
        "examined": counters.get("examined"),
        "excluded": len(exclusions),
        "exclusions_per_reason": {reason: reasons.get(reason, 0) for reason in gate.REASONS},
        "licence_agreement_europe_pmc_vs_ncbi": {
            "compared": counters.get("licence_compared_europe_pmc_vs_ncbi", 0),
            "agreed": counters.get("licence_agreed_europe_pmc_vs_ncbi", 0),
            "rate": _share(
                counters.get("licence_agreed_europe_pmc_vs_ncbi", 0),
                counters.get("licence_compared_europe_pmc_vs_ncbi", 0),
            ),
        },
        "xml_licence": {
            "compared": xml_compared,
            "disagreed": reasons.get("xml_licence_disagree", 0),
            "forms_seen": {k.split(":", 1)[1]: v for k, v in counters.items() if k.startswith("xml_licence_form:")},
            "version_found_share_of_included": _share(sum(a["licence_version"] is not None for a in articles), n),
        },
        "field_coverage_of_included": {
            name: _share(sum(bool(get(a)) for a in articles), n)
            for name, get in (
                ("pmid", lambda a: a["pmid"]),
                ("doi", lambda a: a["doi"]),
                ("journal", lambda a: a["journal"]),
                ("year", lambda a: a["year"]),
                ("authors", lambda a: a["attribution"]["authors"]),
                ("licence_url", lambda a: a["licence_url"]),
            )
        },
        "bucket_core_differs_from_pool": counters.get("bucket_core_differs", 0),
        "core_lookup": {"batched": counters.get("core_batched", 0), "fallback": counters.get("core_fallback", 0)},
        "body_words": {
            "min": words[0] if words else None,
            "median": statistics.median(words) if words else None,
            "mean": round(statistics.fmean(words)) if words else None,
            "max": words[-1] if words else None,
            "total": sum(words),
        },
        "chunk_estimate_ESTIMATED": {
            "chunk_tokens": CHUNK_TOKENS,
            "tokens_per_word_assumed": list(TOKENS_PER_WORD),
            "total_range": [sum(low), sum(high)],
            "per_article_median_range": [statistics.median(low), statistics.median(high)] if words else None,
            "note": "early warning only; the real count is measured at chunking time with the chosen tokenizer",
        },
    }


def print_report(report: dict) -> str:
    """A short printed form of the report."""
    lines = [
        (
            f"gate {report['run_date_utc']}: {report['included']} included, {report['excluded']} excluded "
            f"of {report['examined']} examined; complete={report['complete']}"
        ),
        f"  per topic and bucket: {report['included_per_topic_and_bucket']}",
        f"  licences: {report['licence_families']}; CC BY-SA share {report['cc_by_sa_share']}",
        f"  Europe PMC vs NCBI licence agreement: {report['licence_agreement_europe_pmc_vs_ncbi']}",
        f"  XML licence: {report['xml_licence']}",
        f"  exclusions: { {k: v for k, v in report['exclusions_per_reason'].items() if v} }",
        f"  field coverage: {report['field_coverage_of_included']}",
        f"  body words: {report['body_words']}",
        f"  chunks (ESTIMATED): {report['chunk_estimate_ESTIMATED']['total_range']}",
        f"  network calls: {report['network_calls_per_host']}; seconds {report['seconds']}",
    ]
    if report["shortfalls"]:
        lines.append(f"  SHORTFALLS: {report['shortfalls']}")
    return "\n".join(lines)
