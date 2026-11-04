"""The pool snapshot: every candidate for each topic from Europe PMC search, frozen to disk and sorted.

Why freeze: Europe PMC adds and re-indexes articles every day, so "the same query" gives a different list
tomorrow. The sample (next stage) is drawn from this file, never from a live query, and the file's SHA-256
goes into the manifest, so anyone can tell whether a later run used the same pool.

Why sort: the order a search service returns results in is not a promise (it can change between runs, or
between pages of one run). Sorting by PMCID before anything reads the pool makes the seeded sample depend
only on WHICH articles are in it.

How: one cursorMark walk per topic over `lite` results (1,000 per page, the MEASURED maximum). `lite`
carries the title, the source and the publication types, which is all the overlap rule and the bucket
rule need; it carries no licence, so the licence mix comes from small count-only queries instead.

Outputs:
- `data/pool/pool.json` (git-ignored): the sorted records, the queries, hit counts and the snapshot date;
- `data/runs/pool_runN.json` (git-ignored): the summary the bucket settings were chosen from, call counts, timings.
"""

# hashlib: the pool file's SHA-256, recorded in the run record now and in the manifest later
import hashlib

# sys: progress lines go to stderr, keeping stdout for the summary
import sys

# collections.Counter: counts per topic, category and type
from collections import Counter

# datetime: the snapshot date
from datetime import UTC, datetime

# pathlib: output paths
from pathlib import Path

# project modules: the shared writer, the folders, the bucket rule, the search client, the topics
from navigator import records
from navigator.corpus import POOL_DIR, buckets, next_run_path, sources, topics
from navigator.corpus.fetch import Fetcher

POOL_FILE = POOL_DIR / "pool.json"
PAGE_SIZE = 1000  # Europe PMC's maximum (MEASURED 2026-11-04: 1,001 returns nothing)

# Licence spellings for the count-only licence mix. The last four are NOT allowed; they are counted to check
# whether the phrase query LICENSE:"cc by" also matches them (a phrase can match inside a longer licence name).
LICENCE_MIX = ("cc by", "cc by-sa", "cc0", "cc by-nc", "cc by-nc-sa", "cc by-nc-nd", "cc by-nd")


def slim_record(result: dict) -> dict:
    """The lite fields the pool keeps (no authors, no abstract: the pool needs only these)."""
    return {
        "pmcid": result.get("pmcid"),
        "source": result.get("source"),
        "title": result.get("title"),
        "pub_types": result.get("pubType"),
        "pub_year": result.get("pubYear"),
    }


def collect_topic(fetcher: Fetcher, topic: str, page_size: int = PAGE_SIZE, progress: bool = False) -> dict:
    """Walk every page of one topic's query; return its slim records and paging facts."""
    query = topics.topic_query(topic)
    cursor, pages, hit_count = "*", 0, None
    slim: list[dict] = []
    while True:
        page = sources.search(fetcher, query, result_type="lite", page_size=page_size, cursor=cursor)
        pages += 1
        if hit_count is None:
            hit_count = page.get("hitCount")
        results = page.get("resultList", {}).get("result", [])
        slim.extend(slim_record(result) for result in results)
        if progress:
            print(f"  {topic}: page {pages}, {len(slim)} of {hit_count}", file=sys.stderr, flush=True)
        next_cursor = page.get("nextCursorMark")
        # The walk ends on an empty page or when the cursor stops moving (Europe PMC's end-of-results signal).
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return {"query": query, "hit_count": hit_count, "pages": pages, "records": slim}


def merge_topics(per_topic: dict[str, dict]) -> tuple[list[dict], dict]:
    """One record per PMCID across topics, sorted by PMCID, each assigned one topic (overlap rule); plus merge facts."""
    merged: dict[str, dict] = {}
    facts = {"missing_pmcid": 0, "duplicates_within_topic": Counter()}
    for topic, walk in per_topic.items():
        seen: set[str] = set()
        for record in walk["records"]:
            pmcid = record["pmcid"]
            if not pmcid:
                facts["missing_pmcid"] += 1
                continue
            if pmcid in seen:
                facts["duplicates_within_topic"][topic] += 1
                continue
            seen.add(pmcid)
            if pmcid in merged:
                merged[pmcid]["topics"].append(topic)
            else:
                merged[pmcid] = {**record, "topics": [topic]}
    rule_used = Counter()
    for record in merged.values():
        record["topics"].sort()
        if len(record["topics"]) == 1:
            record["topic"], record["topic_rule"] = record["topics"][0], "one-pool"
        else:
            named = topics.title_names(record["title"])
            record["topic"] = topics.assign_topic(record["title"])
            record["topic_rule"] = "title" if len(named) == 1 else "tie-break"
        rule_used[record["topic_rule"]] += 1
        # No bucket or category is stored: the pool holds only what Europe PMC returned plus the topic, so its
        # SHA-256 does not change when the bucket rule's settings are decided.
    facts["topic_rule"] = dict(rule_used)
    facts["duplicates_within_topic"] = dict(facts["duplicates_within_topic"])
    return [merged[k] for k in sorted(merged, key=sources.pmcid_key)], facts


def licence_mix(fetcher: Fetcher) -> dict[str, dict[str, int | None]]:
    """Count-only queries: hits per licence per topic, with every other pool filter unchanged."""
    mix: dict[str, dict[str, int | None]] = {}
    clause = '(LICENSE:"cc by" OR LICENSE:"cc by-sa" OR LICENSE:"cc0")'
    for topic in topics.TOPIC_TERMS:
        query = topics.topic_query(topic)
        if clause not in query:  # a real check, not an assert (asserts vanish under python -O)
            raise ValueError("the licence clause in topics.COMMON_FILTERS changed; update licence_mix")
        mix[topic] = {}
        for licence in LICENCE_MIX:
            page = sources.search(fetcher, query.replace(clause, f'LICENSE:"{licence}"'), "idlist", page_size=1)
            mix[topic][licence] = page.get("hitCount")
    return mix


def summarise(pool_records: list[dict]) -> dict:
    """The counts the bucket settings are chosen from: per assigned topic, by category and by bucket under each setting."""
    by_topic: dict[str, dict] = {}
    for topic in topics.TOPIC_TERMS:
        mine = [r for r in pool_records if r["topic"] == topic]
        settings_views = {
            "pubmed_only": buckets.BucketSettings(
                publisher_types_count=False, drop_commentary=False, drop_preprints=False
            ),
            "publisher_counts": buckets.BucketSettings(
                publisher_types_count=True, drop_commentary=False, drop_preprints=False
            ),
        }
        by_topic[topic] = {
            "assigned": len(mine),
            "category": dict(Counter(buckets.classify(r["pub_types"]) for r in mine).most_common()),
            "bucket_commentary_and_preprints_kept": {
                name: dict(Counter(buckets.bucket_for(r["pub_types"], s) for r in mine).most_common())
                for name, s in settings_views.items()
            },
            "labelled_commentary": sum("commentary" in buckets.categories(r["pub_types"]) for r in mine),
            "labelled_preprint": sum("preprint" in buckets.categories(r["pub_types"]) for r in mine),
            "source": dict(Counter(r["source"] for r in mine).most_common()),
        }
    type_counts = Counter(t for r in pool_records for t in buckets.split_types(r["pub_types"]))
    unknown = {t: n for t, n in type_counts.most_common() if t not in buckets.known_types()}
    return {
        "records": len(pool_records),
        "in_both_pools": sum(len(r["topics"]) > 1 for r in pool_records),
        "by_topic": by_topic,
        "type_counts": dict(type_counts.most_common()),
        "unknown_types": unknown,
        "preprint_source_records": sum(r["source"] == "PPR" for r in pool_records),
    }


def build_pool(fetcher: Fetcher, overwrite: bool, progress: bool = True) -> tuple[dict, Path, str]:
    """Walk both topics, merge, sort, write `data/pool/pool.json`; return the pool, its path and SHA-256."""
    per_topic = {topic: collect_topic(fetcher, topic, progress=progress) for topic in topics.TOPIC_TERMS}
    pool_records, facts = merge_topics(per_topic)
    pool = {
        "snapshot_date_utc": datetime.now(UTC).strftime("%Y-%m-%d"),
        "page_size": PAGE_SIZE,
        "topics": {
            topic: {
                "query": walk["query"],
                "hit_count": walk["hit_count"],
                "pages": walk["pages"],
                "collected": len(walk["records"]),
            }
            for topic, walk in per_topic.items()
        },
        "merge": facts,
        "records": pool_records,
    }
    text = records.serialise(pool)
    records.write_text(text, POOL_FILE, overwrite=overwrite)
    return pool, POOL_FILE, hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_pool(fetcher: Fetcher, overwrite: bool) -> tuple[dict, Path]:
    """The `pool` command: snapshot, licence mix, summary; write the private run record."""
    pool, path, sha256 = build_pool(fetcher, overwrite)
    record = {
        "snapshot_date_utc": pool["snapshot_date_utc"],
        "pool_file": "data/pool/" + path.name,
        "pool_sha256": sha256,
        "topics": pool["topics"],
        "merge": pool["merge"],
        "licence_mix_hit_counts": licence_mix(fetcher),
        "summary": summarise(pool["records"]),
        "network_calls_per_host": fetcher.network_calls,
        "request_timing_per_host": fetcher.timing_summary(),
    }
    run_path = next_run_path("pool")
    records.write_record(record, run_path, overwrite=False)
    return record, run_path


def print_summary(record: dict) -> str:
    """A short printed report (the run record holds the detail)."""
    s = record["summary"]
    lines = [f"pool {record['snapshot_date_utc']}: {s['records']} unique articles, {s['in_both_pools']} in both pools"]
    for topic, info in record["topics"].items():
        lines.append(f"  {topic}: hitCount {info['hit_count']}, collected {info['collected']} in {info['pages']} pages")
    lines.append(f"  overlap settled by: {record['merge']['topic_rule']}")
    for topic, info in s["by_topic"].items():
        lines.append(f"  {topic}: {info['assigned']} assigned")
        for view, counts in info["bucket_commentary_and_preprints_kept"].items():
            lines.append(f"    buckets ({view}): {counts}")
        lines.append(
            f"    commentary-labelled {info['labelled_commentary']}, preprint-labelled {info['labelled_preprint']}"
        )
    lines.append(f"  licence mix: {record['licence_mix_hit_counts']}")
    lines.append(f"  unknown types: {len(s['unknown_types'])}; preprint-source records: {s['preprint_source_records']}")
    lines.append(f"  pool sha256: {record['pool_sha256']}")
    lines.append(f"  network calls: {record['network_calls_per_host']}")
    return "\n".join(lines)
