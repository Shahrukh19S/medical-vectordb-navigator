"""The probe: a handful of articles end to end, recording which field arrives from which service.

Why a probe before any bulk run: every later step assumes facts about two outside services (field names,
licence spellings, version layout, page-size limit). The probe checks those assumptions on real responses
first, so a wrong one costs a few requests instead of a whole pool run.

Articles probed:
- three fixed PMCIDs with known traits: PMC176545 (a 2003 PLoS article), PMC10009416 (licence
  in an `ali:license_ref`), PMC11370360 (two versions; PMC Cloud README);
- the first result of each topic's pool query (so the real query shape is exercised).
Plus two page-size checks (1,000 and 1,001) on one topic query, since the 1,000 maximum is forum-sourced.

Outputs: a run record in `data/runs/` (git-ignored) and, with `--fixtures`, small trimmed test
fixtures in `tests/fixtures/` (only the fields the code reads; the licence block of the XML, never the body or
any author contact detail; each file passes the leak scan before it is written).
"""

# xml.etree.ElementTree: trim the XML fixture down to its <permissions> block
import xml.etree.ElementTree as ET

# datetime: the run date in the record
from datetime import UTC, datetime

# pathlib: output paths
from pathlib import Path

# navigator: PROJECT_ROOT for the private runs folder and the fixtures folder
import navigator

# project modules: the shared writer, the fetcher, the two services, the readers, the topics
from navigator import records
from navigator.corpus import CACHE_DIR, jats, licences, next_run_path, sources, topics
from navigator.corpus.fetch import Fetcher, FetchError

FIXED_PMCIDS = ("PMC176545", "PMC10009416", "PMC11370360")
FIXTURES_DIR = navigator.PROJECT_ROOT / "tests" / "fixtures"

# The core fields the gate reads (fixtures keep only these; authorList is dropped: it carries ORCIDs).
CORE_FIELDS = (
    "pmcid",
    "pmid",
    "doi",
    "title",
    "authorString",
    "pubYear",
    "journalInfo",
    "pubTypeList",
    "license",
    "language",
)
# The NCBI fields the probe records and the fixtures keep (the gate reads license_code, is_retracted,
# is_historical_ocr and xml_url).
NCBI_FIELDS = (
    "pmcid",
    "version",
    "pmid",
    "license_code",
    "is_retracted",
    "is_historical_ocr",
    "is_manuscript",
    "xml_url",
)


def trim_xml_to_permissions(xml_bytes: bytes) -> bytes:
    """A minimal JATS document holding only the article's <permissions> block (no body, no authors)."""
    root = ET.fromstring(xml_bytes)  # PMC XML; no external entities are resolved
    permissions = root.find(".//front//permissions")
    article = ET.Element("article")
    meta = ET.SubElement(ET.SubElement(article, "front"), "article-meta")
    if permissions is not None:
        meta.append(permissions)
    return ET.tostring(article, encoding="utf-8")


def probe_article(fetcher: Fetcher, pmcid: str, core: dict | None) -> dict:
    """Run every route for one article and record what each returned."""
    entry: dict = {"pmcid": pmcid, "core_found": core is not None}
    if core:
        entry["core"] = {
            "fields_present": sorted(k for k in CORE_FIELDS if core.get(k) not in (None, "", [], {})),
            "pmid": core.get("pmid"),
            "pubYear": core.get("pubYear"),
            "license": core.get("license"),
            "language": core.get("language"),
            "pubTypeList": core.get("pubTypeList"),
            "journal": ((core.get("journalInfo") or {}).get("journal") or {}).get("title"),  # a null journal too
            "licence_family": licences.family_from_code(core.get("license")),
        }
    try:
        versions = sources.list_versions(fetcher, pmcid)
    except FetchError as exc:
        entry["versions_error"] = str(exc.status)
        return entry
    entry["versions"] = versions
    if not versions:
        return entry
    version = max(versions)  # the rule the gate uses: highest version
    entry["version_used"] = version
    try:
        ncbi = sources.article_json(fetcher, pmcid, version)
        xml_bytes = sources.article_xml(fetcher, pmcid, version)
    except FetchError as exc:
        entry["ncbi_error"] = str(exc.status)
        return entry
    entry["ncbi"] = {k: ncbi.get(k) for k in NCBI_FIELDS if k != "xml_url"}
    entry["ncbi"]["licence_family"] = licences.family_from_code(ncbi.get("license_code"))
    entry["ncbi"]["xml_md5_published"] = sources.md5_from_xml_url(ncbi.get("xml_url")) is not None
    facts = jats.read_jats(xml_bytes)
    family, lic_version = licences.family_and_version_from_url(facts.licence_url)
    entry["xml"] = {
        "bytes": len(xml_bytes),
        "licence_form": facts.licence_form,
        "licence_url": facts.licence_url,
        "licence_family": family,
        "licence_version": lic_version,
        "body_words": facts.body_words,
        "email_elements": xml_bytes.count(b"<email"),  # a count only, never the addresses
    }
    entry["_raw"] = {"core": core, "ncbi": ncbi, "xml": xml_bytes}  # for fixtures; removed before the record
    return entry


def write_fixtures(entries: list[dict]) -> list[str]:
    """Write trimmed, leak-scanned fixtures for each fully probed article; return the file names written."""
    written = []
    for entry in entries:
        raw = entry.get("_raw")
        if not raw:
            continue
        pmcid = entry["pmcid"]
        note = f"Trimmed from {pmcid}, open-access article under {entry['xml'].get('licence_url') or 'its CC licence'}."
        core = {k: raw["core"].get(k) for k in CORE_FIELDS} if raw["core"] else None
        ncbi = {k: raw["ncbi"].get(k) for k in NCBI_FIELDS}
        payload = {"_note": note, "core": core, "ncbi": ncbi}
        records.write_text(records.serialise(payload), FIXTURES_DIR / f"{pmcid}.json", overwrite=True)
        records.write_text(
            trim_xml_to_permissions(raw["xml"]).decode("utf-8") + "\n",
            FIXTURES_DIR / f"{pmcid}.permissions.xml",
            overwrite=True,
        )
        written += [f"{pmcid}.json", f"{pmcid}.permissions.xml"]
    return written


def run_probe(fetcher: Fetcher, with_fixtures: bool) -> tuple[dict, Path]:
    """Probe the fixed and per-topic articles, check page sizes, write the private run record."""
    pmcids = list(FIXED_PMCIDS)
    topic_first = {}
    for topic in topics.TOPIC_TERMS:
        page = sources.search(fetcher, topics.topic_query(topic), result_type="lite", page_size=1)
        first = (page.get("resultList", {}).get("result") or [{}])[0]
        topic_first[topic] = {"hitCount": page.get("hitCount"), "first_pmcid": first.get("pmcid")}
        if first.get("pmcid"):
            pmcids.append(first["pmcid"])
    page_size_check = {}
    for size in (1000, 1001):
        page = sources.search(fetcher, topics.topic_query("fatty-liver-disease"), result_type="idlist", page_size=size)
        page_size_check[str(size)] = {
            "returned": len(page.get("resultList", {}).get("result", [])),
            "hitCount": page.get("hitCount"),
            "has_nextCursorMark": "nextCursorMark" in page,
        }
    core_stats: dict = {}
    cores = sources.core_records(fetcher, pmcids, core_stats)  # batched, then one-by-one for any missed
    entries = [probe_article(fetcher, pmcid, cores.get(pmcid)) for pmcid in pmcids]
    fixtures = write_fixtures(entries) if with_fixtures else []
    for entry in entries:
        entry.pop("_raw", None)
    record = {
        "run_date_utc": datetime.now(UTC).strftime("%Y-%m-%d"),
        "queries": {topic: topics.topic_query(topic) for topic in topics.TOPIC_TERMS},
        "topic_first_result": topic_first,
        "page_size_check": page_size_check,
        "core_batch": {**core_stats, "found": len(cores)},
        "articles": entries,
        "network_calls_per_host": fetcher.network_calls,
        "request_timing_per_host": fetcher.timing_summary(),
        "fixtures_written": fixtures,
    }
    path = next_run_path("probe")
    records.write_record(record, path, overwrite=False)
    return record, path


def default_fetcher(offline: bool = False) -> Fetcher:
    return Fetcher(CACHE_DIR, offline=offline)


def summarise(record: dict) -> str:
    """A short printed report of the probe (the record holds the detail)."""
    lines = [
        f"probe {record['run_date_utc']}: {record['core_batch']['found']}/{record['core_batch']['asked']} core records"
    ]
    for topic, info in record["topic_first_result"].items():
        lines.append(f"  pool {topic}: hitCount {info['hitCount']}, first {info['first_pmcid']}")
    for size, info in record["page_size_check"].items():
        lines.append(f"  pageSize {size}: returned {info['returned']}")
    for entry in record["articles"]:
        xml = entry.get("xml", {})
        ncbi = entry.get("ncbi", {})
        core = entry.get("core", {})
        lines.append(
            f"  {entry['pmcid']}: versions {entry.get('versions')}; "
            f"EPMC {core.get('licence_family')} lang {core.get('language')} pmid {core.get('pmid')}; "
            f"NCBI {ncbi.get('licence_family')} retracted {ncbi.get('is_retracted')} ocr {ncbi.get('is_historical_ocr')}; "
            f"XML {xml.get('licence_family')} {xml.get('licence_version')} via {xml.get('licence_form')}, "
            f"{xml.get('body_words')} words"
        )
    lines.append(f"  network calls: {record['network_calls_per_host']}")
    return "\n".join(lines)
