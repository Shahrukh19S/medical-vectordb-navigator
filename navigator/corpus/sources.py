"""The two services the corpus is built from, as small typed clients over `fetch.Fetcher`.

Europe PMC: search selects the articles and supplies their details. Endpoint
https://www.ebi.ac.uk/europepmc/webservices/rest/search, result types `lite` (key metadata, no licence) and
`core` (full metadata including licence and language). Paging uses `cursorMark`, Europe PMC's stable cursor.

NCBI's PMC Cloud Service (bucket `pmc-oa-opendata`, public HTTPS, no account): the second licence source and
the retraction flag (per-article JSON) and the full text (JATS XML). Every article VERSION is its own key
prefix (`PMC123.1/`, `PMC123.2/`), so the versions are listed first (S3 ListObjectsV2).

Every URL is built here from fixed bases; nothing is constructed from article content.
"""

# json: both services' metadata are JSON
import json

# urllib.parse: query-string encoding
import urllib.parse

# xml.etree.ElementTree: the S3 bucket listing is XML
import xml.etree.ElementTree as ET

# the cached, rate-limited fetcher
from navigator.corpus.fetch import Fetcher

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"

CORE_BATCH = 100  # PMCIDs per batched core lookup (keeps the query string short)


def search_url(query: str, result_type: str = "lite", page_size: int = 1000, cursor: str = "*") -> str:
    """Europe PMC search URL (JSON); `cursor` "*" starts a cursorMark walk."""
    params = {
        "query": query,
        "resultType": result_type,
        "pageSize": str(page_size),
        "cursorMark": cursor,
        "format": "json",
    }
    return EUROPE_PMC_SEARCH + "?" + urllib.parse.urlencode(params)


def search(fetcher: Fetcher, query: str, result_type: str = "lite", page_size: int = 1000, cursor: str = "*") -> dict:
    """One page of Europe PMC search results, parsed."""
    return json.loads(fetcher.get(search_url(query, result_type, page_size, cursor)))


def core_records(fetcher: Fetcher, pmcids: list[str], stats: dict | None = None) -> dict[str, dict]:
    """Europe PMC core records for PMCIDs: batched first, then one-by-one for any the batch missed.

    Why the fallback (MEASURED by the probe, 2026-11-04): a lone `PMCID:X` query is a direct lookup, but any
    combined query (OR, AND) is answered by the search index, and an article can be missing from the index
    (PMC11370360 was found alone, never in a batch). Without the fallback, such an article would be wrongly
    excluded as "details missing". `stats`, if given, receives the batched and fallback counts for the report.
    """
    found: dict[str, dict] = {}
    ordered = sorted(set(pmcids))  # sorted: the same batches, so the same cached URLs, on every run
    for start in range(0, len(ordered), CORE_BATCH):
        batch = ordered[start : start + CORE_BATCH]
        query = "PMCID:(" + " OR ".join(batch) + ")"
        page = search(fetcher, query, result_type="core", page_size=len(batch))
        for record in page.get("resultList", {}).get("result", []):
            if record.get("pmcid") in batch:
                found[record["pmcid"]] = record
    batched = len(found)
    for pmcid in ordered:
        if pmcid not in found:
            page = search(fetcher, f"PMCID:{pmcid}", result_type="core", page_size=1)
            for record in page.get("resultList", {}).get("result", []):
                if record.get("pmcid") == pmcid:
                    found[pmcid] = record
    if stats is not None:
        stats.update({"asked": len(ordered), "batched": batched, "fallback": len(found) - batched})
    return found


def list_versions(fetcher: Fetcher, pmcid: str) -> list[int]:
    """The article versions present in the PMC bucket for `pmcid` (for example [1, 2]); [] if none."""
    params = {"list-type": "2", "prefix": f"{pmcid}.", "delimiter": "/"}
    root = ET.fromstring(fetcher.get(PMC_BUCKET + "/?" + urllib.parse.urlencode(params)))  # the S3 bucket listing (XML)
    versions = []
    for prefix in root.iter(f"{_S3}Prefix"):
        name = (prefix.text or "").rstrip("/")  # "PMC123.2"
        stem, _, number = name.rpartition(".")
        if stem == pmcid and number.isdigit():
            versions.append(int(number))
    return sorted(set(versions))


def article_json_url(pmcid: str, version: int) -> str:
    return f"{PMC_BUCKET}/{pmcid}.{version}/{pmcid}.{version}.json"


def article_xml_url(pmcid: str, version: int) -> str:
    return f"{PMC_BUCKET}/{pmcid}.{version}/{pmcid}.{version}.xml"


def article_json(fetcher: Fetcher, pmcid: str, version: int) -> dict:
    """NCBI's per-article metadata record for one version."""
    return json.loads(fetcher.get(article_json_url(pmcid, version)))


def article_xml(fetcher: Fetcher, pmcid: str, version: int) -> bytes:
    """The article's JATS XML for one version (raw bytes, as stored)."""
    return fetcher.get(article_xml_url(pmcid, version))


def md5_from_xml_url(xml_url: str | None) -> str | None:
    """The md5 checksum NCBI publishes inside `xml_url` (an s3:// URL with an md5 parameter), if present."""
    if not xml_url:
        return None
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(xml_url).query)
    values = query.get("md5")
    return values[0] if values else None


def pmcid_key(pmcid: str) -> tuple[int, str]:
    """Sort key for PMCIDs in numeric order (PMC9 before PMC10); anything unexpected sorts last, by its text.

    Every sorted list in the pipeline (pool, sample groups, manifest, exclusions) uses this one key, so they can
    never disagree about order.
    """
    digits = pmcid.removeprefix("PMC")
    return (int(digits), pmcid) if digits.isdigit() else (2**63, pmcid)
