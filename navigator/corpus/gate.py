"""The licence gate: walk each topic-and-bucket sample in order, check every article, stop at the quota.

Per article, three sources are checked in a fixed order, and the FIRST failed check is its one exclusion reason
(so every excluded article has exactly one reason, and the report can count reasons without double counting):

1. Europe PMC core record (looked up in batches of 100, with a one-by-one fallback for batch misses):
   record found and title, journal and year present (`details_missing`); a licence (`licence_missing`) of an
   allowed family (`licence_disagree`: it contradicts the pool query); still an article under the bucket rule
   (`not_an_article`); English (`not_english`). PMID optional, recorded or null.
2. NCBI PMC Cloud: the versions present (none = `fetch_failed`); the HIGHEST version is used and stored, and
   the version is inside every URL, so it is inside every cache key. Its JSON: "TDM" (author manuscript, not a
   Creative Commons licence) = `not_cc`; no code = `licence_missing`; a family different from Europe PMC's =
   `licence_disagree`; `is_retracted` = `retracted`; `is_historical_ocr` = `historical_ocr` (scanned-page text).
3. The article's own JATS XML: its md5 must equal the one NCBI publishes in `xml_url` (`checksum_mismatch`,
   also when none is published); a body of at least 300 words (`no_body`); not a study protocol
   (`study_protocol`: a plan with no results); not an opinion-type item by the journal's own heading
   (`not_an_article`); about its topic (`off_topic`: the title does not name the topic and the body mentions it
   fewer than 3 times); a licence URL whose family differs from the other two = `xml_licence_disagree`. No URL
   in the XML = version null, never a disagreement.
Any web failure on the way = `fetch_failed` (with the HTTP status as detail).

Before all of these, an article on the manual exclusion list (reviewed by hand) is `manual_exclusion`.

An included article's XML is stored in `data/raw/` (git-ignored); the manifest records its md5.
"""

# hashlib: the md5 of each downloaded XML, compared with NCBI's published value
import hashlib

# re: the study-protocol title phrases
import re

# time: elapsed time for the progress lines (never written into the manifest)
import time

# collections.abc: the type of the optional progress callback
from collections.abc import Callable

# dataclasses: the gate's result and one article's outcome
from dataclasses import dataclass, field

# pathlib: the raw folder
from pathlib import Path

# project modules
from navigator.corpus import buckets, jats, licences, sample, sources, topics
from navigator.corpus.fetch import Fetcher, FetchError

MIN_BODY_WORDS = 300  # minimum body length; a real article is far longer (the shortest included is 880)
OFF_TOPIC_MAX_MENTIONS = 2  # body mentions at or below this, with the topic absent from the title = off topic

# Articles excluded by hand after manual review of the manifest, each with its evidence. Checked before anything
# else, so the reserve fills the place and the exclusion appears in exclusions.csv like any other.
MANUAL_EXCLUSIONS = {
    "PMC1184228": "journal synopsis, not an article (PLoS Medicine 2005, heading Synopsis, no authors); "
    "excluded on manual review",
}

# Study protocols (plans with no results). Journals mark them in the article-type heading; a few only in the
# title, so both are read. Matched case-insensitively.
PROTOCOL_HEADING = re.compile(r"study protocol", re.IGNORECASE)
_STUDY = r"(?:trial|study|review|meta-analysis|evaluation)"
PROTOCOL_TITLE = re.compile(
    r"\b(?:study|trial|review) protocol\b"  # "...: study protocol", "...controlled trial protocol"
    rf"|\bprotocol (?:for|of) an? [^.:]*\b{_STUDY}\b"  # "Protocol for a systematic review", "protocol of a trial"
    rf"|^protocol\b|\bdesign and rationale\b|\bstudy design and methods\b|\bdesign of an? [^.:]*\b{_STUDY}\b",
    re.IGNORECASE,
)

# Article-type headings that mark an opinion-type item rather than research or a review (exact match, any case).
NON_RESEARCH_HEADINGS = {
    "opinion",
    "perspective",
    "perspectives",
    "hypothesis",
    "comment",
    "commentary",
    "editorial",
    "letter",
    "letter to the editor",
    "viewpoint",
    "debate",
    "correspondence",
    "news",
    "policy and practice reviews",
    # guidelines and consensus statements: dropped like their PubMed types (see buckets.COMMENTARY_TYPES)
    "guideline",
    "guidelines",
    "practice guideline",
    "position statement",
    "consensus statement",
}

# The fixed list of exclusion reasons, roughly in pipeline order (a reason can be raised at more than one stage).
REASONS = (
    "manual_exclusion",
    "details_missing",
    "licence_missing",
    "licence_disagree",
    "not_an_article",
    "not_english",
    "fetch_failed",
    "not_cc",
    "retracted",
    "historical_ocr",
    "checksum_mismatch",
    "no_body",
    "study_protocol",
    "off_topic",
    "xml_licence_disagree",
)

PMC_ARTICLE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
LICENCE_LABELS = {"cc-by": "CC BY", "cc-by-sa": "CC BY-SA", "cc0": "CC0"}  # how attribution lines name them


class Excluded(Exception):
    """Raised inside the checks: one reason from REASONS, plus a short detail."""

    def __init__(self, reason: str, detail: str = ""):
        if reason not in REASONS:
            raise ValueError(f"unknown exclusion reason {reason!r}")
        super().__init__(reason)
        self.reason, self.detail = reason, detail


@dataclass
class GateResult:
    """Everything the gate decided, plus the counters the report needs."""

    included: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)
    shortfalls: list[dict] = field(default_factory=list)
    counters: dict = field(default_factory=dict)


def _bump(counters: dict, key: str, amount: int = 1) -> None:
    counters[key] = counters.get(key, 0) + amount


def _journal(core: dict) -> str | None:
    return ((core.get("journalInfo") or {}).get("journal") or {}).get("title")


def _core_types(core: dict) -> list[str]:
    return list((core.get("pubTypeList") or {}).get("pubType") or [])


def check_core(core: dict | None, settings: buckets.BucketSettings) -> str:
    """Europe PMC checks; return the canonical licence family or raise Excluded."""
    if not core:
        raise Excluded("details_missing", "no Europe PMC core record")
    missing = [
        name
        for name, value in (("title", core.get("title")), ("journal", _journal(core)), ("year", core.get("pubYear")))
        if not value
    ]
    if missing:
        raise Excluded("details_missing", "missing " + ", ".join(missing))
    if not core.get("license"):
        raise Excluded("licence_missing", "no licence in the Europe PMC record")
    family = licences.family_from_code(core.get("license"))
    if family not in licences.ALLOWED_FAMILIES:
        raise Excluded("licence_disagree", f"europe pmc licence {core.get('license')!r} is not an allowed family")
    if buckets.bucket_for(_core_types(core), settings) == buckets.NOT_AN_ARTICLE:
        raise Excluded("not_an_article", "; ".join(_core_types(core)))
    if (core.get("language") or "").lower() != "eng":
        raise Excluded("not_english", f"language {core.get('language')!r}")
    return family


def check_ncbi(fetcher: Fetcher, pmcid: str, family: str, counters: dict) -> tuple[int, dict]:
    """NCBI checks on the highest version; return (version, its JSON) or raise Excluded."""
    versions = sources.list_versions(fetcher, pmcid)
    if not versions:
        raise Excluded("fetch_failed", "not in the PMC Cloud bucket")
    version = max(versions)  # the rule: highest version
    record = sources.article_json(fetcher, pmcid, version)
    code = record.get("license_code")
    if code and code.strip().upper() == "TDM":
        raise Excluded("not_cc", "author manuscript (TDM)")
    if not code:
        raise Excluded("licence_missing", "no license_code in the NCBI record")
    _bump(counters, "licence_compared_europe_pmc_vs_ncbi")
    ncbi_family = licences.family_from_code(code)
    if ncbi_family != family:
        raise Excluded("licence_disagree", f"ncbi {code!r} vs europe pmc {family}")
    _bump(counters, "licence_agreed_europe_pmc_vs_ncbi")
    if record.get("is_retracted"):
        raise Excluded("retracted", "ncbi is_retracted")
    if record.get("is_historical_ocr"):
        raise Excluded("historical_ocr", "ncbi is_historical_ocr")
    return version, record


def check_content(facts: jats.JatsFacts, title: str, topic: str) -> None:
    """What the item IS and what it is ABOUT, read from its own XML; raise Excluded or return."""
    protocol_heading = next((h for h in facts.headings if PROTOCOL_HEADING.search(h)), None)
    if protocol_heading or PROTOCOL_TITLE.search(title):
        raise Excluded("study_protocol", f"heading {protocol_heading!r}" if protocol_heading else "title")
    opinion = next((h for h in facts.headings if h.casefold() in NON_RESEARCH_HEADINGS), None)
    if opinion:
        raise Excluded("not_an_article", f"journal heading {opinion!r}")
    if topics.relevance_mentions(topic, title) == 0:
        mentions = topics.relevance_mentions(topic, facts.body_text)
        if mentions <= OFF_TOPIC_MAX_MENTIONS:
            raise Excluded("off_topic", f"topic not in title; body mentions: {mentions}")


def check_xml(
    fetcher: Fetcher, pmcid: str, version: int, ncbi: dict, family: str, counters: dict, title: str, topic: str
):
    """XML checks; return (xml bytes, md5, JatsFacts, xml family, xml version) or raise Excluded."""
    xml_bytes = sources.article_xml(fetcher, pmcid, version)
    md5 = hashlib.md5(xml_bytes).hexdigest()  # an integrity check against NCBI's value, not a security use
    published = sources.md5_from_xml_url(ncbi.get("xml_url"))
    if published is None:
        raise Excluded("checksum_mismatch", "no md5 published in xml_url")
    if published != md5:
        raise Excluded("checksum_mismatch", f"published {published}, downloaded {md5}")
    facts = jats.read_jats(xml_bytes)
    if facts.body_words < MIN_BODY_WORDS:
        raise Excluded("no_body", f"{facts.body_words} body words")
    check_content(facts, title, topic)
    xml_family, xml_version = licences.family_and_version_from_url(facts.licence_url)
    _bump(counters, f"xml_licence_form:{facts.licence_form}")
    if xml_family is not None:
        _bump(counters, "xml_licence_compared")
        if xml_family != family:
            raise Excluded("xml_licence_disagree", f"xml {facts.licence_url} vs {family}")
    return xml_bytes, md5, facts, xml_family, xml_version


def store_raw(raw_dir: Path, pmcid: str, version: int, xml_bytes: bytes) -> None:
    """Keep the XML for the chunking stage (git-ignored); an existing identical file is left alone."""
    path = raw_dir / f"{pmcid}.{version}.xml"
    if path.exists() and path.read_bytes() == xml_bytes:
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(xml_bytes)
    part.replace(path)  # atomic: a crash never leaves a half-written file under the real name


def prune_raw(raw_dir: Path, included: list[dict]) -> list[str]:
    """Delete stored XML files that are not in the manifest (articles a later rule excluded); return their names.

    Only `<PMCID>.<version>.xml` files are considered, and only in `raw_dir`; every one can be rebuilt from the
    cache. Called after a complete gate run into the manifest folder, so the raw folder holds exactly the corpus.
    """
    keep = {f"{a['pmcid']}.{a['pmc_version']}.xml" for a in included}
    removed = []
    for path in sorted(raw_dir.glob("PMC*.xml")):
        if path.name not in keep:
            path.unlink()
            removed.append(path.name)
    return removed


def manifest_entry(
    candidate: dict,
    core: dict,
    version: int,
    family: str,
    facts: jats.JatsFacts,
    xml_family: str | None,
    xml_version: str | None,
    md5: str,
) -> dict:
    """One included article as the manifest records it (no emails, ORCIDs or affiliations).

    `licence_url` is exactly what the XML says (or null), never constructed; `licence_version` is the version
    the article's current file states (null when the XML has no readable licence URL).
    """
    pmcid = candidate["pmcid"]
    pmc_url = PMC_ARTICLE_URL.format(pmcid=pmcid)
    licence_label = LICENCE_LABELS[family] + (f" {xml_version}" if xml_version else "")
    return {
        "pmcid": pmcid,
        "pmc_version": version,
        "pmid": core.get("pmid") or None,
        "doi": core.get("doi") or None,
        "title": core.get("title"),
        "journal": _journal(core),
        "year": core.get("pubYear"),
        "topic": candidate["topic"],
        "topics": candidate["topics"],
        "bucket": candidate["bucket"],
        "publication_types": _core_types(core),
        "licence_family": family,
        "licence_version": xml_version,
        "licence_url": facts.licence_url,
        "pmc_url": pmc_url,
        "sources_agreeing": ["europe-pmc", "ncbi"] + (["article-xml"] if xml_family else []),
        "attribution": {
            "authors": core.get("authorString"),
            "title": core.get("title"),
            "journal": _journal(core),
            "year": core.get("pubYear"),
            "licence": licence_label,
            "pmc_url": pmc_url,
        },
        "raw_md5": md5,
        "body_words": facts.body_words,
    }


def run_gate(
    fetcher: Fetcher,
    pool_records: list[dict],
    raw_dir: Path,
    quotas: dict[str, int] = sample.QUOTAS,
    seed: int = sample.SEED,
    reserve: float = sample.RESERVE,
    settings: buckets.BucketSettings = sample.SETTINGS,
    progress: Callable[[str], None] | None = None,
) -> GateResult:
    """Gate every topic-and-bucket sample until its quota is full; record shortfalls, never borrow.

    `progress`, if given, receives a status line every 25 articles and at each bucket's end: articles kept,
    real requests so far, elapsed time and an ETA from the MEASURED median request time.
    """
    result = GateResult()
    groups = sample.candidates(pool_records, settings)
    drawn = sample.draw_from_groups(groups, quotas, seed, reserve)
    started = time.monotonic()
    total_quota = len(topics.TOPIC_TERMS) * sum(quotas.values())

    def report(where: str) -> None:
        if progress is None:
            return
        timing = fetcher.timing_summary() if hasattr(fetcher, "timing_summary") else {}
        requests = sum(t["requests"] for t in timing.values())
        remaining = total_quota - len(result.included)
        slowest_median = max((t["median_s"] for t in timing.values()), default=None)
        eta = f"{remaining * 3 * slowest_median / 60:.1f} min" if slowest_median else "n/a (cached so far)"
        progress(
            f"{where}: kept {len(result.included)}/{total_quota}, examined {result.counters.get('examined', 0)}, "
            f"requests {requests}, elapsed {time.monotonic() - started:.0f} s, ETA if nothing were cached {eta}"
        )

    for topic in topics.TOPIC_TERMS:
        for bucket, quota in quotas.items():
            candidates = drawn[(topic, bucket)]
            kept, examined_here = 0, 0
            # First the seeded draw (quota plus reserve); only if that cannot fill the quota, the extended
            # reserve: the rest of the same bucket in a second seeded order (never another bucket).
            for stage in ("reserve", "extended"):
                if kept == quota:
                    break
                if stage == "reserve":
                    stage_candidates = candidates
                else:
                    stage_candidates = sample.extension(
                        groups.get((topic, bucket), []), candidates, seed, topic, bucket
                    )
                    if not stage_candidates:
                        break
                    _bump(result.counters, "extended_reserve_buckets")
                    if progress is not None:
                        progress(f"{topic} / {bucket}: reserve exhausted at {kept}/{quota}; extended reserve")
                core_stats: dict = {}
                cores = sources.core_records(fetcher, [c["pmcid"] for c in stage_candidates], core_stats)
                _bump(result.counters, "core_batched", core_stats.get("batched", 0))
                _bump(result.counters, "core_fallback", core_stats.get("fallback", 0))
                for candidate in stage_candidates:  # draw order
                    if kept == quota:
                        break
                    examined_here += 1
                    pmcid = candidate["pmcid"]
                    _bump(result.counters, "examined")
                    if result.counters["examined"] % 25 == 0:
                        report(f"{topic} / {bucket}")
                    core = cores.get(pmcid)
                    try:
                        if pmcid in MANUAL_EXCLUSIONS:
                            raise Excluded("manual_exclusion", MANUAL_EXCLUSIONS[pmcid])
                        family = check_core(core, settings)
                        # The bucket stays the pool's (frozen, sampled by it); count where the full record's types
                        # would place the article elsewhere, so the report shows how far lite and core agree.
                        if buckets.bucket_for(_core_types(core), settings) != bucket:
                            _bump(result.counters, "bucket_core_differs")
                        version, ncbi = check_ncbi(fetcher, pmcid, family, result.counters)
                        xml_bytes, md5, facts, xml_family, xml_version = check_xml(
                            fetcher, pmcid, version, ncbi, family, result.counters, core.get("title") or "", topic
                        )
                    except Excluded as exc:
                        result.excluded.append(
                            {
                                "pmcid": pmcid,
                                "topic": topic,
                                "bucket": bucket,
                                "reason": exc.reason,
                                "detail": exc.detail,
                            }
                        )
                        continue
                    except FetchError as exc:
                        result.excluded.append(
                            {
                                "pmcid": pmcid,
                                "topic": topic,
                                "bucket": bucket,
                                "reason": "fetch_failed",
                                "detail": f"http {exc.status}",
                            }
                        )
                        continue
                    store_raw(raw_dir, pmcid, version, xml_bytes)
                    result.included.append(
                        manifest_entry(candidate, core, version, family, facts, xml_family, xml_version, md5)
                    )
                    kept += 1
            report(f"{topic} / {bucket} done")
            if kept < quota:
                result.shortfalls.append(
                    {"topic": topic, "bucket": bucket, "quota": quota, "kept": kept, "examined": examined_here}
                )
    return result
