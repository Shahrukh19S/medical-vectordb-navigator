"""Offline tests for the seeded sample, the gate, its outputs and the report (a fake web, no network).

`FakeWeb` answers every URL the gate builds (Europe PMC core search, the PMC Cloud listing, JSON and XML) from
small in-memory articles, so each exclusion reason can be triggered by changing one field of one article.
"""

# copy: independent article variants

# hashlib: the md5 a fake NCBI record publishes
import hashlib

# json: fake service responses
import json

# random: shuffle the pool to prove server order does not matter
import random

# urllib.parse: decode the URLs the gate asks for
import urllib.parse

# pytest: fixtures and errors
import pytest

# modules under test
from navigator import records
from navigator.corpus import gate, outputs, sample
from navigator.corpus.fetch import FetchError

BY4 = "https://creativecommons.org/licenses/by/4.0/"


def xml_doc(
    licence_url: str | None = BY4, words: int = 350, heading: str = "Research Article", on_topic: bool = True
) -> bytes:
    """A small JATS article; by default on both topics (3 mentions each), so the relevance check passes."""
    licence = f"<ali:license_ref>{licence_url}</ali:license_ref>" if licence_url else "<license-p>Open.</license-p>"
    topical = ["diabetes", "steatosis"] * 3 if on_topic else []
    body = " ".join(topical + ["word"] * (words - len(topical)))
    categories = f'<article-categories><subj-group subj-group-type="heading"><subject>{heading}</subject>'
    categories += '</subj-group><subj-group subj-group-type="Discipline"><subject>Health Policy</subject>'
    categories += "</subj-group></article-categories>"
    return (
        '<article xmlns:ali="http://www.niso.org/schemas/ali/1.0/"><front><article-meta>'
        f"{categories}<permissions><license>{licence}</license></permissions></article-meta></front>"
        f"<body><p>{body}</p></body></article>"
    ).encode()


def article(pmcid: str, **changes) -> dict:
    """A good article (passes every check); `changes` alter one part: core_*, ncbi_*, xml, versions, md5."""
    xml = changes.pop("xml", xml_doc())
    versions = changes.pop("versions", [1])
    md5 = changes.pop("md5", hashlib.md5(xml).hexdigest())
    core = {
        "pmcid": pmcid,
        "pmid": "123",
        "doi": "10.1/x",
        "title": f"Study {pmcid}",
        "authorString": "Doe J, Roe R.",
        "pubYear": "2024",
        "journalInfo": {"journal": {"title": "Journal of Tests"}},
        "pubTypeList": {"pubType": ["research-article", "Journal Article"]},
        "license": "cc by",
        "language": "eng",
    }
    ncbi = {"license_code": "CC BY", "is_retracted": False, "is_historical_ocr": False}
    for key, value in changes.items():
        part, _, name = key.partition("_")
        if part == "core" and name == "missing":
            core = None
        elif part == "core":
            core[name] = value
        elif part == "ncbi":
            ncbi[name] = value
    v = max(versions) if versions else 1
    ncbi["xml_url"] = f"s3://pmc-oa-opendata/{pmcid}.{v}/{pmcid}.{v}.xml?md5={md5}"
    return {"core": core, "ncbi": ncbi, "xml": xml, "versions": versions}


class FakeWeb:
    """Serves Europe PMC core search, the bucket listing and per-version JSON/XML; counts calls per kind."""

    def __init__(self, articles: dict[str, dict], fail_xml: set[str] = frozenset()):
        self.articles = articles
        self.fail_xml = fail_xml
        self.calls: dict[str, int] = {}

    def _count(self, kind):
        self.calls[kind] = self.calls.get(kind, 0) + 1

    def get(self, url: str) -> bytes:
        parts = urllib.parse.urlsplit(url)
        params = urllib.parse.parse_qs(parts.query)
        if "ebi.ac.uk" in parts.netloc:
            self._count("core")
            query = params["query"][0]
            ids = query.removeprefix("PMCID:").strip("()").split(" OR ")
            found = [self.articles[i]["core"] for i in ids if i in self.articles and self.articles[i]["core"]]
            return json.dumps({"resultList": {"result": found}}).encode()
        if "list-type" in params:
            self._count("listing")
            pmcid = params["prefix"][0].rstrip(".")
            versions = self.articles.get(pmcid, {}).get("versions", [])
            prefixes = "".join(f"<CommonPrefixes><Prefix>{pmcid}.{v}/</Prefix></CommonPrefixes>" for v in versions)
            return f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{prefixes}</ListBucketResult>'.encode()
        name = parts.path.rsplit("/", 1)[1]  # PMC1.2.json
        pmcid, version, ext = name.split(".")
        art = self.articles[pmcid]
        assert int(version) == max(art["versions"]), "the gate must ask for the highest version"
        if ext == "json":
            self._count("json")
            return json.dumps(art["ncbi"]).encode()
        self._count("xml")
        if pmcid in self.fail_xml:
            raise FetchError("not found", 404)
        return art["xml"]


def pool_record(pmcid: str, topic: str = "type-2-diabetes", types: str = "research-article; journal article") -> dict:
    return {
        "pmcid": pmcid,
        "title": f"Study {pmcid}",
        "pub_types": types,
        "source": "MED",
        "pub_year": "2024",
        "topic": topic,
        "topics": [topic],
        "topic_rule": "one-pool",
    }


ONE_BUCKET = {"other-research-article": 2}


def world(extra: dict[str, dict] | None = None, good_per_topic: int = 2):
    """Good articles for both topics, plus `extra` (type 2 diabetes) articles; returns (pool, web)."""
    articles, pool = {}, []
    for t_index, topic in enumerate(("type-2-diabetes", "fatty-liver-disease")):
        for i in range(good_per_topic):
            pmcid = f"PMC{1000 * (t_index + 1) + i}"
            articles[pmcid] = article(pmcid)
            pool.append(pool_record(pmcid, topic))
    for pmcid, art in (extra or {}).items():
        articles[pmcid] = art
        pool.append(pool_record(pmcid))
    return pool, FakeWeb(articles)


# --- sample -------------------------------------------------------------------------------------------------


def big_pool(n=300):
    buckets_types = {
        "randomized-controlled-trial": "randomized controlled trial; journal article",
        "review": "review-article; review; journal article",
        "other-research-article": "research-article; journal article",
    }
    return [
        pool_record(f"PMC{i}", topic, types)
        for i in range(1, n)
        for topic in ("type-2-diabetes", "fatty-liver-disease")
        for types in [list(buckets_types.values())[i % 3]]
    ]


def test_sample_is_deterministic_and_ignores_server_order():
    pool = big_pool()
    shuffled = pool[:]
    random.Random(7).shuffle(shuffled)
    first, second = sample.draw(pool), sample.draw(shuffled)
    assert first == second
    assert [r["pmcid"] for r in first[("type-2-diabetes", "review")]] == [
        r["pmcid"] for r in sample.draw(pool)[("type-2-diabetes", "review")]
    ]


def test_sample_draws_quota_plus_reserve_and_buckets_are_independent():
    pool = big_pool()
    drawn = sample.draw(pool)
    assert len(drawn[("type-2-diabetes", "review")]) == sample.draw_size(60) == 78
    changed = dict(sample.QUOTAS, review=10)
    redrawn = sample.draw(pool, quotas=changed)
    # changing one bucket's quota leaves every other bucket's draw untouched
    assert (
        redrawn[("type-2-diabetes", "randomized-controlled-trial")]
        == drawn[("type-2-diabetes", "randomized-controlled-trial")]
    )


def test_sample_leaves_out_non_articles():
    pool = [pool_record("PMC1", types="editorial; journal article"), pool_record("PMC2", types="correction")]
    assert all(not group for group in sample.draw(pool).values())


# --- gate: one fixture per exclusion reason -----------------------------------------------------------------

REASON_CASES = {
    "details_missing": article("PMC1", core_missing=True),
    "licence_missing": article("PMC2", core_license=None),
    "licence_disagree": article("PMC3", ncbi_license_code="CC BY-SA"),
    "not_an_article": article("PMC4", core_pubTypeList={"pubType": ["Editorial"]}),
    "not_english": article("PMC5", core_language="ger"),
    "fetch_failed": article("PMC6", versions=[]),
    "not_cc": article("PMC7", ncbi_license_code="TDM"),
    "retracted": article("PMC8", ncbi_is_retracted=True),
    "historical_ocr": article("PMC9", ncbi_is_historical_ocr=True),
    "checksum_mismatch": article("PMC10", md5="0" * 32),
    "no_body": article("PMC11", xml=xml_doc(words=100)),
    "xml_licence_disagree": article("PMC12", xml=xml_doc("https://creativecommons.org/licenses/by-nc-nd/4.0/")),
    "study_protocol": article("PMC13", xml=xml_doc(heading="Study Protocol")),
    "off_topic": article("PMC14", xml=xml_doc(on_topic=False)),
}


def gate_everything(extra, quotas=None, tmp_path=None, good=2):
    pool, web = world(extra, good_per_topic=good)
    quotas = quotas or {"other-research-article": good + len(extra)}  # never full: every article is examined
    return gate.run_gate(web, pool, tmp_path, quotas=quotas, reserve=10.0), web


def test_each_exclusion_reason_has_its_own_fixture(tmp_path):
    result, _ = gate_everything({f"PMC{i}": a for i, a in enumerate(REASON_CASES.values(), start=1)}, tmp_path=tmp_path)
    reasons = {row["pmcid"]: row["reason"] for row in result.excluded}
    assert reasons == {f"PMC{i}": reason for i, reason in enumerate(REASON_CASES, start=1)}
    # every reason in the fixed list is exercised (manual_exclusion has its own test below)
    assert set(REASON_CASES) | {"manual_exclusion"} == set(gate.REASONS)


def test_http_failure_is_fetch_failed(tmp_path):
    pool, web = world({"PMC50": article("PMC50")})
    web.fail_xml = {"PMC50"}
    result = gate.run_gate(web, pool, tmp_path, quotas={"other-research-article": 3}, reserve=10.0)
    assert [(r["pmcid"], r["reason"], r["detail"]) for r in result.excluded] == [("PMC50", "fetch_failed", "http 404")]


def test_highest_version_used_and_recorded(tmp_path):
    result, _ = gate_everything({"PMC60": article("PMC60", versions=[1, 3, 2])}, tmp_path=tmp_path)
    entry = next(a for a in result.included if a["pmcid"] == "PMC60")
    assert entry["pmc_version"] == 3
    assert (tmp_path / "PMC60.3.xml").exists()  # the version is in the stored file name too


def test_xml_without_licence_url_is_included_with_version_null(tmp_path):
    result, _ = gate_everything({"PMC70": article("PMC70", xml=xml_doc(licence_url=None))}, tmp_path=tmp_path)
    entry = next(a for a in result.included if a["pmcid"] == "PMC70")
    assert entry["licence_version"] is None and entry["licence_url"] is None
    assert entry["sources_agreeing"] == ["europe-pmc", "ncbi"]
    assert entry["attribution"]["licence"] == "CC BY"


def test_included_entry_carries_version_and_attribution(tmp_path):
    result, _ = gate_everything({}, tmp_path=tmp_path)
    entry = result.included[0]
    assert entry["licence_family"] == "cc-by" and entry["licence_version"] == "4.0"
    assert entry["attribution"]["licence"] == "CC BY 4.0"
    assert entry["pmc_url"] == f"https://pmc.ncbi.nlm.nih.gov/articles/{entry['pmcid']}/"
    assert entry["sources_agreeing"] == ["europe-pmc", "ncbi", "article-xml"]


def test_exhausted_bucket_is_a_shortfall_and_never_borrows(tmp_path):
    pool, web = world()
    pool.append(pool_record("PMC80", types="review-article; review; journal article"))
    web.articles["PMC80"] = article("PMC80")
    quotas = {"review": 2, "other-research-article": 1}
    result = gate.run_gate(web, pool, tmp_path, quotas=quotas, reserve=10.0)
    t2d = [a for a in result.included if a["topic"] == "type-2-diabetes"]
    assert sum(a["bucket"] == "review" for a in t2d) == 1  # one review exists; no research article moved in
    assert sum(a["bucket"] == "other-research-article" for a in t2d) == 1  # its quota, not more
    assert {"topic": "type-2-diabetes", "bucket": "review", "quota": 2, "kept": 1, "examined": 1} in result.shortfalls


def test_gate_stops_at_the_quota(tmp_path):
    pool, web = world(good_per_topic=5)
    result = gate.run_gate(web, pool, tmp_path, quotas={"other-research-article": 2}, reserve=10.0)
    assert len(result.included) == 4 and result.counters["examined"] == 4  # 2 per topic, nothing beyond
    assert web.calls["xml"] == 4


# --- outputs and report -------------------------------------------------------------------------------------

POOL_META = {
    "snapshot_date_utc": "2026-11-04",
    "sha256": "f" * 64,
    "topics": {"type-2-diabetes": {"query": "q1"}, "fatty-liver-disease": {"query": "q2"}},
}


def full_run(tmp_path, out_name, shuffle_seed=None):
    extra = {"PMC3": REASON_CASES["licence_disagree"], "PMC11": REASON_CASES["no_body"]}
    pool, web = world(extra)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(pool)
    result = gate.run_gate(web, pool, tmp_path / "raw", quotas={"other-research-article": 2}, reserve=10.0)
    return outputs.write_outputs(result, POOL_META, tmp_path / out_name, overwrite=False), result


def test_rerun_into_another_folder_is_byte_identical(tmp_path):
    full_run(tmp_path, "first")
    full_run(tmp_path, "second", shuffle_seed=3)  # a fresh fetcher and a different server order
    for name in ("manifest.json", "exclusions.csv", "ATTRIBUTION.md"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes(), name


def test_manifest_schema_rules(tmp_path):
    manifest, _ = full_run(tmp_path, "out")
    included = {a["pmcid"] for a in manifest["articles"]}
    excluded = [row["pmcid"] for row in outputs.read_exclusions(tmp_path / "out" / "exclusions.csv")]
    assert all(a["licence_family"] in {"cc-by", "cc-by-sa", "cc0"} for a in manifest["articles"])
    assert len(excluded) == len(set(excluded))  # exactly one reason per excluded article
    assert not included & set(excluded)
    # the only date is the pool's snapshot date: no run time, so a re-run can match byte for byte
    assert set(manifest) == {"snapshot_date_utc", "pool_sha256", "queries", "rules", "complete", "counts", "articles"}
    assert manifest["complete"] is True


def test_outputs_refuse_overwrite_and_leaks(tmp_path):
    full_run(tmp_path, "out")
    with pytest.raises(records.RecordError):
        full_run(tmp_path, "out")
    pool, web = world()
    web.articles["PMC1000"]["core"]["authorString"] = "Doe J (doe@example.org)."
    result = gate.run_gate(web, pool, tmp_path / "raw", quotas={"other-research-article": 2}, reserve=10.0)
    with pytest.raises(records.RecordError):
        outputs.write_outputs(result, POOL_META, tmp_path / "leaky", overwrite=False)


def test_report_is_computed_from_the_manifest(tmp_path):
    manifest, result = full_run(tmp_path, "out")
    exclusions = outputs.read_exclusions(tmp_path / "out" / "exclusions.csv")
    report = outputs.compute_report(manifest, exclusions, {"counters": result.counters, "run_date_utc": "d"})
    assert report["included"] == 4
    assert report["exclusions_per_reason"]["licence_disagree"] == 1
    assert report["exclusions_per_reason"]["no_body"] == 1
    agreement = report["licence_agreement_europe_pmc_vs_ncbi"]
    assert (agreement["compared"], agreement["agreed"]) == (6, 5)  # PMC11 agreed, then failed on its body
    assert report["xml_licence"]["version_found_share_of_included"] == 1.0
    assert report["field_coverage_of_included"]["pmid"] == 1.0
    assert report["chunk_estimate_ESTIMATED"]["total_range"] == [4, 4]  # 350 words -> about 1 chunk each


def test_attribution_has_one_line_per_article_and_no_em_dash(tmp_path):
    manifest, _ = full_run(tmp_path, "out")
    text = (tmp_path / "out" / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert sum(line.startswith("- ") for line in text.splitlines()) == len(manifest["articles"])
    assert "\u2014" not in text and "\u00a7" not in text


def test_bucket_disagreement_between_pool_and_core_is_counted(tmp_path):
    trial = article("PMC90", core_pubTypeList={"pubType": ["Randomized Controlled Trial", "Journal Article"]})
    result, _ = gate_everything({"PMC90": trial}, tmp_path=tmp_path)
    assert result.counters["bucket_core_differs"] == 1
    assert next(a for a in result.included if a["pmcid"] == "PMC90")["bucket"] == "other-research-article"


def test_manual_exclusion_is_recorded_and_the_reserve_fills_the_place(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "MANUAL_EXCLUSIONS", {"PMC1000": "excluded on manual review"})
    pool, web = world(good_per_topic=3)
    result = gate.run_gate(web, pool, tmp_path, quotas={"other-research-article": 2}, reserve=10.0)
    assert {
        "pmcid": "PMC1000",
        "topic": "type-2-diabetes",
        "bucket": "other-research-article",
        "reason": "manual_exclusion",
        "detail": "excluded on manual review",
    } in result.excluded
    assert "PMC1000" not in {a["pmcid"] for a in result.included}
    assert sum(a["topic"] == "type-2-diabetes" for a in result.included) == 2  # quota still full


@pytest.mark.parametrize(
    "heading", ["Opinion", "Perspectives", "Hypothesis", "Comment", "Policy and Practice Reviews", "Guidelines"]
)
def test_opinion_headings_are_not_articles(tmp_path, heading):
    result, _ = gate_everything({"PMC91": article("PMC91", xml=xml_doc(heading=heading))}, tmp_path=tmp_path)
    assert [(r["reason"], r["detail"]) for r in result.excluded] == [("not_an_article", f"journal heading {heading!r}")]


def test_discipline_subjects_are_not_read_as_article_types():
    # "Health Policy" sits in a Discipline group in every test article; only the heading group is an article type.
    facts = gate.jats.read_jats(xml_doc(heading="Research Article"))
    assert facts.headings == ("Research Article",)


@pytest.mark.parametrize(
    "title, is_protocol",
    [
        ("Yoga for prevention: a multicentre feasibility randomised controlled trial protocol.", True),
        ("Disease management in diabetes: design of a randomised controlled trial in primary care.", True),
        ("Acupuncture for type 2 diabetes: Protocol for a systematic review and meta-analysis.", True),
        ("Design and rationale for the LIRA-PRIME trial.", True),
        ("Effect of a fasting protocol on HbA1c: a randomised trial.", False),  # a result that names a protocol
        ("Insulin dosing protocols in hospital: an observational study.", False),
        ("A high-intensity exercise protocol for patients with type 2 diabetes: a cohort.", False),
        ("Effect of a protocol-driven insulin titration: a randomised trial.", False),
        ("Web-based coaching for type 2 diabetes: design of a randomized controlled trial.", True),
        ("Movement as Medicine: protocol for an open pilot study.", True),
    ],
)
def test_protocol_titles(title, is_protocol):
    assert bool(gate.PROTOCOL_TITLE.search(title)) is is_protocol


def test_title_naming_the_topic_overrides_a_low_body_count(tmp_path):
    art = article("PMC92", core_title="Diabetes in a small clinic", xml=xml_doc(on_topic=False))
    result, _ = gate_everything({"PMC92": art}, tmp_path=tmp_path)
    assert "PMC92" in {a["pmcid"] for a in result.included}


def test_off_topic_boundary_is_three_mentions():
    facts = gate.jats.read_jats(xml_doc(on_topic=False))
    with pytest.raises(gate.Excluded):
        gate.check_content(facts, "Breast cancer cells", "type-2-diabetes")
    three = gate.jats.read_jats(xml_doc(on_topic=True))  # 3 "diabetes" mentions
    gate.check_content(three, "Breast cancer cells", "type-2-diabetes")  # passes: 3 is enough


def test_prune_raw_removes_only_files_outside_the_manifest(tmp_path):
    for name in ("PMC1.1.xml", "PMC2.3.xml", "PMC9.1.xml", "notes.txt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    removed = gate.prune_raw(tmp_path, [{"pmcid": "PMC1", "pmc_version": 1}, {"pmcid": "PMC2", "pmc_version": 3}])
    assert removed == ["PMC9.1.xml"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["PMC1.1.xml", "PMC2.3.xml", "notes.txt"]


def test_progress_lines_are_reported(tmp_path):
    pool, web = world(good_per_topic=2)
    lines = []
    gate.run_gate(web, pool, tmp_path, quotas={"other-research-article": 2}, reserve=10.0, progress=lines.append)
    assert len(lines) == 2 and lines[-1].startswith("fatty-liver-disease / other-research-article done: kept 4/4")


def test_extended_reserve_fills_from_the_same_bucket_only(tmp_path):
    # Quota 2, reserve 0 -> the first draw holds 2; one of them fails, so the extended reserve supplies the next.
    pool, web = world(good_per_topic=4)
    bad = next(r["pmcid"] for r in pool if r["topic"] == "type-2-diabetes")
    web.articles[bad] = article(bad, core_language="ger")
    first = sample.draw(pool, quotas={"other-research-article": 2}, reserve=0.0)
    result = gate.run_gate(web, pool, tmp_path, quotas={"other-research-article": 2}, reserve=0.0)
    assert not result.shortfalls
    assert result.counters["extended_reserve_buckets"] == 1  # only the bucket that needed it
    t2d_first = [r["pmcid"] for r in first[("type-2-diabetes", "other-research-article")]]
    kept = [a["pmcid"] for a in result.included if a["topic"] == "type-2-diabetes"]
    assert len(kept) == 2 and set(t2d_first) - {bad} <= set(kept)  # the first draw's good article is kept


def test_extension_keeps_the_first_draw_and_never_repeats_it():
    pool = big_pool()
    group = sample.candidates(pool)[("type-2-diabetes", "review")]
    drawn = sample.draw(pool)[("type-2-diabetes", "review")]
    rest = sample.extension(group, drawn, sample.SEED, "type-2-diabetes", "review")
    assert len(rest) == len(group) - len(drawn)
    assert not {r["pmcid"] for r in rest} & {r["pmcid"] for r in drawn}
    assert rest == sample.extension(group, drawn, sample.SEED, "type-2-diabetes", "review")  # deterministic


def test_nested_heading_groups_are_read_and_disciplines_are_not():
    doc = (
        b"<article><front><article-meta><article-categories>"
        b'<subj-group subj-group-type="heading"><subject>Articles</subject>'
        b"<subj-group><subject>Opinion</subject></subj-group></subj-group>"
        b'<subj-group subj-group-type="Discipline-v3"><subject>Medicine</subject>'
        b"<subj-group><subject>Letter</subject></subj-group></subj-group>"
        b"</article-categories></article-meta></front><body><p>x</p></body></article>"
    )
    assert gate.jats.read_jats(doc).headings == ("Articles", "Opinion")  # the nested "Letter" is a discipline


def test_progress_counts_excluded_articles_too(tmp_path):
    extra = {f"PMC{500 + i}": article(f"PMC{500 + i}", core_language="ger") for i in range(30)}
    pool, web = world(extra, good_per_topic=0)  # every article fails: none is ever kept
    lines = []
    gate.run_gate(web, pool, tmp_path, quotas={"other-research-article": 2}, reserve=100.0, progress=lines.append)
    assert any(line.startswith("type-2-diabetes / other-research-article: kept 0/4, examined 25,") for line in lines)
