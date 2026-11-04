"""Offline tests for the corpus readers and clients, run on trimmed REAL fixtures from the probe.

Fixtures in tests/fixtures/ were written by `python -m navigator.corpus probe --fixtures` (2026-11-04): only
the fields the code reads, the XML cut down to its <permissions> block, every file leak-scanned.
"""

# json: load the JSON fixtures and build stub responses
import json

# urllib.parse: inspect the query a stub receives
import urllib.parse

# pathlib: fixture paths
from pathlib import Path

# pytest: parametrised cases
import pytest

# modules under test
from navigator import records
from navigator.corpus import jats, licences, sources, topics

FIXTURES = Path(__file__).parent / "fixtures"


# --- licence normalisation -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code, family",
    [
        ("cc by", "cc-by"),
        ("CC BY", "cc-by"),
        ("cc by-sa", "cc-by-sa"),
        ("CC BY-SA", "cc-by-sa"),
        ("cc0", "cc0"),
        ("CC0", "cc0"),
        ("cc by-nc-nd", "cc-by-nc-nd"),
        ("CC BY-NC-ND", "cc-by-nc-nd"),
        ("TDM", None),  # author manuscripts: not a Creative Commons licence
        ("", None),
        (None, None),
    ],
)
def test_family_from_code(code, family):
    assert licences.family_from_code(code) == family


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://creativecommons.org/licenses/by/4.0/", ("cc-by", "4.0")),
        ("http://creativecommons.org/licenses/by-sa/3.0/", ("cc-by-sa", "3.0")),
        ("https://creativecommons.org/publicdomain/zero/1.0/", ("cc0", "1.0")),
        ("https://creativecommons.org/licenses/by-nc-nd/4.0/", ("cc-by-nc-nd", "4.0")),
        ("https://example.org/licence", (None, None)),
        (None, (None, None)),
    ],
)
def test_family_and_version_from_url(url, expected):
    assert licences.family_and_version_from_url(url) == expected


def test_only_by_by_sa_and_cc0_are_allowed():
    assert licences.ALLOWED_FAMILIES == {"cc-by", "cc-by-sa", "cc0"}
    assert licences.family_from_code("CC BY-NC-ND") not in licences.ALLOWED_FAMILIES


# --- JATS reader -----------------------------------------------------------------------------------------

ALI = 'xmlns:ali="http://www.niso.org/schemas/ali/1.0/"'
XL = 'xmlns:xlink="http://www.w3.org/1999/xlink"'
BY4 = "https://creativecommons.org/licenses/by/4.0/"


def jats_doc(license_inner: str, license_attrs: str = "", body: str | None = None) -> bytes:
    body_xml = f"<body>{body}</body>" if body is not None else ""
    return (
        f"<article {ALI} {XL}><front><article-meta><permissions>"
        f"<license {license_attrs}>{license_inner}</license></permissions></article-meta></front>{body_xml}</article>"
    ).encode()


@pytest.mark.parametrize(
    "doc, form",
    [
        (jats_doc(f"<ali:license_ref>{BY4}</ali:license_ref>"), "ali:license_ref"),
        (jats_doc("<license-p>Open access.</license-p>", f'xlink:href="{BY4}"'), "license@xlink:href"),
        (
            jats_doc(f'<license-p>Under <ext-link xlink:href="{BY4}">CC BY</ext-link>.</license-p>'),
            "license-p/ext-link",
        ),
    ],
)
def test_licence_found_in_each_of_the_three_forms(doc, form):
    facts = jats.read_jats(doc)
    assert facts.licence_url == BY4
    assert facts.licence_form == form


def test_free_text_licence_gives_none_not_a_guess():
    facts = jats.read_jats(jats_doc("<license-p>This article is open access.</license-p>"))
    assert facts.licence_url is None
    assert facts.licence_form == "none"


def test_body_words_counted_and_zero_without_body():
    assert jats.read_jats(jats_doc("", body="<sec><p>one two three</p><p>four</p></sec>")).body_words == 4
    assert jats.read_jats(jats_doc("")).body_words == 0


@pytest.mark.parametrize(
    "pmcid, family", [("PMC176545", "cc-by"), ("PMC10009416", "cc-by"), ("PMC11370360", "cc-by-nc-nd")]
)
def test_real_fixture_licences(pmcid, family):
    facts = jats.read_jats((FIXTURES / f"{pmcid}.permissions.xml").read_bytes())
    assert licences.family_and_version_from_url(facts.licence_url)[0] == family


def test_fixtures_carry_no_personal_data():
    for path in FIXTURES.iterdir():
        assert records.scan_for_leaks(path.read_text(encoding="utf-8")) == [], path.name


# --- topics and the overlap rule ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title, topic",
    [
        ("Metformin dosing in type 2 diabetes", "type-2-diabetes"),
        ("Liver fat in NAFLD: a cohort", "fatty-liver-disease"),
        ("MASLD and type 2 diabetes: shared pathways", "fatty-liver-disease"),  # both named -> tie-break
        ("GLP-1 receptor agonists: a review", "fatty-liver-disease"),  # neither named -> tie-break
        (None, "fatty-liver-disease"),
        ("Non-alcoholic Fatty Liver in adolescents", "fatty-liver-disease"),
    ],
)
def test_title_decides_overlap_with_fatty_liver_as_tie_break(title, topic):
    assert topics.assign_topic(title) == topic


def test_topic_queries_carry_every_common_filter():
    for topic in topics.TOPIC_TERMS:
        query = topics.topic_query(topic)
        for part in ("OPEN_ACCESS:y", "IN_PMC:y", 'LICENSE:"cc by-sa"', "NOT SRC:PPR", "retracted publication"):
            assert part in query


# --- clients (stubbed network) ---------------------------------------------------------------------------


class StubFetcher:
    """Answers search URLs from a function of the decoded query; counts calls."""

    def __init__(self, answer):
        self.answer = answer
        self.queries: list[str] = []

    def get(self, url: str) -> bytes:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["query"][0]
        self.queries.append(query)
        return json.dumps(self.answer(query)).encode()


def test_core_lookup_falls_back_for_ids_the_batch_misses():
    # The real behaviour seen in the probe: the batch omits an article that a lone lookup finds.
    def answer(query):
        if query.startswith("PMCID:("):
            return {"resultList": {"result": [{"pmcid": "PMC1"}]}}
        return {"resultList": {"result": [{"pmcid": query.removeprefix("PMCID:")}]}}

    stub = StubFetcher(answer)
    stats: dict = {}
    found = sources.core_records(stub, ["PMC2", "PMC1"], stats)
    assert set(found) == {"PMC1", "PMC2"}
    assert stats == {"asked": 2, "batched": 1, "fallback": 1}


def test_core_lookup_never_returns_a_record_for_a_different_id():
    stub = StubFetcher(lambda query: {"resultList": {"result": [{"pmcid": "PMC999"}]}})
    assert sources.core_records(stub, ["PMC1"]) == {}


def test_versions_parsed_from_a_bucket_listing():
    listing = (
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<CommonPrefixes><Prefix>PMC11370360.1/</Prefix></CommonPrefixes>"
        b"<CommonPrefixes><Prefix>PMC11370360.2/</Prefix></CommonPrefixes>"
        b"<CommonPrefixes><Prefix>PMC113703600.1/</Prefix></CommonPrefixes>"  # a different, longer id
        b"</ListBucketResult>"
    )

    class ListingFetcher:
        def get(self, url):
            return listing

    assert sources.list_versions(ListingFetcher(), "PMC11370360") == [1, 2]


def test_md5_read_from_the_published_xml_url():
    assert sources.md5_from_xml_url("s3://pmc-oa-opendata/PMC1.1/PMC1.1.xml?md5=abc123") == "abc123"
    assert sources.md5_from_xml_url(None) is None
