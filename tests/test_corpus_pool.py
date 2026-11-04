"""Offline tests for the bucket rule and its settings, and the pool snapshot (paging, merge, sort)."""

# json: stub search responses
import json

# urllib.parse: read the cursor and query a stub receives
import urllib.parse

# pathlib: the fixture path
from pathlib import Path

# pytest: parametrised cases
import pytest

# modules under test
from navigator.corpus import buckets, pool

PUBMED_ONLY = buckets.BucketSettings(publisher_types_count=False, drop_commentary=False, drop_preprints=False)
PUBLISHER = buckets.BucketSettings(publisher_types_count=True, drop_commentary=False, drop_preprints=False)
STRICT = buckets.BucketSettings(publisher_types_count=True, drop_commentary=True, drop_preprints=True)


# --- bucket rule ---------------------------------------------------------------------------------------------


def test_lite_string_and_core_list_give_the_same_types():
    lite = "Randomized Controlled Trial; journal article"
    core = ["Randomized Controlled Trial", "Journal Article"]
    assert buckets.split_types(lite) == buckets.split_types(core) == {"randomized controlled trial", "journal article"}


@pytest.mark.parametrize(
    "types, bucket",
    [
        ("randomized controlled trial; review; journal article", "randomized-controlled-trial"),  # trial wins
        ("meta-analysis; review; journal article", "meta-analysis-or-systematic-review"),  # MA wins over review
        ("systematic review; journal article", "meta-analysis-or-systematic-review"),
        ("review-article; review; journal article", "review"),
        ("observational study; journal article", "other-research-article"),
        ("journal article", "unspecified"),  # only the generic label
        ("research support, non-u.s. gov't; journal article", "unspecified"),  # funding tags are not a design
        ("a-type-nobody-has-seen; journal article", "unspecified"),  # unknown -> unspecified, never trusted
        (None, "unspecified"),
        ("published erratum", buckets.NOT_AN_ARTICLE),
        ("correction; journal article", buckets.NOT_AN_ARTICLE),
        ("expression of concern", buckets.NOT_AN_ARTICLE),
    ],
)
def test_fixed_part_of_the_rule(types, bucket):
    # Same answer under every setting: these cases do not depend on the bucket settings.
    for settings in (PUBMED_ONLY, PUBLISHER, STRICT):
        assert buckets.bucket_for(types, settings) == bucket


@pytest.mark.parametrize(
    "types, pubmed_only, publisher",
    [
        ("systematic-review; journal article", "unspecified", "meta-analysis-or-systematic-review"),
        ("review-article; journal article", "unspecified", "review"),
        ("research-article; journal article", "unspecified", "other-research-article"),
        # a publisher label is skipped, then the next PubMed label down the order still applies
        ("systematic-review; review; journal article", "review", "meta-analysis-or-systematic-review"),
    ],
)
def test_setting_a_publisher_types(types, pubmed_only, publisher):
    assert buckets.bucket_for(types, PUBMED_ONLY) == pubmed_only
    assert buckets.bucket_for(types, PUBLISHER) == publisher


@pytest.mark.parametrize(
    "types", ["editorial; journal article", "letter", "comment; journal article", "article-commentary"]
)
def test_setting_b_commentary_dropped_or_unspecified(types):
    assert buckets.bucket_for(types, PUBLISHER) == "unspecified"
    assert buckets.bucket_for(types, STRICT) == buckets.NOT_AN_ARTICLE


def test_preprint_setting():
    types = "research-article; preprint; journal article"
    assert buckets.bucket_for(types, PUBLISHER) == "other-research-article"  # kept: its other labels decide
    assert buckets.bucket_for(types, STRICT) == buckets.NOT_AN_ARTICLE


def test_unknown_types_are_reported():
    assert buckets.unknown_types("journal article; something-new") == {"something-new"}
    assert buckets.unknown_types("review; journal article") == set()


def test_vocabularies_do_not_overlap():
    # One spelling in two sets would make the rule's answer depend on set order instead of meaning.
    sets = [
        buckets.NON_ARTICLE_TYPES,
        buckets.COMMENTARY_TYPES,
        buckets.PREPRINT_TYPES,
        buckets.RCT_TYPES_PUBMED,
        buckets.MA_SR_TYPES_PUBMED,
        buckets.MA_SR_TYPES_PUBLISHER,
        buckets.REVIEW_TYPES_PUBMED,
        buckets.REVIEW_TYPES_PUBLISHER,
        buckets.RESEARCH_TYPES_PUBMED,
        buckets.RESEARCH_TYPES_PUBLISHER,
        buckets.GENERIC_TYPES,
    ]
    assert sum(len(s) for s in sets) == len(buckets.known_types())


# --- pool: paging, merge, sort --------------------------------------------------------------------------------


class PagingStub:
    """Serves a topic's results in pages keyed by cursorMark; the last page repeats its cursor (end signal)."""

    def __init__(self, pages_by_topic_word: dict[str, list[list[dict]]]):
        self.pages = pages_by_topic_word

    def get(self, url: str) -> bytes:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        query, cursor = params["query"][0], params["cursorMark"][0]
        word = "diabetes" if "type 2 diabetes" in query else "liver"
        pages = self.pages[word]
        index = 0 if cursor == "*" else int(cursor)
        next_cursor = str(index + 1) if index + 1 < len(pages) else cursor
        total = sum(len(p) for p in pages)
        return json.dumps(
            {"hitCount": total, "nextCursorMark": next_cursor, "resultList": {"result": pages[index]}}
        ).encode()


def lite(pmcid, title, types="journal article", source="MED"):
    """A raw lite search result, as Europe PMC returns it."""
    return {"pmcid": pmcid, "title": title, "pubType": types, "source": source, "pubYear": "2024"}


def slim(*args, **kwargs):
    """The same result after `pool.slim_record`, as `merge_topics` receives it."""
    return pool.slim_record(lite(*args, **kwargs))


def test_collect_walks_every_page_and_stops_when_the_cursor_stops():
    stub = PagingStub({"liver": [[lite("PMC1", "a")], [lite("PMC2", "b")], [lite("PMC3", "c")]], "diabetes": [[]]})
    walk = pool.collect_topic(stub, "fatty-liver-disease", page_size=1)
    assert [r["pmcid"] for r in walk["records"]] == ["PMC1", "PMC2", "PMC3"]
    assert walk["pages"] == 3
    assert walk["hit_count"] == 3


def test_merge_assigns_overlap_by_title_and_sorts_numerically():
    per_topic = {
        "type-2-diabetes": {
            "records": [
                slim("PMC10", "Insulin in type 2 diabetes"),  # both pools, title names diabetes only -> diabetes
                slim("PMC9", "NAFLD and type 2 diabetes"),  # both pools, title names both -> tie-break
                slim("PMC100", "Metformin outcomes"),  # one pool
            ]
        },
        "fatty-liver-disease": {
            "records": [
                slim("PMC10", "Insulin in type 2 diabetes"),
                slim("PMC9", "NAFLD and type 2 diabetes"),
                slim("PMC2", "Steatosis imaging"),
                slim(None, "no id"),
            ]
        },
    }
    merged, facts = pool.merge_topics(per_topic)
    assert [r["pmcid"] for r in merged] == ["PMC2", "PMC9", "PMC10", "PMC100"]  # numeric, not text, order
    by_id = {r["pmcid"]: r for r in merged}
    assert by_id["PMC10"]["topic"] == "type-2-diabetes" and by_id["PMC10"]["topic_rule"] == "title"
    assert by_id["PMC9"]["topic"] == "fatty-liver-disease" and by_id["PMC9"]["topic_rule"] == "tie-break"
    assert by_id["PMC10"]["topics"] == ["fatty-liver-disease", "type-2-diabetes"]  # both listed either way
    assert facts["missing_pmcid"] == 1
    assert facts["topic_rule"] == {"one-pool": 2, "title": 1, "tie-break": 1}


def test_merge_ignores_server_order():
    a = {"type-2-diabetes": {"records": [slim("PMC3", "x"), slim("PMC1", "y")]}, "fatty-liver-disease": {"records": []}}
    b = {"type-2-diabetes": {"records": [slim("PMC1", "y"), slim("PMC3", "x")]}, "fatty-liver-disease": {"records": []}}
    assert pool.merge_topics(a)[0] == pool.merge_topics(b)[0]


def test_summary_counts_buckets_under_both_settings_and_flags_preprint_sources():
    merged, _ = pool.merge_topics(
        {
            "type-2-diabetes": {
                "records": [
                    slim("PMC1", "type 2 diabetes trial", "randomized controlled trial; journal article"),
                    slim("PMC2", "type 2 diabetes review", "review-article; journal article"),
                ]
            },
            "fatty-liver-disease": {"records": [slim("PMC3", "NAFLD", "editorial", source="PPR")]},
        }
    )
    summary = pool.summarise(merged)
    t2d = summary["by_topic"]["type-2-diabetes"]["bucket_commentary_and_preprints_kept"]
    assert t2d["pubmed_only"] == {"randomized-controlled-trial": 1, "unspecified": 1}
    assert t2d["publisher_counts"] == {"randomized-controlled-trial": 1, "review": 1}
    assert summary["by_topic"]["fatty-liver-disease"]["labelled_commentary"] == 1
    assert summary["preprint_source_records"] == 1


def test_every_type_seen_in_the_real_pool_is_recognised():
    # tests/fixtures/pool_pub_types.json: every type label in the 2026-11-04 snapshot (labels and counts only).
    seen = json.loads((Path(__file__).parent / "fixtures" / "pool_pub_types.json").read_text(encoding="utf-8"))
    assert set(seen["type_counts"]) - buckets.known_types() == set()
