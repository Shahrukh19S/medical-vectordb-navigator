"""Offline tests for the audit-set choice: one article per topic x bucket cell, new publishers first, then the
lowest kept share without repeats, and the same seed always giving the same set."""

# module under test
from navigator.text.audit import audit_set, publisher


def fake(n: int, topic: str, bucket: str, prefix: str) -> dict:
    return {
        "pmcid": f"PMC{n}", "topic": topic, "bucket": bucket, "journal": "J", "doi": f"{prefix}/x{n}",
        "pmc_url": f"https://example.org/PMC{n}",
    }  # fmt: skip


ARTICLES = [
    fake(1, "a", "review", "10.1"), fake(2, "a", "review", "10.2"), fake(3, "a", "trial", "10.1"),
    fake(4, "b", "review", "10.3"), fake(5, "b", "trial", "10.1"), fake(6, "b", "trial", "10.4"),
    fake(7, "b", "trial", "10.5"),
]  # fmt: skip
REPORT = {
    "per_article": {a["pmcid"]: {"kept_words": 1000} for a in ARTICLES},
    "checks": {"lowest_kept_share": [{"pmcid": p, "kept_share": s} for p, s in (("PMC1", 0.3), ("PMC7", 0.4))]},
}


def test_one_per_cell_then_lowest_share_without_repeats():
    picked = audit_set(ARTICLES, REPORT, seed=1)
    seeded = [p for p in picked if p["why"].startswith("seeded")]
    assert sorted(p["why"] for p in seeded) == [
        "seeded: a / review", "seeded: a / trial", "seeded: b / review", "seeded: b / trial",
    ]  # fmt: skip
    # four cells, and there are enough publishers for each to be new
    assert len({p["publisher_prefix"] for p in seeded}) == 4
    lowest = [p["pmcid"] for p in picked if p["why"].startswith("lowest")]
    assert len(set(lowest) | {p["pmcid"] for p in seeded}) == len(picked)  # never the same article twice


def test_same_seed_same_set_and_publisher_prefix():
    assert audit_set(ARTICLES, REPORT, seed=7) == audit_set(ARTICLES, REPORT, seed=7)
    assert publisher({"doi": "10.3390/ijms123"}) == "10.3390"
    assert publisher({"doi": None}) == "(no doi)"
