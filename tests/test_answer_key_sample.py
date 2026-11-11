"""Tests for the answer-key sample: largest-remainder shares, eligibility, the seeded orders, the draw, the
private plant pool and the chunk-file check. Most run on small hand-made articles; the last ones run on the real
frozen chunks and skip on a fresh clone (no downloaded tokenizers or no chunk file).
"""

# random.Random: the tie-break generator handed to allocate()
import random

# pytest: raises, skipif, tmp_path
import pytest

from navigator.answer_key import CHUNKS_SHA256, MIN_BODY_TOKENS
from navigator.answer_key.sample import (
    SampleError,
    allocate,
    chunk_order,
    draw,
    eligible_chunks,
    load_chunks,
    plant_hash,
    section_mix,
)

# The manifest's strata sizes per topic (MEASURED from manifest/manifest.json, 500 articles).
PER_TOPIC = {
    "other-research-article": 100,
    "review": 60,
    "meta-analysis-or-systematic-review": 40,
    "randomized-controlled-trial": 40,
    "unspecified": 10,
}
TOPICS = ("fatty-liver-disease", "type-2-diabetes")
SIZES = {f"{t}|{b}": n for t in TOPICS for b, n in PER_TOPIC.items()}


def test_allocate_gives_the_planned_sample_and_plant_shares():
    # 150 of 500 is exactly 30 percent, so every stratum gets its exact share
    sample = allocate(SIZES, 150, random.Random(1))
    for topic in TOPICS:
        assert [sample[f"{topic}|{b}"] for b in PER_TOPIC] == [30, 18, 12, 12, 3]
    # 10 plants: 2 / 1.2 / 0.8 / 0.8 / 0.2 per topic -> 2 / 1 / 1 / 1 / 0 (the four 0.8s take the 4 spare units)
    plants = allocate(SIZES, 10, random.Random(1))
    for topic in TOPICS:
        assert [plants[f"{topic}|{b}"] for b in PER_TOPIC] == [2, 1, 1, 1, 0]
    assert sum(sample.values()) == 150 and sum(plants.values()) == 10


def test_allocate_breaks_ties_by_seed_not_by_name():
    three = {"a": 1, "b": 1, "c": 1}
    winners = {next(k for k, v in allocate(three, 1, random.Random(seed)).items() if v) for seed in range(30)}
    assert len(winners) > 1  # a name-based tie-break would always pick the same stratum
    assert allocate(three, 1, random.Random(7)) == allocate(three, 1, random.Random(7))


def test_allocate_refuses_more_than_there_is():
    with pytest.raises(SampleError):
        allocate({"a": 2}, 3, random.Random(0))


def chunk(pmcid: str, order: int, words: int) -> dict:
    return {"pmcid": pmcid, "order": order, "id": f"{pmcid}-{order}", "body": "w " * words, "path": "Results"}


def word_count(text: str) -> int:
    return len(text.split())


def test_eligibility_uses_the_body_count_and_keeps_reading_order():
    chunks = [chunk("P1", 2, 200), chunk("P1", 0, 150), chunk("P1", 1, 40), chunk("P2", 0, 127)]
    by_article, counts = eligible_chunks(chunks, word_count, floor=128)
    assert by_article == {"P1": ["P1-0", "P1-2"]}  # the 40 and 127 bodies are under the floor
    assert counts == {"chunks": 4, "under_floor": 2, "eligible": 2}


def test_chunk_order_is_a_reproducible_permutation_independent_of_other_articles():
    ids = [f"c{i}" for i in range(12)]
    first = chunk_order("PMC1", ids)
    assert sorted(first) == sorted(ids) and first == chunk_order("PMC1", ids)
    assert first != ids or chunk_order("PMC2", ids) != ids  # a real shuffle, not the identity
    assert chunk_order("PMC2", ids) != first  # seeded per article: one article's order is its own
    assert chunk_order("PMC1", ids, seed=1) != first


def articles_and_eligible(per_stratum: dict[str, int]):
    articles, eligible = [], {}
    for key, n in per_stratum.items():
        topic, bucket = key.split("|")
        for i in range(n):
            pmcid = f"PMC{bucket[:3]}{topic[:3]}{i:03d}"
            articles.append({"pmcid": pmcid, "topic": topic, "bucket": bucket})
            eligible[pmcid] = [f"{pmcid}-c{j}" for j in range(3)]
    return articles, eligible


def all_drawn(record: dict) -> list[str]:
    return [e["pmcid"] for s in record["strata"].values() for e in s["drawn"]]


def test_draw_takes_exact_counts_and_no_article_twice():
    articles, eligible = articles_and_eligible(SIZES)
    result = draw(articles, eligible, salt="s1")
    record = result.record
    for topic in TOPICS:
        assert [record["drawn_per_stratum"][f"{topic}|{b}"] for b in PER_TOPIC] == [30, 18, 12, 12, 3]
    drawn = all_drawn(record)
    reserve = [p for s in record["strata"].values() for p in s["reserve"]]
    assert len(drawn) == 150 and len(set(drawn)) == 150
    assert not set(drawn) & set(reserve) and len(drawn) + len(reserve) == 500
    plants = [e["pmcid"] for entries in result.plants["plants"].values() for e in entries]
    assert len(plants) == 10 and len(set(plants)) == 10
    assert set(plants) <= set(reserve)  # plants come from the reserve, never from the drawn articles


def test_draw_is_reproducible_and_the_salt_moves_only_the_plants():
    articles, eligible = articles_and_eligible(SIZES)
    a, b = draw(articles, eligible, salt="s1"), draw(articles, eligible, salt="s1")
    assert a.record == b.record and a.plants == b.plants
    others = [draw(articles, eligible, salt=f"other{i}") for i in range(5)]
    assert all(o.record["strata"] == a.record["strata"] for o in others)  # the sample never depends on the salt
    assert any(o.plants["plants"] != a.plants["plants"] for o in others)


def test_committed_record_does_not_reveal_the_plants():
    articles, eligible = articles_and_eligible(SIZES)
    result = draw(articles, eligible, salt="s1")
    plants = {e["pmcid"] for entries in result.plants["plants"].values() for e in entries}
    # every plant is still listed in its stratum's reserve, so no gap in the committed record points at one
    for key, stratum in result.record["strata"].items():
        assert len(stratum["drawn"]) + len(stratum["reserve"]) == SIZES[key]
    assert "s1" not in str(result.record) and not any(p in str(result.record["plant_pool"]) for p in plants)
    # the published hash checks out once the salt is revealed
    listed = {k: [e["pmcid"] for e in v] for k, v in result.plants["plants"].items()}
    assert plant_hash(listed, "s1") == result.record["plant_pool"]["salted_sha256"]
    assert plant_hash(listed, "s2") != result.record["plant_pool"]["salted_sha256"]


def test_an_ineligible_chunk_is_never_in_any_order_and_an_empty_article_stops():
    chunks = [chunk("PMCa", 0, 300), chunk("PMCa", 1, 20), chunk("PMCa", 2, 200)]
    eligible, _ = eligible_chunks(chunks, word_count, floor=MIN_BODY_TOKENS)
    articles = [{"pmcid": "PMCa", "topic": "t", "bucket": "b"}, {"pmcid": "PMCb", "topic": "t", "bucket": "b"}]
    eligible["PMCb"] = ["PMCb-0"]
    record = draw(articles, eligible, salt="s", size=2, plant_size=0).record
    orders = [cid for e in record["strata"]["t|b"]["drawn"] for cid in e["chunks"]]
    assert "PMCa-1" not in orders
    with pytest.raises(SampleError):
        draw(articles, {"PMCa": eligible["PMCa"]}, salt="s", size=1, plant_size=0)


def test_section_mix_counts_abstract_and_distinct_sections():
    record = {"strata": {"t|b": {"drawn": [{"chunks": ["x"]}, {"chunks": ["y"]}, {"chunks": ["z"]}]}}}
    paths = {"x": "Abstract > Background", "y": "Results > Main", "z": "Results"}
    assert section_mix(record, paths) == {"abstract": 1, "not_abstract": 2, "distinct_top_level_sections": 2}


def test_a_chunk_file_that_is_not_the_frozen_one_is_refused(tmp_path):
    other = tmp_path / "chunks.jsonl"
    other.write_text('{"id": "x"}', encoding="utf-8")
    with pytest.raises(SampleError):
        load_chunks(other, tmp_path / "unused.json")


# ---- on the real frozen chunks and downloaded tokenizers (skipped on a fresh clone) ---------------------------
def _real_context():
    try:
        from navigator.answer_key.sample import CHUNKS_FILE
        from navigator.chunks.run import load_context

        if not CHUNKS_FILE.exists():
            return None
        return load_context()
    except Exception:  # noqa: BLE001 - any failure to find the files means "not available here": skip
        return None


REAL = _real_context()
needs_real = pytest.mark.skipif(REAL is None, reason="frozen chunks or tokenizer files not present")


@needs_real
def test_real_draw_matches_the_planned_numbers():
    from navigator.answer_key.sample import run

    binding = [c.key for c in REAL.checks if c.binds]
    assert sorted(binding) == ["bge-small", "medcpt-article", "medcpt-cross", "minilm-cross"]
    record = run(REAL.measure, binding, salt="test-salt").record
    # measured 2026-11-08 by recounting bodies: 846 under the floor, 11,518 eligible (the tokens field gives 626)
    assert record["eligibility"]["under_floor"] == 846 and record["eligibility"]["eligible"] == 11518
    assert record["eligibility"]["articles"] == 500 and record["eligibility"]["fewest_eligible_in_an_article"] == 3
    assert sum(record["drawn_per_stratum"].values()) == 150
    assert len(set(all_drawn(record))) == 150
    assert CHUNKS_SHA256.startswith("81fc548f")
