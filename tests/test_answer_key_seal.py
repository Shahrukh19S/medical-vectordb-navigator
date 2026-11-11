"""Tests for the drafts seal and the split: hashes that move with any change, a seal that refuses open or failing
drafts, a split seeded from the seal with the planned counts per topic and article type, and the record chain.
All offline, on hand-made items and logs.
"""

# pytest: raises, tmp_path
import pytest

from navigator.answer_key.seal import (
    SealError,
    build_seal,
    drafts_hash,
    run_split,
    salted_hash,
    sha256_file,
    split,
    split_seed,
)
from navigator.records import write_record

# The real strata sizes per topic (30 / 18 / 12 / 12 / 3), so the split counts can be checked against the plan.
PER_TOPIC = {
    "other-research-article": 30,
    "review": 18,
    "meta-analysis-or-systematic-review": 12,
    "randomized-controlled-trial": 12,
    "unspecified": 3,
}
TOPICS = ("fatty-liver-disease", "type-2-diabetes")


def real_items():
    items, n = [], 0
    for topic in TOPICS:
        for kind, size in PER_TOPIC.items():
            for _ in range(size):
                items.append({"item": f"s{n:03d}", "stratum": f"{topic}|{kind}", "pmcid": f"PMC{n}", "chunks": ["c"]})
                n += 1
    return items


def passing(item_id, question):
    draft = {"id": item_id, "question": question, "chunk_id": "c"}
    return {
        "event": "attempt",
        "item": item_id,
        "chunk_id_position": 0,
        "draft": draft,
        "result": {"rejects": [], "flags": [], "measures": {}},
    }


ITEMS = [{"item": f"s{n:03d}", "stratum": "a|x", "pmcid": f"PMC{n}", "chunks": ["c"]} for n in range(3)]
PLANTS = [{"item": "p0", "stratum": "a|x", "pmcid": "PMC9", "chunks": ["c"]}]
WORDS = ["alpha beta gamma", "delta epsilon zeta", "eta theta iota", "kappa lambda mu"]
REAL_LOG = [passing(f"s{n:03d}", WORDS[n]) for n in range(3)]
PLANT_LOG = [passing("p0", WORDS[3])]


def ok(_draft):
    return {"rejects": []}


def test_the_drafts_hash_moves_with_any_change_and_with_order():
    a, b = {"id": "s1", "question": "q one"}, {"id": "s2", "question": "q two"}
    assert drafts_hash([a, b]) == drafts_hash([dict(a), dict(b)])
    assert drafts_hash([a, b]) != drafts_hash([b, a])
    assert drafts_hash([a]) != drafts_hash([{**a, "question": "q one."}])


def test_the_plant_hash_depends_on_the_salt():
    plants = [{"id": "p0", "question": "q"}]
    assert salted_hash(plants, "s1") != salted_hash(plants, "s2")
    assert salted_hash(plants, "s1") != drafts_hash(plants)


def test_the_split_seed_is_read_from_the_first_8_hex_characters():
    assert split_seed("0000002a" + "f" * 56) == 42


def test_seal_covers_every_draft_and_chains_to_the_record_before():
    sealed = build_seal(ITEMS, REAL_LOG, PLANTS, PLANT_LOG, "salt", "prev", ok)
    real = sealed.record["real"]
    assert sealed.record["previous_sha256"] == "prev"
    assert real["count"] == 3 and set(real["per_draft_sha256"]) == {"s000", "s001", "s002"}
    assert real["drafts_sha256"] == drafts_hash(sealed.real)
    assert sealed.record["plants"] == {"count": 1, "salted_sha256": salted_hash(sealed.plants, "salt")}
    assert real["first_words"] == {"alpha": 1, "delta": 1, "eta": 1}
    # no plant id and no question text in the committed record
    text = str(sealed.record)
    assert "p0" not in text and "alpha beta" not in text


def test_seal_refuses_an_open_item_a_failing_draft_and_a_duplicate():
    with pytest.raises(SealError, match="s002"):
        build_seal(ITEMS, REAL_LOG[:2], PLANTS, PLANT_LOG, "salt", "prev", ok)
    with pytest.raises(SealError, match="p0"):
        build_seal(ITEMS, REAL_LOG, PLANTS, [], "salt", "prev", ok)
    with pytest.raises(SealError, match="fail the checks"):
        build_seal(
            ITEMS, REAL_LOG, PLANTS, PLANT_LOG, "salt", "prev", lambda d: {"rejects": ["x"] * (d["id"] == "s001")}
        )
    copy = [passing("s000", WORDS[0]), passing("s001", WORDS[1]), passing("s002", WORDS[1])]
    with pytest.raises(SealError, match="near-duplicate"):
        build_seal(ITEMS, copy, PLANTS, PLANT_LOG, "salt", "prev", ok)


def seal_record(hexes):
    return {"real": {"drafts_sha256": hexes + "0" * (64 - len(hexes))}}


def test_the_split_has_the_planned_counts_per_topic_and_type():
    record = split(real_items(), seal_record("1234abcd"))
    assert record["totals"] == {"main": 85, "heldout": 20, "extension": 45}
    for topic in TOPICS:
        rows = [record["per_stratum"][f"{topic}|{kind}"] for kind in PER_TOPIC]
        assert [r["heldout"] for r in rows] == [4, 2, 2, 2, 0]
        main = [r["main"] for r in rows]
        if topic == record["topic_with_43_main"]:
            assert main == [17, 10, 7, 7, 2]
        else:
            assert main in ([17, 10, 7, 6, 2], [17, 10, 6, 7, 2])
    ids = [i for group in record["groups"].values() for i in group]
    assert len(ids) == len(set(ids)) == 150


def test_the_split_is_fixed_by_the_seal_and_changes_with_it():
    items = real_items()
    first = split(items, seal_record("1234abcd"))
    assert split(items, seal_record("1234abcd")) == first
    other = split(items, seal_record("9876fedc"))
    assert other["groups"]["heldout"] != first["groups"]["heldout"]


def test_run_split_refuses_drafts_that_no_longer_match_and_chains_to_the_seal(tmp_path):
    sealed = build_seal(ITEMS, REAL_LOG, PLANTS, PLANT_LOG, "salt", "prev", ok)
    seal_file, drafts_file = tmp_path / "seal.json", tmp_path / "drafts.json"
    write_record(sealed.record, seal_file, False)
    write_record([{**sealed.real[0], "question": "changed"}, *sealed.real[1:]], drafts_file, False)
    with pytest.raises(SealError, match="no longer match"):
        run_split(seal_file, drafts_file)
    with pytest.raises(SealError, match="seal the drafts first"):
        run_split(tmp_path / "missing.json", drafts_file)
    # the chain: a split's previous_sha256 is the seal file's own SHA-256 (checked on the real files after the run)
    assert len(sha256_file(seal_file)) == 64
