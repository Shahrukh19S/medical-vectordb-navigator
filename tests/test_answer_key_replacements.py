"""Tests for step 7 replacements (navigator/answer_key/replacements.py) and the new id series, on synthetic data.

What they prove (the plan's step 7 test list, pass 3 N8):
- a replacement takes the NEXT chunk after the failed one in the seeded order, never an earlier one;
- an article out of chunks takes the stratum's reserve, never a plant article and never one already used;
- "the reserve runs out" counts the reserve WITHOUT its plants, and is a STOP;
- 42 replacements across all rounds do not stop, 43 do; a third round (a round-2 failure) stops;
- a replacement keeps its question's group; an extension item cannot be replaced (it was never checked);
- the seal needs a passing draft for every item, re-checks each, refuses a near-duplicate of any earlier
  sealed draft, and holds no question text;
- the candidate ids: the defaults reproduce step 5's series exactly, a new namespace gives a new series, and
  an id already in use is never given again.
"""

# random and string: the step 5 id generator, written out here so the default series is pinned independently
import random
import string

import pytest

from navigator.answer_key import candidates, replacements
from navigator.records import serialise

GROUPS = {"main": ["s000", "s001"], "heldout": ["s002"], "extension": ["s003"]}
RESERVES = {"t|a": ["P_plant", "P_used", "P_free"]}


def failed(item="s000", chunks=("c0", "c1", "c2"), chunk_id="c0", pmcid="P0"):
    return {"item": item, "stratum": "t|a", "pmcid": pmcid, "chunks": list(chunks), "chunk_id": chunk_id}


def no_reserve(pmcid):
    raise AssertionError(f"the reserve was not needed, yet {pmcid} was asked for")


def plan(entries, replaced_before=0, round_number=1, reserve_chunks=no_reserve, used=()):
    return replacements.plan_round(
        round_number, entries, GROUPS, RESERVES, {"P_plant"}, set(used), replaced_before, reserve_chunks
    )


def test_a_replacement_takes_the_next_chunk_in_the_seeded_order():
    [item] = plan([failed(chunk_id="c1")])
    assert item["chunks"] == ["c2"]
    assert (item["item"], item["replaces"], item["group"], item["from_reserve"]) == ("s000r1", "s000", "main", False)


def test_an_article_out_of_chunks_takes_the_reserve_skipping_plants_and_used_articles():
    asked = []

    def reserve_chunks(pmcid):
        asked.append(pmcid)
        return [f"{pmcid}-c0"]

    [item] = plan([failed(chunk_id="c2")], reserve_chunks=reserve_chunks, used={"P_used"})
    assert (item["pmcid"], item["chunks"], item["from_reserve"]) == ("P_free", ["P_free-c0"], True)
    assert asked == ["P_free"]  # the plant and the used article were never even opened


def test_two_replacements_in_one_round_never_share_a_reserve_article():
    entries = [failed("s000", chunk_id="c2"), failed("s001", chunk_id="c2", pmcid="P1")]
    with pytest.raises(replacements.ReplacementError, match="reserve of t\\|a runs out"):
        plan(entries, reserve_chunks=lambda p: [f"{p}-c0"], used={"P_used"})


def test_the_reserve_runs_out_when_only_plants_are_left():
    with pytest.raises(replacements.ReplacementError, match="STOP: the reserve"):
        plan([failed(chunk_id="c2")], reserve_chunks=lambda p: [f"{p}-c0"], used={"P_used", "P_free"})


def test_42_replacements_do_not_stop_and_43_do():
    assert len(plan([failed()], replaced_before=41)) == 1
    with pytest.raises(replacements.ReplacementError, match="43 replacements, over the limit of 42"):
        plan([failed()], replaced_before=42)


def test_a_round_two_failure_stops():
    with pytest.raises(replacements.ReplacementError, match="STOP: a round-2 replacement failed"):
        plan([failed("s000r2")], round_number=3)


def test_round_two_replaces_round_one_items_only_and_keeps_the_group():
    [item] = plan([failed("s002r1")], round_number=2)
    assert (item["item"], item["replaces"], item["group"]) == ("s002r2", "s002r1", "heldout")
    with pytest.raises(replacements.ReplacementError, match="round 2 replaces round-1 items only"):
        plan([failed("s002")], round_number=2)


def test_an_extension_item_cannot_be_replaced():
    with pytest.raises(replacements.ReplacementError, match="not a checked question"):
        plan([failed("s003")])


def test_ids_and_the_failed_list():
    assert [replacements.base_of(i) for i in ("s127", "s127r1", "s127r2")] == ["s127"] * 3
    assert [replacements.round_of(i) for i in ("s127", "s127r1", "s127r2")] == [0, 1, 2]
    assert not replacements.is_replacement("p3")
    rows = [{"item": "s005", "final": "PASS"}, {"item": "s009", "final": "FAIL"}, {"item": "s001", "final": "FAIL"}]
    assert replacements.failed_in_review(rows) == ["s001", "s009"]


def attempt(item, question, rejects=()):
    draft = {"id": item, "chunk_id": "c1", "question": question, "kept_terms": [], "span": {}, "core": {}}
    return {
        "event": "attempt",
        "item": item,
        "chunk_id_position": 0,
        "attempt": 1,
        "draft": draft,
        "result": {"rejects": list(rejects)},
    }


ITEMS = [
    {"item": "s000r1", "replaces": "s000", "group": "main", "stratum": "t|a", "from_reserve": False, "chunks": ["c1"]}
]
EARLIER = [{"id": "s001", "question": "Which enzyme fell with grape seed extract compared with controls?"}]


def seal(log, recheck=lambda d: {"rejects": []}):
    return replacements.build_seal(1, ITEMS, log, EARLIER, "prev", {"items": "h"}, 0, recheck)


def test_the_seal_needs_a_passing_draft_for_every_item():
    with pytest.raises(replacements.ReplacementError, match="not every replacement has a passing draft: s000r1"):
        seal([attempt("s000r1", "Secret question about lipids?", rejects=["too_long"])])


def test_the_seal_re_runs_the_checks():
    with pytest.raises(replacements.ReplacementError, match="fail the checks when re-run: s000r1"):
        seal([attempt("s000r1", "Secret question about lipids?")], recheck=lambda d: {"rejects": ["copied"]})


def test_the_seal_refuses_a_near_duplicate_of_an_earlier_sealed_draft():
    with pytest.raises(replacements.ReplacementError, match="near-duplicate replacement drafts: s000r1"):
        seal([attempt("s000r1", "Which enzyme fell with grape seed extract compared with controls?")])


def test_the_seal_record_holds_hashes_and_counts_but_no_question_text():
    record, sealed = seal([attempt("s000r1", "Which secret marker about hepatic lipids?")])
    assert [d["id"] for d in sealed] == ["s000r1"]
    assert record["drafts_sha256"] == replacements.drafts_hash(sealed)
    assert record["replacements"] == {
        "this_round": 1,
        "all_rounds": 1,
        "limit": 42,
        "per_stratum_this_round": {"t|a": 1},
    }
    assert (record["replaces"], record["groups"], record["previous_sha256"]) == (
        {"s000r1": "s000"},
        {"s000r1": "main"},
        "prev",
    )
    assert "secret" not in serialise(record)  # only the first word ("Which") is recorded, by design


def legacy_opaque_ids(count, salt, length=6):
    """Step 5's generator exactly as it was written before step 7 (pins the default series)."""
    rng = random.Random(f"candidates:{salt}")
    alphabet = string.ascii_lowercase + string.digits
    ids = []
    while len(ids) < count:
        new = "".join(rng.choice(alphabet) for _ in range(length))
        if new not in ids and not new[0].isdigit():
            ids.append(new)
    return ids


def test_the_default_id_series_is_unchanged_and_a_new_namespace_is_disjoint():
    old = legacy_opaque_ids(115, "salt")
    assert candidates.opaque_ids(115, "salt") == old
    new = candidates.opaque_ids(50, "salt", namespace="replacements-1", taken=frozenset(old))
    assert len(set(new)) == 50 and not set(new) & set(old)
    blocked = candidates.opaque_ids(3, "salt", taken=frozenset(old[:1]))
    assert old[0] not in blocked and blocked[:2] == old[1:3]
