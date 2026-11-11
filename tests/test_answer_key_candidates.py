"""Tests for the whole-corpus candidates: the three routes merged with their sources, the question's own chunk
left out, opaque ids that reveal nothing and stay the same on a re-run, and a private map that leads back.
All offline, on hand-made chunks and a stand-in search.
"""

from navigator.answer_key.candidates import build, candidate_routes, opaque_ids, summary


def chunk(cid, pmcid, body):
    return {"id": cid, "pmcid": pmcid, "header": f"Title {pmcid}", "body": body}


CHUNKS = {
    "g": chunk("g", "PMC1", "gold body"),
    "a2": chunk("a2", "PMC1", "same article"),
    "x": chunk("x", "PMC2", "other article"),
    "y": chunk("y", "PMC3", "another"),
}
BY_ARTICLE = {"PMC1": ["g", "a2"], "PMC2": ["x"], "PMC3": ["y"]}


def search(text, k):
    # the question finds the gold chunk and x; the span finds x and y
    return [("g", 3.0), ("x", 2.0)][:k] if text.startswith("Q") else [("x", 2.5), ("y", 1.0)][:k]


def draft(item_id):
    return {"id": item_id, "chunk_id": "g", "question": f"Q {item_id}?", "span": {"text": "span words"}}


def test_routes_merge_keep_their_sources_and_leave_out_the_own_chunk():
    routes = candidate_routes(draft("s000"), CHUNKS["g"], BY_ARTICLE["PMC1"], search)
    assert routes == {"a2": ["article"], "x": ["question", "span"], "y": ["span"]}


def test_opaque_ids_are_distinct_unguessable_looking_and_reproducible():
    ids = opaque_ids(50, "salt")
    assert len(set(ids)) == 50 and ids == opaque_ids(50, "salt") and ids != opaque_ids(50, "other")
    assert all(not i[0].isdigit() and not (i[0] in "sp" and i[1:].isdigit()) for i in ids)


def test_reviewer_files_hide_items_groups_and_chunk_ids_and_the_map_leads_back():
    entries = [{"item": "s000", "draft": draft("s000")}, {"item": "p0", "draft": draft("p0")}]
    review, private = build(entries, CHUNKS, BY_ARTICLE, search, "salt")
    text = str(review)
    assert "s000" not in text.replace("Q s000?", "") and "'p0'" not in text
    assert not any(cid in [c["label"] for r in review for c in r["candidates"]] for cid in CHUNKS)
    for r in review:
        entry = private[r["id"]]
        assert entry["chunk_id"] == "g"
        labels = [c["label"] for c in r["candidates"]]
        assert labels == sorted(entry["candidates"]) and len(labels) == 3
        assert {v["chunk_id"] for v in entry["candidates"].values()} == {"a2", "x", "y"}
    assert {e["item"] for e in private.values()} == {"s000", "p0"}


def test_the_item_order_is_a_salted_shuffle_reproducible_on_a_re_run():
    entries = [{"item": f"s{n:03d}", "draft": draft(f"s{n:03d}")} for n in range(12)]
    first, _ = build(entries, CHUNKS, BY_ARTICLE, search, "salt")
    again, _ = build(list(reversed(entries)), CHUNKS, BY_ARTICLE, search, "salt")
    assert [r["id"] for r in first] == [r["id"] for r in again]
    order = [r["question"] for r in first]
    assert order != sorted(order)


def test_the_summary_counts_routes_and_names_no_item():
    entries = [{"item": "s000", "draft": draft("s000")}]
    review, private = build(entries, CHUNKS, BY_ARTICLE, search, "salt")
    record = summary(review, private, "prev")
    assert record["route_hits"] == {"question": 1, "span": 2, "article": 1}
    assert record["candidates_total"] == 3 and record["previous_sha256"] == "prev"
    assert "s000" not in str(record)
