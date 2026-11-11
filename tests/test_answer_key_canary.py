"""Tests for the check-items: one per run in the last item's second half, a reordered copy of its source passage,
relabelled candidates, a private map that leads back, and translation that drops the check-item. All offline.
"""

# random.Random: a fixed generator for the reorder test
import random

from navigator.answer_key.canary import CANARY, build_run, canary_label, reorder, sentences, translate

SOURCE = "Title X" + chr(10) * 2 + "First point here. Second point follows. Third one ends it."


def review(item_id, n):
    cands = [{"label": f"C{i:02d}", "text": f"passage {item_id} {i}."} for i in range(1, n + 1)]
    return {
        "id": item_id,
        "question": "q?",
        "source_passage": SOURCE,
        "answer_span": "Second point follows.",
        "candidates": cands,
    }


def test_reorder_keeps_the_header_and_every_sentence_in_a_different_order():
    out = reorder(SOURCE, random.Random(1))
    header, _, body = out.partition(chr(10) * 2)
    assert header == "Title X" and body != "First point here. Second point follows. Third one ends it."
    assert sorted(sentences(body)) == sorted(["First point here.", "Second point follows.", "Third one ends it."])


def test_one_check_item_in_the_last_item_second_half_and_labels_lead_back():
    items = [("aaa111", review("aaa111", 4)), ("bbb222", review("bbb222", 6))]
    files, labels = build_run("r01", items, "salt")
    item_id, label = canary_label(labels)
    assert item_id == "bbb222"
    assert sum(original == CANARY for m in labels.values() for original in m.values()) == 1
    texts = [c["label"] for c in files["bbb222"]["candidates"]]
    assert texts.index(label) >= 6 // 2 and len(texts) == 7
    assert [c["label"] for c in files["aaa111"]["candidates"]] == ["C01", "C02", "C03", "C04"]
    originals = sorted(o for o in labels["bbb222"].values() if o != CANARY)
    assert originals == [f"C{i:02d}" for i in range(1, 7)]


def test_an_item_with_no_candidates_still_gets_its_check_item():
    files, labels = build_run("r02", [("ccc333", review("ccc333", 0))], "salt")
    assert canary_label(labels) == ("ccc333", "C01") and len(files["ccc333"]["candidates"]) == 1


def test_the_same_run_builds_the_same_files_and_another_run_differs():
    items = [("ddd444", review("ddd444", 9))]
    assert build_run("r03", items, "salt") == build_run("r03", items, "salt")
    # the position is seeded per run: across many run ids it is not always the same slot
    slots = {canary_label(build_run(f"r{n:02d}", items, "salt")[1])[1] for n in range(1, 21)}
    assert len(slots) > 1


def test_translate_maps_marks_back_and_drops_the_check_item():
    items = [("eee555", review("eee555", 3))]
    _, labels = build_run("r05", items, "salt")
    _, check = canary_label(labels)
    other = next(lab for lab, orig in labels["eee555"].items() if orig != CANARY)
    output = {
        "items": [
            {
                "id": "eee555",
                "also_answers": [{"label": check, "quote": "x"}, {"label": other, "quote": "y"}],
                "flag": None,
            }
        ]
    }
    out = translate(output, labels)
    assert out["items"][0]["also_answers"] == [{"label": labels["eee555"][other], "quote": "y"}]
