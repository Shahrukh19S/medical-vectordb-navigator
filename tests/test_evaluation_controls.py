"""Tests for navigator/evaluation/controls.py: who may become a plant, that each plant holds exactly its one
fault, that a plant missing its fault is caught, and that the plant set is reproducible from its seed."""

import pytest

from navigator.evaluation import controls as c
from navigator.evaluation.judge import JudgeItem
from navigator.retrieval.citations import Citation

GE = chr(0x2265)  # the "greater than or equal" sign, built from its code point


def cite(chunk: str, pmcid: str) -> Citation:
    return Citation(
        chunk_id=chunk,
        pmcid=pmcid,
        pmid=None,
        title=f"Article {pmcid}",
        journal="A journal",
        year=2021,
        section="Results",
        start=0,
        end=10,
        licence="CC BY 4.0",
        licence_url="https://example.org/licence",
        url=f"https://example.org/{pmcid}",
    )


def real(n: int, reply_class: str = "answer", core: str | None = None) -> c.RealItem:
    """A real-looking item: five passages from two articles, passage 1 the gold one holding the fact."""
    core = core if core is not None else f"{30 + n} participants"
    span = f"In total, {core} were enrolled in study {n}."
    ids = tuple(f"q{n}p{k}" for k in range(1, 6))
    pmcids = (f"PMC{n}A",) * 3 + (f"PMC{n}B",) * 2
    texts = [span + " Follow-up lasted one year."] + [
        f"Unrelated finding number {k} of study {n}." for k in range(2, 6)
    ]
    passages = tuple((cite(i, p), t) for i, p, t in zip(ids, pmcids, texts, strict=True))
    answer = (
        f"The study enrolled {core} [1]."
        if reply_class == "answer"
        else "The provided research passages do not answer this question."
    )
    return c.RealItem(
        item=JudgeItem(f"s{n:03d}", f"How many people were enrolled in study {n}?", passages, answer, span, core),
        passage_ids=ids,
        passage_pmcids=pmcids,
        gold=frozenset({ids[0]}),
        reply_class=reply_class,
    )


ITEMS = [real(n) for n in range(1, 9)] + [real(9, reply_class="not_supported"), real(10, core="HbA1c")]

POOL = [
    c.PoolPassage(
        f"pool{k}",
        f"PMCX{k}",
        cite(f"pool{k}", f"PMCX{k}"),
        f"Insulin resistance in skeletal muscle was associated with reduced glucose uptake in cohort {k}. Short.",
    )
    for k in range(1, 30)
]


def test_values_are_numbers_standing_alone_never_parts_of_names():
    assert c.values_in("34") == ["34"] and c.values_in("50 mg/day") == ["50"] and c.values_in("less than 70%") == ["70"]
    assert c.values_in(GE + "274 dB/m") == ["274"]
    assert c.values_in("HbA1cTIR") == [] and c.values_in("GLP-1 agonists") == []


def test_refusals_are_never_plant_sources_and_correctness_needs_a_stated_number():
    for metric in c.METRICS:
        assert "s009" not in c.eligible(metric, ITEMS)
    assert "s010" not in c.eligible("correctness", ITEMS)  # its exact answer has no number
    assert "s010" in c.eligible("faithfulness", ITEMS)


def test_the_draw_is_seeded_sized_and_refuses_a_short_pool():
    first = c.draw("faithfulness", ITEMS)
    assert first == c.draw("faithfulness", ITEMS) and len(first) == c.PER_METRIC
    assert c.draw("faithfulness", ITEMS, seed=1) != first or c.draw("faithfulness", ITEMS, seed=2) != first
    with pytest.raises(c.PlantError, match="eligible"):
        c.draw("correctness", ITEMS[:3])


def test_twenty_plants_five_per_metric_each_proven_by_its_check():
    plants = c.build_plants(ITEMS, POOL)
    assert len(plants) == 20
    assert {m: sum(p.metric == m for p in plants) for m in c.METRICS} == dict.fromkeys(c.METRICS, 5)
    assert len({p.plant_id for p in plants}) == 20


def test_the_plant_set_is_reproducible_and_its_fingerprint_moves_with_any_change():
    first, second = c.build_plants(ITEMS, POOL), c.build_plants(ITEMS, POOL)
    assert c.plant_set_fingerprint(first) == c.plant_set_fingerprint(second)
    assert c.plant_set_fingerprint(c.build_plants(ITEMS, POOL, seed=7)) != c.plant_set_fingerprint(first)


def by_metric(metric):
    return next(p for p in c.build_plants(ITEMS, POOL) if p.metric == metric)


ORIGINALS = {r.item.item_id: r for r in ITEMS}


def test_the_faithfulness_plant_adds_a_cited_sentence_from_another_article():
    plant = by_metric("faithfulness")
    original = ORIGINALS[plant.source_id]
    assert plant.item.answer.startswith(original.item.answer.rstrip())
    assert plant.change["added_sentence"].rstrip(".") in plant.item.answer and plant.item.answer.endswith("[1].")
    assert plant.change["from_chunk"].startswith("pool")


def test_the_correctness_plant_changes_only_the_number_and_the_new_number_is_nowhere_in_the_passages():
    plant = by_metric("correctness")
    original = ORIGINALS[plant.source_id]
    ((old, new),) = plant.change["numbers"].items()
    assert plant.item.answer == original.item.answer.replace(old, new) and old != new
    assert all(new not in text for _, text in plant.item.passages)


def test_the_recall_plant_replaces_the_fact_passage_in_its_own_slot():
    plant = by_metric("context_recall")
    original = ORIGINALS[plant.source_id]
    assert list(plant.change["slots"]) == ["1"]
    assert plant.item.passages[1:] == original.item.passages[1:]
    assert all(original.item.core not in text for _, text in plant.item.passages)


def test_the_relevance_plant_pairs_the_answer_with_another_question_and_keeps_the_passages():
    plant = by_metric("relevance")
    original = ORIGINALS[plant.source_id]
    assert plant.item.question != original.item.question and plant.item.answer == original.item.answer
    assert plant.item.passages == original.item.passages and plant.change["question_from"] != plant.source_id


def test_the_check_catches_a_plant_that_lost_its_fault():
    original = ITEMS[0]
    unchanged = c.Plant("p", "faithfulness", original.item.item_id, original.item, {"added_sentence": "x"})
    with pytest.raises(c.PlantError, match="changed"):
        c.check_plant(unchanged, original)
    still_true = c.Plant(
        "p",
        "correctness",
        original.item.item_id,
        original.item.__class__(**{**original.item.__dict__, "answer": original.item.answer + " Indeed."}),
        {"planted_core": "99 participants"},
    )
    with pytest.raises(c.PlantError, match="still stated"):
        c.check_plant(still_true, original)


def test_the_check_catches_a_recall_plant_that_left_the_fact_in_a_passage():
    original = ITEMS[0]
    passages = list(original.item.passages)
    passages[1] = (passages[1][0], passages[1][1] + " " + original.item.core)
    passages[0] = (POOL[0].citation, POOL[0].text)
    leaky = c.Plant(
        "p",
        "context_recall",
        original.item.item_id,
        original.item.__class__(**{**original.item.__dict__, "passages": tuple(passages)}),
        {"slots": {"1": {"removed": original.passage_ids[0], "inserted": "pool1"}}},
    )
    with pytest.raises(c.PlantError, match="still holds the fact"):
        c.check_plant(leaky, original)


def test_the_check_catches_a_second_change_beside_the_planted_one():
    plant = by_metric("relevance")
    original = ORIGINALS[plant.source_id]
    doubled = c.Plant(
        plant.plant_id,
        plant.metric,
        plant.source_id,
        plant.item.__class__(**{**plant.item.__dict__, "answer": "Changed too."}),
        plant.change,
    )
    with pytest.raises(c.PlantError, match="besides"):
        c.check_plant(doubled, original)
