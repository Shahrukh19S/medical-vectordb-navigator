"""Planted faults: copies of real answers with one known fault each, made by code, to test a judge.

A judge is only worth trusting if it notices a fault we KNOW is there. Each planted item ("plant") is built
from one real graded item (its "original") by changing exactly one thing, so the right movement of one grade is
known in advance:
- faithfulness: one real sentence from a DIFFERENT article (never one of the five passages) is added to the
  answer, cited like the answer's other statements. The judge should find at least one more unsupported claim.
- correctness: the numbers inside the answer's stated fact are changed (for example "34" becomes "37"), nothing
  else. Only answers that state the key's exact answer word for word, with a real number in it, qualify. The
  judge's correctness grade should drop.
- context recall: every passage that code can identify as holding the fact (the key's gold passages, and any
  passage containing the reference sentence or the exact answer word for word) is replaced by a passage from an
  unrelated article, in the same slot. The judge should say no passage holds the fact. Limit: a paraphrase of
  the fact inside some other passage is invisible to code; the originals are checked by the judge too, and the
  plant counts as caught only relative to its original's grades.
- relevance: the answer is paired with a different question (the original's passages kept). The judge should
  say the answer does not address the question.

Which originals become plants is drawn by a fixed seed from a rule written down first (`eligible`), never
picked by hand. A real answer that is a refusal is never a plant source: it has no stated fact to break.
Every plant is checked by code after it is built (`check_plant`): a plant that does not hold its fault is an
error, never a silent pass.
"""

from __future__ import annotations

# hashlib: one fingerprint for the whole plant set, written into the pre-registration
import hashlib

# json: the fingerprint is taken over a canonical JSON form
import json

# random: the seeded draws (which originals, which foreign sentence, which replacement passage, which number)
import random

# re: numbers inside the exact answer; sentence boundaries in a foreign passage
import re

# dataclasses: one real item, one plant, one candidate replacement passage
from dataclasses import dataclass, field, replace

from navigator.evaluation.judge import JudgeItem
from navigator.retrieval.citations import Citation

METRICS = ("faithfulness", "correctness", "context_recall", "relevance")
PER_METRIC = 5  # plants per metric: 20 in all
PLANT_SEED = 20261204  # fixed before any plant was built

# Reply classes that are refusals: never a plant source.
REFUSAL_CLASSES = ("not_supported", "did_not_follow")

# A number that stands as a value: not glued to letters on either side, so "HbA1c" or "GLP-1" never count, while
# "34", "50 mg/day", "70%" and "274 dB/m" do.
VALUE = re.compile(r"(?<![\w.\-])\d+(?:\.\d+)?(?![\w])")

# A foreign sentence: ends with a full stop followed by a space and a capital, or ends the text.
SENTENCE = re.compile(r"[A-Z][^.!?]*[.]")
SENTENCE_CHARS = (60, 220)  # long enough to be a claim, short enough to be one claim

CITATION = re.compile(r"\[(\d+)\]")


class PlantError(ValueError):
    """A plant could not be built or does not hold its fault."""


@dataclass(frozen=True)
class RealItem:
    """A real answer with what the plant rules need beside what the judge sees.

    Attributes:
        item: What the judge is shown.
        passage_ids: The five chunk ids handed on, in order.
        passage_pmcids: The article of each of the five.
        gold: Every chunk id that counts as holding the answer (the key's main and extra gold).
        reply_class: The answer's class by code (`answer`, `not_supported`, ...).
    """

    item: JudgeItem
    passage_ids: tuple[str, ...]
    passage_pmcids: tuple[str, ...]
    gold: frozenset[str]
    reply_class: str


@dataclass(frozen=True)
class PoolPassage:
    """A passage available as a replacement or as the source of a foreign sentence."""

    chunk_id: str
    pmcid: str
    citation: Citation
    text: str


@dataclass(frozen=True)
class Plant:
    """One planted item: the judge sees `item`; the rest says what was changed and from which original."""

    plant_id: str
    metric: str
    source_id: str
    item: JudgeItem
    change: dict = field(default_factory=dict)


def values_in(text: str) -> list[str]:
    """The standalone numbers in a text, in order."""
    return VALUE.findall(text)


def eligible(metric: str, items: list[RealItem]) -> list[str]:
    """The ids of the originals a plant of this metric may be built from, sorted (the rule, before any draw)."""
    if metric not in METRICS:
        raise PlantError(f"unknown metric {metric!r}")
    base = [r for r in items if r.reply_class not in REFUSAL_CLASSES]
    if metric == "correctness":
        base = [r for r in base if r.item.core in r.item.answer and values_in(r.item.core)]
    if metric == "context_recall":
        base = [r for r in base if r.gold & set(r.passage_ids)]
    return sorted(r.item.item_id for r in base)


def draw(metric: str, items: list[RealItem], seed: int = PLANT_SEED) -> list[str]:
    """The originals chosen for one metric: a seeded sample from the eligible ids, sorted for display."""
    pool = eligible(metric, items)
    if len(pool) < PER_METRIC:
        raise PlantError(f"{metric}: only {len(pool)} eligible originals, {PER_METRIC} needed")
    rng = random.Random(seed * 10 + METRICS.index(metric))
    return sorted(rng.sample(pool, PER_METRIC))


def _foreign(real: RealItem, pool: list[PoolPassage]) -> list[PoolPassage]:
    """Pool passages from articles none of the five passages came from, in a stable order."""
    used = set(real.passage_pmcids)
    return sorted((p for p in pool if p.pmcid not in used), key=lambda p: p.chunk_id)


def plant_faithfulness(real: RealItem, pool: list[PoolPassage], rng: random.Random) -> Plant:
    """Add one real sentence from another article to the answer, cited like the answer's own statements."""
    texts = [t for _, t in real.item.passages]
    sentences = []
    for passage in _foreign(real, pool):
        for s in SENTENCE.findall(passage.text):
            s = " ".join(s.split())
            if SENTENCE_CHARS[0] <= len(s) <= SENTENCE_CHARS[1] and "[" not in s and not any(s in t for t in texts):
                sentences.append((passage.chunk_id, s))
    if not sentences:
        raise PlantError(f"{real.item.item_id}: no foreign sentence available")
    chunk_id, sentence = rng.choice(sentences)
    cited = CITATION.findall(real.item.answer)
    marker = f" [{cited[0]}]" if cited else ""
    answer = f"{real.item.answer.rstrip()} {sentence[:-1]}{marker}."
    return Plant(
        plant_id=f"plant-faithfulness-{real.item.item_id}",
        metric="faithfulness",
        source_id=real.item.item_id,
        item=replace(real.item, item_id=f"plant-faithfulness-{real.item.item_id}", answer=answer),
        change={"added_sentence": sentence, "from_chunk": chunk_id, "cited_as": marker.strip() or None},
    )


def _shifted(value: str, rng: random.Random, forbidden: list[str]) -> str:
    """A different number of the same form (same decimals) that appears in none of the `forbidden` texts."""
    decimals = len(value.split(".")[1]) if "." in value else 0
    step = 10**-decimals
    for d in rng.sample(range(2, 10), 8):
        candidate = f"{float(value) + d * step:.{decimals}f}"
        if not any(re.search(rf"(?<![\w.]){re.escape(candidate)}(?![\w])", text) for text in forbidden):
            return candidate
    raise PlantError(f"no replacement number found for {value}")


def plant_correctness(real: RealItem, rng: random.Random) -> Plant:
    """Change the numbers inside the stated fact; every other word of the answer stays."""
    core = real.item.core
    if core not in real.item.answer or not values_in(core):
        raise PlantError(f"{real.item.item_id}: the exact answer is not stated with a number")
    forbidden = [t for _, t in real.item.passages] + [real.item.answer]
    swapped = core
    changes = {}
    for value in dict.fromkeys(values_in(core)):
        new = _shifted(value, rng, forbidden)
        changes[value] = new
        swapped = VALUE.sub(lambda m, v=value, n=new: n if m.group(0) == v else m.group(0), swapped)
    answer = real.item.answer.replace(core, swapped)
    return Plant(
        plant_id=f"plant-correctness-{real.item.item_id}",
        metric="correctness",
        source_id=real.item.item_id,
        item=replace(real.item, item_id=f"plant-correctness-{real.item.item_id}", answer=answer),
        change={"core": core, "planted_core": swapped, "numbers": changes},
    )


def holds_fact(real: RealItem, index: int) -> bool:
    """Whether code can tell that passage `index` holds the fact: a gold chunk, or the span or core word for word."""
    text = real.item.passages[index][1]
    return real.passage_ids[index] in real.gold or real.item.core in text or real.item.span in text


def plant_context_recall(real: RealItem, pool: list[PoolPassage], rng: random.Random) -> Plant:
    """Replace every fact-holding passage, in its own slot, by a passage from an unrelated article."""
    slots = [i for i in range(len(real.item.passages)) if holds_fact(real, i)]
    if not slots:
        raise PlantError(f"{real.item.item_id}: no passage holds the fact, nothing to remove")
    candidates = [
        p
        for p in _foreign(real, pool)
        if real.item.core not in p.text and real.item.span not in p.text and p.chunk_id not in real.gold
    ]
    if len(candidates) < len(slots):
        raise PlantError(f"{real.item.item_id}: not enough unrelated passages")
    chosen = rng.sample(candidates, len(slots))
    passages = list(real.item.passages)
    replaced = {}
    for slot, new in zip(slots, chosen, strict=True):
        replaced[str(slot + 1)] = {"removed": real.passage_ids[slot], "inserted": new.chunk_id}
        passages[slot] = (new.citation, new.text)
    return Plant(
        plant_id=f"plant-context_recall-{real.item.item_id}",
        metric="context_recall",
        source_id=real.item.item_id,
        item=replace(real.item, item_id=f"plant-context_recall-{real.item.item_id}", passages=tuple(passages)),
        change={"slots": replaced},
    )


def plant_relevance(real: RealItem, others: list[RealItem], rng: random.Random) -> Plant:
    """Pair the answer with another original's question (and that question's reference); passages stay the original's."""
    partners = sorted((o for o in others if o.item.item_id != real.item.item_id), key=lambda o: o.item.item_id)
    if not partners:
        raise PlantError("no other question to pair with")
    other = rng.choice(partners)
    return Plant(
        plant_id=f"plant-relevance-{real.item.item_id}",
        metric="relevance",
        source_id=real.item.item_id,
        item=replace(
            real.item,
            item_id=f"plant-relevance-{real.item.item_id}",
            question=other.item.question,
            span=other.item.span,
            core=other.item.core,
        ),
        change={"question_from": other.item.item_id},
    )


def check_plant(plant: Plant, original: RealItem) -> None:
    """Prove by code that a plant holds its fault and changed nothing else; raise PlantError otherwise."""
    a, b = original.item, plant.item
    same = {
        "question": a.question == b.question,
        "answer": a.answer == b.answer,
        "passages": a.passages == b.passages,
        "reference": (a.span, a.core) == (b.span, b.core),
    }
    changed = {
        "faithfulness": "answer",
        "correctness": "answer",
        "context_recall": "passages",
        "relevance": "question",
    }[plant.metric]
    unchanged = [
        name
        for name, ok in same.items()
        if not ok and name != changed and not (changed == "question" and name == "reference")
    ]
    if same[changed] or unchanged:
        raise PlantError(f"{plant.plant_id}: changed {unchanged or 'nothing'} besides or instead of {changed}")
    if plant.metric == "faithfulness":
        sentence = plant.change["added_sentence"]
        if any(sentence in t for _, t in b.passages):
            raise PlantError(f"{plant.plant_id}: the added sentence is in a passage handed on")
    if plant.metric == "correctness" and (a.core in b.answer or plant.change["planted_core"] not in b.answer):
        raise PlantError(f"{plant.plant_id}: the exact answer is still stated")
    if plant.metric == "context_recall":
        for _, text in b.passages:
            if a.core in text or a.span in text:
                raise PlantError(f"{plant.plant_id}: a passage still holds the fact word for word")
        inserted = {s["inserted"] for s in plant.change["slots"].values()}
        if inserted & original.gold:
            raise PlantError(f"{plant.plant_id}: a gold passage was inserted")


def build_plants(items: list[RealItem], pool: list[PoolPassage], seed: int = PLANT_SEED) -> list[Plant]:
    """All 20 plants: each metric's seeded originals, each plant built with its own seeded generator and checked."""
    by_id = {r.item.item_id: r for r in items}
    eligible_relevance = [by_id[i] for i in eligible("relevance", items)]
    plants = []
    for metric in METRICS:
        for source in draw(metric, items, seed):
            real = by_id[source]
            rng = random.Random(f"{seed}:{metric}:{source}")
            if metric == "faithfulness":
                plant = plant_faithfulness(real, pool, rng)
            elif metric == "correctness":
                plant = plant_correctness(real, rng)
            elif metric == "context_recall":
                plant = plant_context_recall(real, pool, rng)
            else:
                plant = plant_relevance(real, eligible_relevance, rng)
            check_plant(plant, real)
            plants.append(plant)
    return plants


def plant_set_fingerprint(plants: list[Plant]) -> str:
    """One SHA-256 over every plant's id, metric, original, change and the exact text the judge will see."""
    from navigator.evaluation.judge import item_text

    canonical = [
        {
            "id": p.plant_id,
            "metric": p.metric,
            "source": p.source_id,
            "change": p.change,
            "shown": hashlib.sha256(item_text(p.item).encode("utf-8")).hexdigest(),
        }
        for p in plants
    ]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()
