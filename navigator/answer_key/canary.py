"""Check-items (canaries) that prove each reviewer read its whole run, and the run files that carry them.

An empty answer always passes the output check, so on its own it cannot tell a careful reviewer from one that
stopped reading. Each run therefore gets one extra candidate that certainly answers its question: in the run's
LAST item, a copy of that item's own source passage with its sentences put in a different (seeded) order. It
states the same fact, for the same study, so under the reviewer's rules it must be marked; and because the
sentences are reordered it is not a character-for-character copy of the source shown above it. It is placed in
the second half of that item's candidates, the deepest point of the run. A run whose reviewer does not mark it
is invalid and is run again by a fresh reviewer. (An answer sentence pasted into a passage from another article
was rejected as the check-item: the prompt says a different study does not count, so it would fail careful
reviewers.)

All candidates in a run are relabelled C01, C02, ... in their new order, so the check-item's label says nothing.
The private run map translates every label back to the reviewer file's own label (or marks the check-item), and
the check-item is removed before any mark can reach the answer key.
"""

# random.Random: the seeded order of sentences and the check-item's position
import random

from navigator.answer_key.checks import sentence_ends

CANARY = "CANARY"


def sentences(text: str) -> list[str]:
    """`text` cut at its sentence ends (the same rule the draft checks use)."""
    pieces, start = [], 0
    for end in sentence_ends(text):
        pieces.append(text[start : end + 1].strip())
        start = end + 1
    pieces.append(text[start:].strip())
    return [piece for piece in pieces if piece]


def reorder(source_passage: str, rng: random.Random) -> str:
    """The passage's header kept, its body sentences in a different seeded order (unchanged if only one)."""
    header, _, body = source_passage.partition(chr(10) * 2)
    parts = sentences(body)
    if len(parts) > 1:
        shuffled = parts[:]
        while shuffled == parts:
            rng.shuffle(shuffled)
        parts = shuffled
    return header + chr(10) * 2 + " ".join(parts)


def build_run(run_id: str, items: list[tuple[str, dict]], salt: str) -> tuple[dict, dict]:
    """The reviewer files of one run (by opaque id) and its private label map; the last item carries the check-item."""
    rng = random.Random(f"canary:{salt}:{run_id}")
    files, label_map = {}, {}
    last_id = items[-1][0]
    for item_id, review in items:
        entries = [(c["label"], c["text"]) for c in review["candidates"]]
        if item_id == last_id:
            position = rng.randint(len(entries) // 2, len(entries))
            entries.insert(position, (CANARY, reorder(review["source_passage"], rng)))
        new = {f"C{n:02d}": entry for n, entry in enumerate(entries, start=1)}
        files[item_id] = {**review, "candidates": [{"label": label, "text": text} for label, (_, text) in new.items()]}
        label_map[item_id] = {label: original for label, (original, _) in new.items()}
    return files, label_map


def canary_label(label_map: dict) -> tuple[str, str]:
    """(item id, label) of the run's check-item."""
    for item_id, labels in label_map.items():
        for label, original in labels.items():
            if original == CANARY:
                return item_id, label
    raise ValueError("this run has no check-item")


def translate(output: dict, label_map: dict) -> dict:
    """The output with every mark mapped back to the reviewer file's own label and the check-item removed."""
    items = []
    for entry in output["items"]:
        labels = label_map[entry["id"]]
        marks = [
            {**mark, "label": labels[mark["label"]]}
            for mark in entry.get("also_answers") or []
            if labels.get(mark["label"]) not in (None, CANARY)
        ]
        items.append({**entry, "also_answers": marks})
    return {"items": items}
