"""Candidate chunks for the whole-corpus check: every chunk that might ALSO answer a question.

A question is written from one chunk, so that chunk answers it by construction. The risk runs the other way: some
other chunk may answer it too (an abstract repeating a result, a second article reporting the same fact), and a
search that returns it would be scored as a miss. So, for each checked question, code gathers the chunks most
likely to answer it, and a fresh reviewer later reads them:

- the top CANDIDATE_K chunks of a keyword search (BM25) with the QUESTION;
- the top CANDIDATE_K chunks of a keyword search with the ANSWER SPAN (the words that answer it);
- every other chunk of the question's own article.

The question's own chunk is left out; the rest are merged, each keeping which of the three routes found it
(so later results can show whether extra answers lean toward keyword search).

The reviewer must not be able to tell a real question from a planted one, or main from held-out, so every
item gets an opaque id drawn with the secret salt, items are shuffled together, and candidates carry short
labels (C01, C02, ...). The map from those labels back to items and chunk ids is a separate private file
the reviewer is never given. Everything here is git-ignored: it quotes passages.
"""

# hashlib: the SHA-256 of each reviewer file, recorded in the committed summary
import hashlib

# json: the sealed drafts and the split
import json

# random.Random: the salted generator for opaque ids and the item order
import random

# string: the alphabet of opaque ids
import string

from navigator.answer_key import CANDIDATE_K, KEY_DIR, RESULTS_DIR
from navigator.answer_key.bm25 import chunk_index, passage
from navigator.records import serialise

CANDIDATES_DIR = KEY_DIR / "candidates"
REVIEW_DIR = CANDIDATES_DIR / "review"
MAP_FILE = CANDIDATES_DIR / "map.json"
SUMMARY_FILE = RESULTS_DIR / "key_candidates.json"

ROUTES = ("question", "span", "article")


def candidate_routes(draft: dict, gold: dict, article_ids: list[str], search, k: int = CANDIDATE_K) -> dict:
    """{chunk id: [routes]} for one draft; `search(text, k)` returns [(chunk id, score)]."""
    found: dict[str, list[str]] = {}
    for route, text in (("question", draft["question"]), ("span", draft["span"]["text"])):
        for chunk_id, _ in search(text, k):
            found.setdefault(chunk_id, []).append(route)
    for chunk_id in article_ids:
        found.setdefault(chunk_id, []).append("article")
    found.pop(gold["id"], None)
    return {chunk_id: routes for chunk_id, routes in sorted(found.items())}


def opaque_ids(
    count: int, salt: str, length: int = 6, namespace: str = "candidates", taken: frozenset[str] = frozenset()
) -> list[str]:
    """Distinct ids such as 'k7q2mz', from the salted generator: unguessable, but the same on a re-run.

    The same salt always gives the same series, so a later round (step 7 replacements) passes its own
    `namespace` for a new series and every id already in use as `taken`, so no id is ever given twice.
    The defaults reproduce the step 5 ids exactly.
    """
    rng = random.Random(f"{namespace}:{salt}")
    alphabet = string.ascii_lowercase + string.digits
    ids: list[str] = []
    while len(ids) < count:
        new = "".join(rng.choice(alphabet) for _ in range(length))
        if new not in ids and new not in taken and not new[0].isdigit():
            ids.append(new)
    return ids


def build(
    entries: list[dict],
    chunks: dict[str, dict],
    by_article: dict[str, list[str]],
    search,
    salt: str,
    namespace: str = "candidates",
    taken: frozenset[str] = frozenset(),
):
    """Reviewer files and the private map. `entries`: [{"item", "draft"}] for every item to check.

    `namespace` and `taken` give a later round its own ids (see opaque_ids); the defaults are step 5's.
    """
    order_seed = f"candidate-order:{salt}" if namespace == "candidates" else f"{namespace}-order:{salt}"
    rng = random.Random(order_seed)
    order = sorted(entries, key=lambda e: e["item"])
    rng.shuffle(order)
    ids = opaque_ids(len(order), salt, namespace=namespace, taken=taken)
    review, private = [], {}
    for opaque, entry in zip(ids, order, strict=True):
        draft = entry["draft"]
        gold = chunks[draft["chunk_id"]]
        routes = candidate_routes(draft, gold, by_article[gold["pmcid"]], search)
        labels = {f"C{n:02d}": chunk_id for n, chunk_id in enumerate(routes, start=1)}
        review.append(
            {
                "id": opaque,
                "question": draft["question"],
                "source_passage": passage(gold),
                "answer_span": draft["span"]["text"],
                "candidates": [{"label": label, "text": passage(chunks[cid])} for label, cid in labels.items()],
            }
        )
        private[opaque] = {
            "item": entry["item"],
            "chunk_id": gold["id"],
            "candidates": {label: {"chunk_id": cid, "routes": routes[cid]} for label, cid in labels.items()},
        }
    return review, private


def summary(review: list[dict], private: dict, previous_sha256: str) -> dict:
    """The committed record: counts and each reviewer file's SHA-256, by opaque id (no item, no text)."""
    route_hits = {route: 0 for route in ROUTES}
    for entry in private.values():
        for candidate in entry["candidates"].values():
            for route in candidate["routes"]:
                route_hits[route] += 1
    sizes = sorted(len(r["candidates"]) for r in review)
    return {
        "previous_sha256": previous_sha256,
        "candidate_k": CANDIDATE_K,
        "items": len(review),
        "candidates_total": sum(sizes),
        "candidates_per_item": {"min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]},
        "route_hits": route_hits,
        "review_file_sha256": {r["id"]: hashlib.sha256(serialise(r).encode("utf-8")).hexdigest() for r in review},
    }


def run(load_chunks, sealed_drafts_file, sealed_plants_file, split_file, salt: str):
    """Reviewer files, the private map and the summary for the 105 checked questions and the 10 plants."""
    chunk_list = load_chunks()
    chunks = {chunk["id"]: chunk for chunk in chunk_list}
    by_article: dict[str, list[str]] = {}
    for chunk in chunk_list:
        by_article.setdefault(chunk["pmcid"], []).append(chunk["id"])
    groups = json.loads(split_file.read_text(encoding="utf-8"))["groups"]
    real = {d["id"]: d for d in json.loads(sealed_drafts_file.read_text(encoding="utf-8"))}
    plants = json.loads(sealed_plants_file.read_text(encoding="utf-8"))
    entries = [{"item": i, "draft": real[i]} for i in groups["main"] + groups["heldout"]]
    entries += [{"item": p["id"], "draft": p} for p in plants]
    review, private = build(entries, chunks, by_article, chunk_index(chunk_list).search, salt)
    previous = hashlib.sha256(split_file.read_bytes()).hexdigest()
    return review, private, summary(review, private, previous)
