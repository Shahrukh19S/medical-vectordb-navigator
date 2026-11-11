"""Sealing the drafts and splitting them into groups, so nothing can be changed or chosen after the fact.

Two records, each written once (records.write_record refuses to replace a file) and each carrying the SHA-256 of
the record before it, so the chain shows the order things happened in:

1. The DRAFTS SEAL (results/key_seal_drafts.json), written before anyone checks a question. It holds the SHA-256
   of all 150 real drafts (one canonical JSON in sample order), one SHA-256 per draft, and a SALTED SHA-256 of
   the 10 planted drafts. The drafts themselves stay private in data/key/ (they quote passage words) until the
   freeze; the hashes let anyone confirm later that not one character changed. The plants' hash is salted with
   the same secret as the plant pool, so it reveals nothing until the salt is published after the final review.
   Before writing, every draft is checked again from scratch (the code checks and the duplicate check across all
   160), so the seal can only cover drafts that pass.
2. The SPLIT (results/key_seal_split.json): which real drafts are main (85), held-out (20) and extension (45).
   Its seed is taken from the drafts seal's hash, so the split could not be known, or steered, before every
   draft was written. Inside each topic and article type, the counts follow largest-remainder rounding with
   seeded tie-breaks, and the drafts that fill them are a seeded shuffle.

Everything committed is ids, counts and hashes; no question or passage text.
"""

# hashlib: the SHA-256 of drafts, records and files
import hashlib

# json: read the sample record, the plant pool and the seal
import json

# random.Random: the split's seeded generator
import random

# dataclasses: a seal or split as the committed record plus any private file
from dataclasses import dataclass

# pathlib.Path: input and output files
from pathlib import Path

from navigator.answer_key import KEY_DIR, RESULTS_DIR, checks, drafts
from navigator.answer_key.sample import PLANT_FILE, SAMPLE_FILE, allocate, load_chunks, load_salt
from navigator.records import serialise

DRAFTS_SEAL_FILE = RESULTS_DIR / "key_seal_drafts.json"
SPLIT_FILE = RESULTS_DIR / "key_seal_split.json"
SEALED_DRAFTS_FILE = KEY_DIR / "drafts" / "sealed_drafts.json"
SEALED_PLANTS_FILE = KEY_DIR / "drafts" / "sealed_plants.json"

# The split, fixed in the plan before any draft existed: per topic 10 held-out; 85 main overall, so one topic
# (chosen by the seed) gives 43 and the other 42; the rest is the extension reserve, checked only if needed.
HELDOUT_PER_TOPIC = 10
MAIN_TOTAL = 85
GROUPS = ("main", "heldout", "extension")


class SealError(Exception):
    """The drafts cannot be sealed or split as specified (an open item, a failing draft, a broken chain)."""


@dataclass
class Sealed:
    record: dict
    real: list[dict]
    plants: list[dict]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def drafts_hash(ordered: list[dict]) -> str:
    """The one hash over a list of drafts: their canonical JSON (sorted keys), in the order given."""
    return sha256_text(serialise(ordered))


def salted_hash(ordered: list[dict], salt: str) -> str:
    """Like drafts_hash, but with the secret salt in front, so it cannot be matched until the salt is published."""
    return sha256_text(salt + " " + serialise(ordered))


def split_seed(drafts_sha256: str) -> int:
    """The split seed: the first 8 hex characters of the drafts' hash, read as a number."""
    return int(drafts_sha256[:8], 16)


def first_words(questions: list[str]) -> dict[str, int]:
    """How many questions open with each word (reported, never a rule)."""
    counts: dict[str, int] = {}
    for question in questions:
        word = question.split()[0]
        counts[word] = counts.get(word, 0) + 1
    return dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))


def build_seal(
    real_items: list[dict],
    real_log: list[dict],
    plant_items: list[dict],
    plant_log: list[dict],
    salt: str,
    previous_sha256: str,
    recheck,
) -> Sealed:
    """The drafts seal from the two logs. `recheck(draft) -> result` re-runs the code checks on one draft."""
    real_final = drafts.final_drafts(real_items, real_log)
    plant_final = drafts.final_drafts(plant_items, plant_log)
    missing = [i["item"] for i in real_items if i["item"] not in real_final]
    missing += [i["item"] for i in plant_items if i["item"] not in plant_final]
    if missing:
        raise SealError(f"not every item has a passing draft: {', '.join(missing)}")
    real = [real_final[i["item"]] for i in real_items]
    plants = [plant_final[i["item"]] for i in plant_items]
    failing = [d["id"] for d in real + plants if recheck(d)["rejects"]]
    if failing:
        raise SealError(f"drafts that fail the checks when re-run: {', '.join(failing)}")
    duplicates = checks.check_duplicates(real + plants)
    if duplicates["rejected"]:
        raise SealError(f"near-duplicate drafts: {', '.join(sorted(duplicates['rejected']))}")
    real_only = checks.check_duplicates(real)
    record = {
        "previous_sha256": previous_sha256,
        "real": {
            "count": len(real),
            "drafts_sha256": drafts_hash(real),
            "per_draft_sha256": {d["id"]: drafts_hash([d]) for d in real},
            "drafting": drafts.status(real_items, real_log),
            "first_words": first_words([d["question"] for d in real]),
            "duplicate_spread": real_only["spread"],
            "duplicate_pairs_to_read": real_only["to_read"],
        },
        "plants": {"count": len(plants), "salted_sha256": salted_hash(plants, salt)},
        "note": "the re-check items and their alias ids are chosen and sealed with the checker batches (step 6)",
    }
    return Sealed(record, real, plants)


def split(real_items: list[dict], seal_record: dict) -> dict:
    """Main, held-out and extension groups, seeded from the seal; ids and counts only."""
    seed = split_seed(seal_record["real"]["drafts_sha256"])
    rng = random.Random(seed)
    by_stratum: dict[str, list[str]] = {}
    for item in real_items:
        by_stratum.setdefault(item["stratum"], []).append(item["item"])
    topics = sorted({key.split("|")[0] for key in by_stratum})
    larger = rng.choice(topics)  # the topic that gives 43 main questions
    groups: dict[str, list[str]] = {name: [] for name in GROUPS}
    counts: dict[str, dict[str, int]] = {}
    for topic in topics:
        strata = {key: len(ids) for key, ids in by_stratum.items() if key.startswith(topic + "|")}
        heldout = allocate(strata, HELDOUT_PER_TOPIC, rng)
        remaining = {key: strata[key] - heldout[key] for key in strata}
        main_total = MAIN_TOTAL - MAIN_TOTAL // len(topics) if topic == larger else MAIN_TOTAL // len(topics)
        main = allocate(remaining, main_total, rng)
        for key in sorted(strata):
            ids = sorted(by_stratum[key])
            rng.shuffle(ids)
            h, m = heldout[key], main[key]
            groups["heldout"] += ids[:h]
            groups["main"] += ids[h : h + m]
            groups["extension"] += ids[h + m :]
            counts[key] = {"heldout": h, "main": m, "extension": len(ids) - h - m}
    return {
        "previous_sha256": None,  # filled in by the caller with the seal file's SHA-256
        "seed": seed,
        "seed_rule": "int(first 8 hex characters of the drafts seal's real.drafts_sha256, 16)",
        "topic_with_43_main": larger,
        "per_stratum": counts,
        "groups": {name: sorted(ids) for name, ids in groups.items()},
        "totals": {name: len(groups[name]) for name in GROUPS},
    }


def load_items() -> tuple[list[dict], list[dict]]:
    real = drafts.sample_items(json.loads(SAMPLE_FILE.read_text(encoding="utf-8")))
    plants = drafts.plant_items(json.loads(PLANT_FILE.read_text(encoding="utf-8")))
    return real, plants


def run_seal() -> Sealed:
    """The drafts seal over the real logs and chunks; the caller writes it."""
    real_items, plant_items = load_items()
    chunks = {chunk["id"]: chunk for chunk in load_chunks()}
    counters = checks.query_counters()

    def recheck(draft: dict) -> dict:
        chunk = chunks[draft["chunk_id"]]
        return checks.check_draft(draft, chunk["body"], counters, header=chunk["header"])

    return build_seal(
        real_items,
        drafts.read_log(drafts.REAL_LOG),
        plant_items,
        drafts.read_log(drafts.PLANT_LOG),
        load_salt(),
        sha256_file(SAMPLE_FILE),
        recheck,
    )


def run_split(seal_file: Path = DRAFTS_SEAL_FILE, sealed_drafts_file: Path = SEALED_DRAFTS_FILE) -> dict:
    """The split from the written seal, after checking the private drafts still match it."""
    if not seal_file.exists():
        raise SealError(f"{seal_file.name} does not exist: seal the drafts first")
    seal_record = json.loads(seal_file.read_text(encoding="utf-8"))
    sealed = json.loads(sealed_drafts_file.read_text(encoding="utf-8"))
    if drafts_hash(sealed) != seal_record["real"]["drafts_sha256"]:
        raise SealError("the private drafts no longer match the seal")
    real_items, _ = load_items()
    record = split(real_items, seal_record)
    record["previous_sha256"] = sha256_file(seal_file)
    return record
