"""Replacements (step 7): a new question for every question that failed a check, sealed before it is checked.

A failed question is never edited. It is REPLACED by a fresh draft, written from a different chunk, by a drafter
who sees that chunk alone (no review, no failure reason, no search). Rules, all fixed in the plan before the
checks ran:

- WHERE the replacement comes from (rule 9 order): the next chunk of the same article in the seeded order the
  sampler wrote (the chunk after the one the failed draft used). An article with no chunk left takes the next
  article of the same stratum's reserve, skipping the plant articles and any reserve article a replacement
  already used. A replacement never takes a plant article.
- WHO it stands for: it keeps the failed question's group (main or held-out) and stratum, so the balance of the
  key holds; the group is assigned by code from the committed split, never chosen.
- HOW MANY rounds: a replacement that fails is replaced once more (round 2); a failure in round 2 is a STOP.
- HOW MANY in all: more than 42 replacements across every round (over 40 percent of the 105) is a STOP, and so
  is a stratum whose reserve (counted without its plants) runs out. Per-stratum rates are reported, never a stop.

Each round's items get ids like `s127r1` (round 1 replacing s127), their own drafting log, and their own seal,
`results/key_seal_replacements_N.json`, written once and chained to the record
before it. Ids, counts and hashes only are committed; the drafts (passage words) stay in the git-ignored
data/key/replacements/ folder.
"""

# json: the decisions file and the items file
import json

# re: telling a replacement id (s127r1) from a sampled item id (s127)
import re

# pathlib.Path: the private replacements folder and the decisions file
from pathlib import Path

from navigator.answer_key import KEY_DIR, RESULTS_DIR, checks, drafts
from navigator.answer_key.seal import drafts_hash, first_words, sha256_file

REPLACEMENTS_DIR = KEY_DIR / "replacements"
DECISIONS_FILE = KEY_DIR / "review" / "decisions.jsonl"
REPLACEMENT_LIMIT = 42  # more than this many replacements across every round is a STOP (over 40 percent of 105)
MAX_ROUNDS = 2  # a replacement that fails is replaced once; a round-2 failure is a STOP
REPLACEMENT_ID = re.compile(r"^(s\d{3})r(\d)$")


class ReplacementError(Exception):
    """A STOP under the replacement rules (limit passed, reserve empty, a third round), or a broken input."""


def seal_file(round_number: int) -> Path:
    return RESULTS_DIR / f"key_seal_replacements_{round_number}.json"


def items_file(round_number: int) -> Path:
    return REPLACEMENTS_DIR / f"round_{round_number}_items.json"


def log_file(round_number: int) -> Path:
    return REPLACEMENTS_DIR / f"round_{round_number}_log.jsonl"


def sealed_file(round_number: int) -> Path:
    return REPLACEMENTS_DIR / f"round_{round_number}_sealed.json"


def is_replacement(item_id: str) -> bool:
    return REPLACEMENT_ID.match(item_id) is not None


def round_of(item_id: str) -> int:
    """The round a replacement id belongs to; a sampled item (s127) is round 0."""
    match = REPLACEMENT_ID.match(item_id)
    return int(match.group(2)) if match else 0


def base_of(item_id: str) -> str:
    """The sampled item a replacement ultimately stands for: s127r2 -> s127."""
    match = REPLACEMENT_ID.match(item_id)
    return match.group(1) if match else item_id


def failed_in_review(rows: list[dict]) -> list[str]:
    """The items whose FINAL verdict in the joint reading is FAIL, in item order."""
    return sorted(row["item"] for row in rows if row["final"] == "FAIL")


def read_decisions(path: Path = DECISIONS_FILE) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def next_source(
    failed: dict,
    reserve: list[str],
    plant_pmcids: set[str],
    used_pmcids: set[str],
    reserve_chunks,
) -> dict:
    """Where one replacement is drafted from: {"pmcid", "chunks", "from_reserve"}.

    `failed` is the item that produced the failed draft, with its "chunks" order and the failed draft's
    "chunk_id". The chunks AFTER that one, in the same order, come first; if none is left, the first reserve
    article of the stratum that is neither a plant nor already used, with `reserve_chunks(pmcid)` giving its
    seeded chunk order. No such article left is the "reserve runs out" STOP.
    """
    order = failed["chunks"]
    rest = order[order.index(failed["chunk_id"]) + 1 :]
    if rest:
        return {"pmcid": failed["pmcid"], "chunks": rest, "from_reserve": False}
    for pmcid in reserve:
        if pmcid in plant_pmcids or pmcid in used_pmcids:
            continue
        chunks = reserve_chunks(pmcid)
        if chunks:
            return {"pmcid": pmcid, "chunks": chunks, "from_reserve": True}
    raise ReplacementError(f"STOP: the reserve of {failed['stratum']} runs out (plants not counted)")


def plan_round(
    round_number: int,
    failed: list[dict],
    groups: dict[str, list[str]],
    reserves: dict[str, list[str]],
    plant_pmcids: set[str],
    used_pmcids: set[str],
    replaced_before: int,
    reserve_chunks,
) -> list[dict]:
    """The items of one replacement round, in the order given (item order), every STOP checked first.

    `failed`: [{"item", "stratum", "pmcid", "chunks", "chunk_id"}] for each failed draft (a sampled item in round
    1, a round-1 replacement in round 2). `replaced_before`: replacements in earlier rounds (all count toward 42).
    """
    if round_number > MAX_ROUNDS:
        raise ReplacementError(f"STOP: a round-{MAX_ROUNDS} replacement failed: {', '.join(f['item'] for f in failed)}")
    expected_round = round_number - 1
    wrong = [f["item"] for f in failed if round_of(f["item"]) != expected_round]
    if wrong:
        raise ReplacementError(f"round {round_number} replaces round-{expected_round} items only: {', '.join(wrong)}")
    total = replaced_before + len(failed)
    if total > REPLACEMENT_LIMIT:
        raise ReplacementError(f"STOP: {total} replacements, over the limit of {REPLACEMENT_LIMIT}")
    group_of = {item: name for name, ids in groups.items() for item in ids}
    used = set(used_pmcids)
    items = []
    for entry in failed:
        base = base_of(entry["item"])
        if group_of.get(base) not in ("main", "heldout"):
            raise ReplacementError(f"{base} is not a checked question (main or held-out)")
        source = next_source(entry, reserves[entry["stratum"]], plant_pmcids, used, reserve_chunks)
        if source["from_reserve"]:
            used.add(source["pmcid"])
        items.append(
            {
                "item": f"{base}r{round_number}",
                "replaces": entry["item"],
                "group": group_of[base],
                "stratum": entry["stratum"],
                "pmcid": source["pmcid"],
                "from_reserve": source["from_reserve"],
                "chunks": source["chunks"],
            }
        )
    return items


def build_seal(
    round_number: int,
    items: list[dict],
    log: list[dict],
    earlier_drafts: list[dict],
    previous_sha256: str,
    inputs_sha256: dict[str, str],
    replaced_before: int,
    recheck,
) -> tuple[dict, list[dict]]:
    """The round's seal record and the exact drafts it covers. `recheck(draft) -> result` re-runs the code checks.

    Like the drafts seal: every item needs a passing draft, every draft passes the checks again from scratch, and
    no draft is a near-duplicate of any sealed draft (the 150 real, the 10 plants, earlier rounds).
    """
    final = drafts.final_drafts(items, log)
    missing = [i["item"] for i in items if i["item"] not in final]
    if missing:
        raise ReplacementError(f"not every replacement has a passing draft: {', '.join(missing)}")
    sealed = [final[i["item"]] for i in items]
    failing = [d["id"] for d in sealed if recheck(d)["rejects"]]
    if failing:
        raise ReplacementError(f"drafts that fail the checks when re-run: {', '.join(failing)}")
    duplicates = checks.check_duplicates(earlier_drafts + sealed)
    new_ids = {d["id"] for d in sealed}
    clashes = sorted(i for i in duplicates["rejected"] if i in new_ids)
    if clashes:
        raise ReplacementError(f"near-duplicate replacement drafts: {', '.join(clashes)}")
    per_stratum: dict[str, int] = {}
    for item in items:
        per_stratum[item["stratum"]] = per_stratum.get(item["stratum"], 0) + 1
    record = {
        "previous_sha256": previous_sha256,
        "round": round_number,
        "inputs_sha256": inputs_sha256,
        "count": len(sealed),
        "replaces": {i["item"]: i["replaces"] for i in items},
        "groups": {i["item"]: i["group"] for i in items},
        "from_reserve": sorted(i["item"] for i in items if i["from_reserve"]),
        "drafts_sha256": drafts_hash(sealed),
        "per_draft_sha256": {d["id"]: drafts_hash([d]) for d in sealed},
        "drafting": drafts.status(items, log),
        "first_words": first_words([d["question"] for d in sealed]),
        "duplicate_pairs_to_read": [p for p in duplicates["to_read"] if new_ids & set(p["ids"])],
        "replacements": {
            "this_round": len(sealed),
            "all_rounds": replaced_before + len(sealed),
            "limit": REPLACEMENT_LIMIT,
            "per_stratum_this_round": dict(sorted(per_stratum.items())),
        },
    }
    return record, sealed


def check_sealed(round_number: int) -> list[dict]:
    """The sealed drafts of a round, after checking they still match the committed seal."""
    record = json.loads(seal_file(round_number).read_text(encoding="utf-8"))
    sealed = json.loads(sealed_file(round_number).read_text(encoding="utf-8"))
    if drafts_hash(sealed) != record["drafts_sha256"]:
        raise ReplacementError(f"round {round_number}: the private drafts no longer match the seal")
    return sealed


def inputs_hashes(paths: dict[str, Path]) -> dict[str, str]:
    """SHA-256 of each named input file, so the seal shows exactly what the round was built from."""
    return {name: sha256_file(path) for name, path in paths.items()}
