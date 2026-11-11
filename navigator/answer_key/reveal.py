"""The reveal: publish the salt and the planted controls, and measure how many each checker caught.

Until now the 10 deliberately flawed questions ("plants") were hidden behind a secret salt, so no checker or
reader could know which items they were. The reveal record makes everything checkable:

- the salt itself, so anyone can recompute the salted hashes sealed earlier (the plants' hash in the drafts
  seal, the private map's hash in the batches seal) and confirm nothing was swapped after the replies came in;
- each plant: its item id, its batch id and whole-corpus-check id, its chunk, and the flaw it was written to
  carry (one R code);
- catch rates: a checker "caught" a plant when it gave it FAIL (any reason code), counted for each outside
  checker, for the two combined (FAIL from either), and for the whole-corpus reviewer (any R flag);
- run-to-run agreement on the re-checked questions, and FAIL counts on the real questions;
- the known disclosures (what a reader could have inferred before the reveal).

The record is chained to the batches seal and written once; it holds ids, codes, counts and hashes, never
question or passage text.
"""

# hashlib: the SHA-256 checks against the earlier seals
import hashlib

from navigator.records import serialise


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def caught(verdicts: dict[str, str], plant_ids: list[str]) -> list[str]:
    """The plant batch ids a checker gave FAIL."""
    return sorted(i for i in plant_ids if verdicts[i] == "FAIL")


def recheck_agreement(verdicts: dict[str, str], pairs: list[tuple[str, str]]) -> dict:
    """How many re-check pairs got the same verdict twice from one checker."""
    same = sum(verdicts[a] == verdicts[b] for a, b in pairs)
    return {"pairs": len(pairs), "same_verdict": same}


def build(
    private: dict,
    checkers: dict[str, dict],
    step5_flagged_items: set[str],
    step5_id_of: dict[str, str],
    plant_codes: dict[str, dict],
    sealed_plants: list[dict],
    salt: str,
    drafts_seal: dict,
    batches_seal: dict,
    previous_sha256: str,
    disclosures: list[str],
) -> dict:
    """The reveal record. `checkers`: {name: {"verdicts": {batch id: PASS/FAIL}, "route": str, "replies": {...}}}.

    Raises ValueError when the published salt does not reproduce a sealed hash: then something changed after
    sealing, and nothing may be revealed as if it had not.
    """
    if sha256_text(salt + " " + serialise(sealed_plants)) != drafts_seal["plants"]["salted_sha256"]:
        raise ValueError("the salt does not reproduce the sealed plants' hash")
    if sha256_text(salt + " " + serialise(private)) != batches_seal["private_map_salted_sha256"]:
        raise ValueError("the salt does not reproduce the sealed private map's hash")
    items = private["items"]
    plant_ids = sorted(i for i, v in items.items() if v["kind"] == "plant")
    real_ids = [i for i, v in items.items() if v["kind"] != "plant"]
    pairs = [(v["of"], i) for i, v in items.items() if v["kind"] == "recheck"]
    by_item = {d["id"]: d for d in sealed_plants}
    plants = [
        {
            "item": items[i]["item"],
            "batch_id": i,
            "batch": items[i]["batch"],
            "whole_corpus_check_id": step5_id_of[items[i]["item"]],
            "chunk_id": by_item[items[i]["item"]]["chunk_id"],
            "written_flaw": plant_codes[items[i]["item"]]["code"],
        }
        for i in plant_ids
    ]
    rates = {}
    for name, checker in checkers.items():
        hit = caught(checker["verdicts"], plant_ids)
        rates[name] = {
            "route": checker["route"],
            "reply_sha256": checker["replies"],
            "plants_caught": len(hit),
            "caught": [items[i]["item"] for i in hit],
            "missed": [items[i]["item"] for i in plant_ids if i not in hit],
            "real_entries_failed": sum(checker["verdicts"][i] == "FAIL" for i in real_ids),
            "recheck_agreement": recheck_agreement(checker["verdicts"], pairs),
        }
    names = list(checkers)
    combined = {i: "FAIL" if any(checkers[n]["verdicts"][i] == "FAIL" for n in names) else "PASS" for i in items}
    hit = caught(combined, plant_ids)
    plant_items = [items[i]["item"] for i in plant_ids]
    step5 = sorted(p for p in plant_items if p in step5_flagged_items)
    return {
        "previous_sha256": previous_sha256,
        "salt": salt,
        "seals_reproduced": ["key_seal_drafts.json plants", "key_seal_batches.json private map"],
        "plants": plants,
        "catch_rates": {
            **rates,
            "combined_either_fails": {
                "plants_caught": len(hit),
                "caught": [items[i]["item"] for i in hit],
                "missed": [items[i]["item"] for i in plant_ids if i not in hit],
                "real_entries_failed": sum(combined[i] == "FAIL" for i in real_ids),
            },
            "whole_corpus_reviewer_flag": {"plants_caught": len(step5), "caught": step5},
        },
        "trust_bar": "8 of 10 plants",
        "human_catch_rate": "not measured: the plants were revealed before the human review",
        "disclosures": disclosures,
    }
