"""Which articles and chunks the answer-key questions are written from: a seeded draw, fixed before any drafting.

Why a draw and not a choice: if the person writing questions picked the passages, the key would lean toward
passages that are easy to ask about, or that some search method happens to find. A seeded draw from the whole
corpus takes that choice away and can be repeated by anyone.

How the draw works:
1. Every chunk body is re-counted with the counting rule the chunks were built with (the highest count among the
   binding tokenizers, no special tokens). The chunk record's own `tokens` field is NOT used: it counts each
   model's full input (header, separators and special tokens included), which would put the wrong chunks under
   the floor. A chunk is eligible when its body has at least MIN_BODY_TOKENS tokens.
2. Articles, not chunks, are drawn, one question per article, so no long article can supply several questions
   and every question is independent of the others. Articles are grouped by topic and article type (a
   "stratum"), and each stratum gets its share of the sample by largest-remainder rounding, so the sample has
   the corpus's own proportions exactly.
3. Inside each stratum the articles are shuffled with the seed: the first ones are drawn, the rest form the
   ordered reserve that replaces an article with nothing left to ask about.
4. Inside every article, its eligible chunks are put in a seeded order: the first is the chunk the question is
   written from, the rest are the replacements tried in turn when a chunk has no clear standalone fact.
5. A separate pool of reserve articles is set aside for the deliberately flawed control questions ("plants").
   The person reviewing the checker's verdicts must not know which items are plants, so this pool is drawn with
   a secret salt, written only to the git-ignored key folder, and the committed record carries just its size and
   a salted hash. The plant articles stay listed in the committed reserve order (removing them would reveal them
   as the gap); any later replacement skips them by reading the private file.

Everything committed is ids and counts; no article text is written.
"""

# collections.defaultdict: articles grouped per stratum and per article
import collections

# hashlib: the chunk-file check and the salted hash of the plant pool
import hashlib

# json: read the manifest, the chunk file and the chunk report
import json

# random.Random: seeded generators (each its own, so nothing else can shift a sequence)
import random

# secrets: the plant-pool salt, unguessable so the pool cannot be recomputed from the committed record
import secrets

# collections.abc.Callable: the counting rule passed in (text -> tokens)
from collections.abc import Callable

# dataclasses: the result of a draw, as one record plus the private plant pool
from dataclasses import dataclass

# fractions.Fraction: exact shares for largest-remainder rounding (floats can make equal remainders unequal)
from fractions import Fraction

# pathlib.Path: the input and output files
from pathlib import Path

from navigator.answer_key import (
    CHUNKS_FINGERPRINT,
    CHUNKS_SHA256,
    KEY_DIR,
    MANIFEST_FILE,
    MIN_BODY_TOKENS,
    PLANT_POOL_SIZE,
    RESULTS_DIR,
    SAMPLE_SIZE,
    SEED,
)
from navigator.chunks import SECTION_SEPARATOR
from navigator.chunks.build import CHUNKS_FILE, REPORT_FILE

SAMPLE_FILE = RESULTS_DIR / "key_sample.json"
PLANT_FILE = KEY_DIR / "plant_pool.json"
SALT_FILE = KEY_DIR / "salt.txt"


class SampleError(Exception):
    """The draw cannot run as specified (wrong chunks, an article with nothing to ask about, too few articles)."""


def stratum_of(article: dict) -> str:
    """The stratum key of one manifest article: topic and article type."""
    return f"{article['topic']}|{article['bucket']}"


def allocate(sizes: dict[str, int], total: int, rng: random.Random) -> dict[str, int]:
    """Split `total` across the strata in proportion to `sizes`, by largest remainder.

    Each stratum first gets the whole part of its exact share; the units still left go to the largest fractional
    parts. Equal remainders are ordered by the seeded generator, never by name, so no stratum is favoured by
    how it happens to be spelled. The result always sums to `total`.
    """
    whole = sum(sizes.values())
    if total > whole:
        raise SampleError(f"cannot draw {total} from {whole}")
    shares = {key: Fraction(total * size, whole) for key, size in sizes.items()}
    counts = {key: int(share) for key, share in shares.items()}
    order = sorted(shares)
    rng.shuffle(order)  # the tie-break: a seeded order first, then a stable sort by remainder keeps it for ties
    order.sort(key=lambda key: shares[key] - counts[key], reverse=True)
    for key in order[: total - sum(counts.values())]:
        counts[key] += 1
    return counts


def eligible_chunks(chunks: list[dict], measure: Callable[[str], int], floor: int = MIN_BODY_TOKENS):
    """Each article's eligible chunk ids in reading order, and the counts the report names.

    Returns (by_article, counts): by_article maps PMCID to its eligible chunk ids ordered by position.
    """
    by_article: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    under = 0
    for chunk in chunks:
        if measure(chunk["body"]) >= floor:
            by_article[chunk["pmcid"]].append((chunk["order"], chunk["id"]))
        else:
            under += 1
    ordered = {pmcid: [cid for _, cid in sorted(items)] for pmcid, items in by_article.items()}
    counts = {"chunks": len(chunks), "under_floor": under, "eligible": len(chunks) - under}
    return ordered, counts


def chunk_order(pmcid: str, eligible_ids: list[str], seed: int = SEED) -> list[str]:
    """An article's eligible chunks in their seeded order: the sampled chunk first, then its replacements.

    The generator is seeded with the seed AND the PMCID, so one article's order never depends on which other
    articles were drawn, and the order of any reserve article can be recomputed later exactly.
    """
    order = list(eligible_ids)
    random.Random(f"{seed}:{pmcid}").shuffle(order)
    return order


@dataclass
class Draw:
    """The committed record (ids and counts) and the private plant pool (git-ignored until the reveal)."""

    record: dict
    plants: dict


def draw(
    articles: list[dict],
    eligible: dict[str, list[str]],
    salt: str,
    seed: int = SEED,
    size: int = SAMPLE_SIZE,
    plant_size: int = PLANT_POOL_SIZE,
) -> Draw:
    """Draw the sample, the reserve order and the plant pool from the manifest articles.

    `eligible` comes from `eligible_chunks`. An article with no eligible chunk is a stop, not a silent skip: the
    stratum sizes, and so the sample's proportions, assume every article can supply a question.
    """
    empty = sorted(a["pmcid"] for a in articles if not eligible.get(a["pmcid"]))
    if empty:
        raise SampleError(f"articles with no chunk of at least the floor: {', '.join(empty)}")

    strata: dict[str, list[str]] = collections.defaultdict(list)
    for article in articles:
        strata[stratum_of(article)].append(article["pmcid"])
    sizes = {key: len(pmcids) for key, pmcids in strata.items()}

    rng = random.Random(seed)
    quotas = allocate(sizes, size, rng)
    drawn, reserve = {}, {}
    for key in sorted(strata):
        shuffled = sorted(strata[key])
        rng.shuffle(shuffled)
        drawn[key] = shuffled[: quotas[key]]
        reserve[key] = shuffled[quotas[key] :]

    # the plant pool: its own generator, seeded with the secret salt, so it cannot be recomputed from the record
    plant_rng = random.Random(f"plants:{salt}")
    plant_quotas = allocate(sizes, plant_size, plant_rng)
    plants = {key: plant_rng.sample(reserve[key], plant_quotas[key]) for key in sorted(reserve)}

    record = {
        "seed": seed,
        "sample_size": size,
        "strata": {
            key: {
                "articles": sizes[key],
                "drawn": [{"pmcid": p, "chunks": chunk_order(p, eligible[p], seed)} for p in drawn[key]],
                "reserve": reserve[key],
            }
            for key in sorted(strata)
        },
        "drawn_per_stratum": {key: len(drawn[key]) for key in sorted(strata)},
        "plant_pool": {"size": plant_size, "salted_sha256": plant_hash(plants, salt)},
    }
    private = {
        "salt": salt,
        "plants": {
            key: [{"pmcid": p, "chunks": chunk_order(p, eligible[p], seed)} for p in pmcids]
            for key, pmcids in plants.items()
            if pmcids
        },
    }
    return Draw(record, private)


def plant_hash(plants: dict[str, list[str]], salt: str) -> str:
    """SHA-256 over the salt and the plant PMCIDs (sorted), published now and checkable once the salt is revealed."""
    listed = json.dumps({key: sorted(pmcids) for key, pmcids in sorted(plants.items()) if pmcids}, sort_keys=True)
    return hashlib.sha256(f"{salt} {listed}".encode()).hexdigest()


def section_mix(record: dict, path_of: dict[str, str]) -> dict:
    """How the sampled chunks spread over sections (counts only): abstract or not, and how many distinct sections.

    Sections are not part of the draw; this is reported after it, so abstracts enter at their natural share.
    """
    tops = [
        path_of[entry["chunks"][0]].split(SECTION_SEPARATOR)[0]
        for stratum in record["strata"].values()
        for entry in stratum["drawn"]
    ]
    abstract = sum(top == "Abstract" for top in tops)
    return {"abstract": abstract, "not_abstract": len(tops) - abstract, "distinct_top_level_sections": len(set(tops))}


def load_chunks(chunks_file: Path = CHUNKS_FILE, report_file: Path = REPORT_FILE) -> list[dict]:
    """The frozen chunks, after checking they are exactly the chunks the key is built against."""
    raw = chunks_file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHUNKS_SHA256:
        raise SampleError(f"{chunks_file.name} is not the frozen chunk file (SHA-256 differs)")
    frozen = json.loads(report_file.read_text(encoding="utf-8"))["frozen"]
    if frozen["fingerprint"] != CHUNKS_FINGERPRINT:
        raise SampleError("the chunk report's fingerprint is not the frozen one")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines()]


def load_salt(salt_file: Path = SALT_FILE) -> str:
    """The plant-pool salt: created once, then reused, so a re-run of the draw reproduces the same pool and hash."""
    if salt_file.exists():
        return salt_file.read_text(encoding="utf-8").strip()
    salt = secrets.token_hex(16)
    salt_file.parent.mkdir(parents=True, exist_ok=True)
    salt_file.write_text(salt, encoding="utf-8", newline="")
    return salt


def run(measure: Callable[[str], int], tokenizer_keys: list[str], salt: str) -> Draw:
    """The full draw over the frozen chunks and the manifest, with the report's counts filled in."""
    chunks = load_chunks()
    articles = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))["articles"]
    eligible, counts = eligible_chunks(chunks, measure)
    result = draw(articles, eligible, salt)
    record = result.record
    record["chunks_fingerprint"] = CHUNKS_FINGERPRINT
    record["min_body_tokens"] = MIN_BODY_TOKENS
    record["counting_rule"] = {
        "tokenizers": sorted(tokenizer_keys),
        "rule": "body only, the highest count among these tokenizers, special tokens not included",
    }
    record["eligibility"] = {
        **counts,
        "articles": len(eligible),
        "fewest_eligible_in_an_article": min(len(ids) for ids in eligible.values()),
    }
    record["section_mix"] = section_mix(record, {c["id"]: c["path"] for c in chunks})
    return result
