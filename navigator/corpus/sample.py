"""The seeded sample: per topic and bucket, the decided count plus a reserve, drawn from the frozen pool.

Why a reserve: the gate (next stage) rejects some articles (licence disagreement, too short, not English...).
Each bucket draws about 30 percent more than its quota, and the gate walks that list in order until the quota
is full. A bucket that runs out stops with a report; it never borrows from another bucket, because borrowing
would silently change the chosen proportions.

Why the sample is reproducible: the pool is sorted by PMCID, and each topic-and-bucket draw has its own random
generator seeded from a fixed seed plus the topic and bucket names. So the same pool and seed always give the
same list, in the same order, whatever order the server returned the pool in, and changing one bucket's quota
never changes another bucket's draw.
"""

# math: round the reserve up (a fraction of an article is a whole article)
import math

# random: Python's seeded generator (Mersenne Twister); a str seed is hashed deterministically (SHA-512)
import random

# the bucket rule and its decided settings
from navigator.corpus import buckets, sources, topics

SEED = 20261104  # fixed; recorded in the manifest
RESERVE = 0.30  # extra draw per bucket, as a fraction of its quota

# The same split for both topics (250 each), so every filter value has a usable set of articles.
QUOTAS = {
    "randomized-controlled-trial": 40,
    "meta-analysis-or-systematic-review": 40,
    "review": 60,
    "other-research-article": 100,
    "unspecified": 10,
}

# Bucket settings: publisher labels count; commentary and other non-research items are dropped; preprints are
# dropped (the corpus excludes preprints; none were in the pool).
SETTINGS = buckets.BucketSettings(publisher_types_count=True, drop_commentary=True, drop_preprints=True)


def draw_size(quota: int, reserve: float = RESERVE) -> int:
    """Quota plus the reserve, rounded up."""
    return math.ceil(quota * (1 + reserve))


def candidates(pool_records: list[dict], settings: buckets.BucketSettings = SETTINGS) -> dict[tuple[str, str], list]:
    """The pool grouped by (topic, bucket), each group sorted by PMCID; non-articles are left out."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in pool_records:
        bucket = buckets.bucket_for(record["pub_types"], settings)
        if bucket == buckets.NOT_AN_ARTICLE:
            continue
        groups.setdefault((record["topic"], bucket), []).append({**record, "bucket": bucket})
    for group in groups.values():
        group.sort(key=lambda r: sources.pmcid_key(r["pmcid"]))
    return groups


def draw(
    pool_records: list[dict],
    quotas: dict[str, int] = QUOTAS,
    seed: int = SEED,
    reserve: float = RESERVE,
    settings: buckets.BucketSettings = SETTINGS,
) -> dict[tuple[str, str], list[dict]]:
    """The ordered sample per (topic, bucket): `draw_size(quota)` records, or all of them if fewer exist."""
    return draw_from_groups(candidates(pool_records, settings), quotas, seed, reserve)


def draw_from_groups(
    groups: dict[tuple[str, str], list[dict]],
    quotas: dict[str, int] = QUOTAS,
    seed: int = SEED,
    reserve: float = RESERVE,
) -> dict[tuple[str, str], list[dict]]:
    """`draw`, from groups already built by `candidates` (the gate builds them once and reuses them)."""
    sample = {}
    for topic in topics.TOPIC_TERMS:
        for bucket, quota in quotas.items():
            group = groups.get((topic, bucket), [])
            rng = random.Random(f"{seed}:{topic}:{bucket}")  # one generator per draw: draws stay independent
            sample[(topic, bucket)] = rng.sample(group, min(draw_size(quota, reserve), len(group)))
    return sample


def extension(group: list[dict], drawn: list[dict], seed: int, topic: str, bucket: str) -> list[dict]:
    """The extended reserve: every article of the bucket NOT in its first draw, in a second seeded order.

    Used only when a bucket's first draw cannot fill its quota. It stays inside the same bucket (never borrows,
    so the proportions hold), and its separate seed leaves the first draw, and so every other bucket, unchanged.
    """
    taken = {r["pmcid"] for r in drawn}
    rest = [r for r in group if r["pmcid"] not in taken]  # group is sorted by PMCID, so `rest` is too
    random.Random(f"{seed}:{topic}:{bucket}:extended").shuffle(rest)
    return rest
