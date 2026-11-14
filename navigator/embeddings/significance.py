"""How far a difference between two searches on 85 questions can be trusted.

Lifted from the author's earlier project `adaptive-rag-docs` (MIT, commit 84ab7ae, `significance.py`), keeping
the four functions this comparison names in its seal and their tests; the two it does not use (a bootstrap
over a whole selection rule, nDCG) are left out. The arithmetic is unchanged, line for line, so numbers stay
comparable with that project.

Three questions, three tools:
- How good is one search? `wilson_interval`: the range its hit rate plausibly lies in, given 85 questions.
  It behaves sensibly near 0 and 1, where the textbook formula breaks (hit rates at depth 30 may sit high).
- Is there a real difference? `mcnemar_exact`: only questions where exactly one search finds the answer
  count (`discordance` counts them). If the two were equally good, each such question is a coin flip, and
  the binomial gives the exact two-sided p-value.
- How big is the difference? `bootstrap_delta`: redraw the questions with replacement many times, keeping
  each question's two results together (that is what "paired" means), and report the middle 95 percent of
  the redrawn differences. Seeded, so the same data always gives the same interval.

Standard library only: every formula is short enough to read in full.
"""

# math: square roots for the Wilson interval, binomial coefficients for McNemar
import math

# random: the seeded generator behind the bootstrap
import random

# collections.abc.Mapping: per-question results keyed by question id
from collections.abc import Mapping

BOOTSTRAP_RESAMPLES = 20_000  # redraws; enough that the interval's ends move less than a question's weight
BOOTSTRAP_SEED = 20260914  # the earlier project's seed, kept so the method is identical


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson score interval for a proportion.

    Args:
        successes: How many items succeeded.
        n: How many items there were.
        z: The normal quantile; 1.96 gives a 95% interval.

    Returns:
        (low, high). (0.0, 1.0) when there are no items, since nothing is known.
    """
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs.

    Two-sided: a lopsided split in EITHER direction gives a small p. A caller asking "did the second one
    win?" must also check the direction (only_second > only_first); the p-value alone cannot say who won.

    Args:
        only_first: Questions the first search got right and the second got wrong.
        only_second: Questions the second search got right and the first got wrong.

    Returns:
        The probability, if the two were equally good, of a split at least this lopsided. 1.0 when the
        searches never disagree.
    """
    n = only_first + only_second
    if n == 0:
        return 1.0
    smaller = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(smaller + 1)) / 2**n
    return min(1.0, 2 * tail)


def discordance(first: Mapping[str, bool], second: Mapping[str, bool]) -> tuple[int, int]:
    """Count the questions where exactly one of two searches succeeded, paired by question id.

    Raises:
        ValueError: The two were scored on different questions, which would make pairing meaningless and
            the test silently wrong.
    """
    if set(first) != set(second):
        raise ValueError("the two searches were scored on different questions")
    only_first = sum(1 for q in first if first[q] and not second[q])
    only_second = sum(1 for q in first if second[q] and not first[q])
    return only_first, only_second


def bootstrap_delta(
    first: Mapping[str, float],
    second: Mapping[str, float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """The paired difference in means (SECOND minus FIRST), with a 95% percentile interval.

    Returns:
        delta, low, high, and the share of redraws where the difference was zero or below.

    Raises:
        ValueError: The two were scored on different questions.
    """
    if set(first) != set(second):
        raise ValueError("the two searches were scored on different questions")
    ids = sorted(first)
    differences = [second[q] - first[q] for q in ids]
    generator = random.Random(seed)
    means = sorted(sum(generator.choice(differences) for _ in ids) / len(ids) for _ in range(resamples))
    return {
        "delta": sum(differences) / len(ids),
        "low": means[int(0.025 * resamples)],
        "high": means[int(0.975 * resamples) - 1],
        "share_at_or_below_zero": sum(1 for m in means if m <= 0) / resamples,
    }
