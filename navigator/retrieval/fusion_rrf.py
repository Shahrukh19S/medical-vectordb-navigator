"""Merging ranked lists into one by position (reciprocal rank fusion), not by score.

The meaning search returns dot products and the keyword search BM25 scores: two units with different ranges.
Adding them would let whichever spreads wider decide every ranking. Reciprocal rank fusion keeps only each
passage's POSITION in each list: a passage earns 1 / (RRF_K + rank) from every list it appears in, so a passage
both searches place reasonably well beats one a single search loved.

Lifted from the earlier project's fusion.py (same formula, same constant 60 from the method's paper, same
tie-break on the passage id), changed to work on chunk ids instead of framework document objects, and with
exact fractions so two passages tie only when their positions really are equivalent, never by float rounding.
"""

from __future__ import annotations

# dataclass: one merged result
from dataclasses import dataclass

# Fraction: exact sums of 1 / (k + rank)
from fractions import Fraction

from navigator import retrieval as cfg


@dataclass(frozen=True)
class Fused:
    """A passage after merging: its fused score and which lists surfaced it (in the order given)."""

    chunk_id: str
    score: Fraction
    found_by: tuple[str, ...]


def fuse(ranked: dict[str, list[str]], k: int, rrf_k: int = cfg.RRF_K) -> list[Fused]:
    """Merge named ranked lists (best first) into the top `k`, by fused score, ties by chunk id.

    Args:
        ranked: each list's name mapped to its chunk ids, best first; an id appears at most once per list.
        k: how many merged results to keep.
        rrf_k: the damping constant; larger means first place matters less.
    """
    if k < 1:
        raise ValueError(f"k = {k} must be at least 1")
    scores: dict[str, Fraction] = {}
    found_by: dict[str, list[str]] = {}
    for name, ids in ranked.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"list {name!r} repeats a chunk id")
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, Fraction(0)) + Fraction(1, rrf_k + rank)
            found_by.setdefault(chunk_id, []).append(name)
    order = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [Fused(i, scores[i], tuple(found_by[i])) for i in order[:k]]
