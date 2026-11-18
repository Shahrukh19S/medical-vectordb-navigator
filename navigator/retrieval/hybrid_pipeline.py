"""One runner for every retrieval setup: meaning search, keyword search, the merge, and an optional reranker.

The setups being compared differ ONLY in which of these stages run, so a measured difference between two of
them cannot come from anything else:

- dense: the meaning search's list alone
- keyword: the keyword search's list alone
- hybrid: both lists merged by reciprocal rank fusion, no reranker
- hybrid+minilm-cross / hybrid+medcpt-cross: the merged 50 re-scored by that cross-encoder

Every setup hands the answer stage the same number of passages (`final_k`), so none can win on volume.

The first-stage lists come either live from the index (`first_stage`, used by the query command) or from the
frozen record of the main questions (used when scoring, so a score never depends on a live service). Each stage
is timed; the reranker is warmed first so its one-time set-up cost never lands inside a question's timing.
"""

from __future__ import annotations

# time.perf_counter: per-stage timings
import time

# dataclass: a stage timing and a pipeline result
from dataclasses import dataclass, field

# typing.Any: the Pinecone index and reranker objects (tests pass fakes)
from typing import Any

from navigator import retrieval as cfg
from navigator.retrieval.fusion_rrf import fuse

# The setups, in the order they are reported; the reranker key is None where no reranker runs.
SETUPS: dict[str, str | None] = {
    "dense": None,
    "keyword": None,
    "hybrid": None,
    "hybrid+minilm-cross": "minilm-cross",
    "hybrid+medcpt-cross": "medcpt-cross",
}


@dataclass(frozen=True)
class Step:
    """One stage: its name, how long it took, and how many passages came out of it."""

    name: str
    seconds: float
    passages: int


@dataclass
class Result:
    """What one setup returned for one question.

    `chunk_ids` are the passages handed to the answer stage (always `final_k` of them); `ranked` is the setup's
    whole order (the first-stage list itself, or the merged / re-scored 50), which scoring reads to measure
    ranks below the answer depth. `chunk_ids` is always the head of `ranked`.
    """

    setup: str
    chunk_ids: list[str]
    ranked: list[str]
    steps: list[Step] = field(default_factory=list)
    passages_cut: int = 0

    @property
    def seconds(self) -> float:
        return sum(step.seconds for step in self.steps)


def run(
    setup: str,
    dense: list[str],
    keyword: list[str],
    question: str,
    passage_of: dict[str, str],
    rerankers: dict[str, Any] | None = None,
    final_k: int = cfg.ANSWER_K,
) -> Result:
    """Run one setup over first-stage lists already fetched; return the final_k chunk ids it hands on."""
    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}: choose one of {', '.join(SETUPS)}")
    if setup == "dense":
        return Result(setup, dense[:final_k], list(dense))
    if setup == "keyword":
        return Result(setup, keyword[:final_k], list(keyword))

    start = time.perf_counter()
    merged = [f.chunk_id for f in fuse({"dense": dense, "keyword": keyword}, cfg.FUSED_DEPTH)]
    steps = [Step("fuse", time.perf_counter() - start, len(merged))]
    key = SETUPS[setup]
    if key is None:
        return Result(setup, merged[:final_k], merged, steps)

    reranker = (rerankers or {}).get(key)
    if reranker is None:
        raise ValueError(f"setup {setup!r} needs the {key} reranker loaded")
    start = time.perf_counter()
    ranked, cut = reranker.rerank(question, merged, [passage_of[i] for i in merged])
    steps.append(Step(f"rerank:{key}", time.perf_counter() - start, len(ranked)))
    if sorted(ranked) != sorted(merged):
        raise ValueError(f"the {key} reranker returned a different set of passages than it was given")
    return Result(setup, ranked[:final_k], ranked, steps, cut)


def first_stage(
    ix: Any, question: str, query_vector, number: dict[str, int]
) -> tuple[list[str], list[str], list[Step]]:
    """The live first stage: the meaning top DENSE_DEPTH and the keyword top KEYWORD_DEPTH from the index."""
    from navigator.retrieval import index, keywords

    start = time.perf_counter()
    dense = index.dense_search(ix, query_vector, cfg.DENSE_DEPTH)
    dense_step = Step("dense", time.perf_counter() - start, len(dense))
    start = time.perf_counter()
    hits = keywords.sparse_search(ix, keywords.query_sparse(question, number), cfg.KEYWORD_DEPTH)
    keyword = [chunk_id for chunk_id, _ in hits]
    return dense, keyword, [dense_step, Step("keyword", time.perf_counter() - start, len(keyword))]
