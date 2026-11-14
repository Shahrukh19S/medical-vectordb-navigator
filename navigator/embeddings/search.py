"""Exact search: every question against every chunk vector, no approximate index.

Why exact: this stage compares embedding MODELS. An approximate index (what a vector database uses for speed)
can miss a true neighbour, and that miss would be mixed into the model's score. At 12,364 chunks the exact
answer is one matrix multiply per model: (questions x dimensions) times (dimensions x chunks) gives every
question's score against every chunk at once.

The score is the dot product for every model. For the two BGE models the rows are unit length, so the dot
product IS the cosine similarity; MedCPT's rows are used raw, as its model card searches them (its encoders
were trained with the raw dot product), so normalising them would change what the model means by "close".

Equal scores are ordered by chunk id, so the same question always gives the same list (the keyword control,
`answer_key.bm25`, uses the same rule).

No question text, key or score lives here: this module only ranks.
"""

# numpy: the matrix multiply and the ordering
import numpy as np

# the keyword control is the existing BM25 index over header + body, reused as it is
from navigator.answer_key.bm25 import BM25


def exact_top_k(chunk_vectors: np.ndarray, chunk_ids: list[str], query_vectors: np.ndarray, k: int) -> list[list[str]]:
    """The `k` highest-scoring chunk ids for each query row, best first, equal scores by chunk id.

    Args:
        chunk_vectors: one row per chunk, in the same order as `chunk_ids`.
        chunk_ids: the id of each row.
        query_vectors: one row per question, same width as the chunk rows.
        k: how many results to keep per question.
    """
    if chunk_vectors.shape[0] != len(chunk_ids):
        raise ValueError(f"{chunk_vectors.shape[0]} vector rows but {len(chunk_ids)} chunk ids")
    if query_vectors.ndim != 2 or query_vectors.shape[1] != chunk_vectors.shape[1]:
        raise ValueError(f"query width {query_vectors.shape} does not match chunk width {chunk_vectors.shape[1]}")
    if not 0 < k <= len(chunk_ids):
        raise ValueError(f"k = {k} is outside 1 to {len(chunk_ids)}")
    # each chunk's position in id order: the tie-break key, computed once
    id_rank = np.empty(len(chunk_ids), dtype=np.int64)
    id_rank[np.argsort(np.array(chunk_ids))] = np.arange(len(chunk_ids))
    scores = query_vectors @ chunk_vectors.T  # (questions, chunks)
    ranked = []
    for row in scores:
        # lexsort sorts by the LAST key first: score descending, then id ascending among equal scores
        order = np.lexsort((id_rank, -row))[:k]
        ranked.append([chunk_ids[i] for i in order])
    return ranked


def keyword_top_k(index: BM25, questions: list[str], k: int) -> list[list[str]]:
    """The keyword control: BM25's `k` best chunk ids per question (fewer when fewer chunks share a word)."""
    return [[doc_id for doc_id, _ in index.search(question, k)] for question in questions]
