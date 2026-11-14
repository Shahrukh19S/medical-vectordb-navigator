"""Exact search: the true top k by dot product, equal scores by chunk id, and the keyword control.

All on tiny hand-made vectors, so every expected order can be read off the numbers.
"""

# numpy: the hand-made vectors
import numpy as np

# pytest: raises for the refusals
import pytest

from navigator.answer_key.bm25 import BM25
from navigator.embeddings.search import exact_top_k, keyword_top_k


def test_the_top_k_is_ordered_by_dot_product():
    chunks = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    query = np.array([[1.0, 0.2]], dtype=np.float32)
    # dot products: a 1.0, b 0.2, c 0.84
    assert exact_top_k(chunks, ["a", "b", "c"], query, 3) == [["a", "c", "b"]]
    assert exact_top_k(chunks, ["a", "b", "c"], query, 1) == [["a"]]


def test_equal_scores_are_ordered_by_chunk_id_not_by_row():
    chunks = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    assert exact_top_k(chunks, ["z", "a", "m"], query, 3) == [["a", "m", "z"]]


def test_raw_vectors_are_searched_raw_not_as_cosine():
    """A longer vector scores higher by dot product even at a wider angle: MedCPT's rows are used this way."""
    chunks = np.array([[3.0, 3.0], [1.0, 0.0]], dtype=np.float32)
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    # dot: long 3.0 beats aligned 1.0; cosine would rank "aligned" first (1.0 vs 0.707)
    assert exact_top_k(chunks, ["long", "aligned"], query, 2) == [["long", "aligned"]]


def test_each_query_row_gets_its_own_list():
    chunks = np.eye(3, dtype=np.float32)
    queries = np.array([[0, 0, 1], [0, 1, 0]], dtype=np.float32)
    assert exact_top_k(chunks, ["a", "b", "c"], queries, 1) == [["c"], ["b"]]


def test_mismatched_shapes_and_k_are_refused():
    chunks = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="chunk ids"):
        exact_top_k(chunks, ["a", "b"], chunks[:1], 1)
    with pytest.raises(ValueError, match="width"):
        exact_top_k(chunks, ["a", "b", "c"], np.ones((1, 2), dtype=np.float32), 1)
    with pytest.raises(ValueError, match="outside"):
        exact_top_k(chunks, ["a", "b", "c"], chunks[:1], 4)


def test_the_keyword_control_reuses_bm25_as_it_is():
    index = BM25({"a": "liver fat score", "b": "kidney", "c": "liver"})
    assert keyword_top_k(index, ["liver fat"], 5) == [["a", "c"]]
