"""A small keyword search (BM25) over the frozen chunks, used only to find OTHER chunks that may answer a question.

Why keyword search and not a vector model: every embedding model here is a contestant in the later bake-off, so
letting one of them decide which chunks count as answers would tilt the key toward it. BM25 scores a chunk by the
question's words it contains, weighting rare words more and long chunks less, with no model at all.

The settings are fixed before any question is written (a tokenizer tuned on the questions would be fitted to
them): a word is a run of letters and digits, lowercased, so "GLP-1" gives "glp" and "1"; k1 = 1.2 (how quickly
repeats of a word stop adding score) and b = 0.75 (how strongly long chunks are discounted), the textbook values.
The index holds what the models read: the chunk's header, a blank line, then its body.

The word weight is idf = ln(1 + (N - df + 0.5) / (df + 0.5)): N chunks, df of them holding the word. This form
is never negative, so a word found in most chunks adds a little rather than subtracting. Results with a zero
score are dropped, and equal scores are ordered by chunk id, so the same query always gives the same list.
"""

# collections.Counter: word counts per chunk
import collections

# math.log: the word weight
import math

K1 = 1.2
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercased runs of letters and digits; everything else separates words."""
    words, current = [], []
    for char in text.lower():
        if char.isalnum():
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def passage(chunk: dict) -> str:
    """The text a model reads for one chunk, the same text the index holds: header, blank line, body."""
    return chunk["header"] + chr(10) * 2 + chunk["body"]


class BM25:
    """An inverted index over a set of texts, searched with BM25."""

    def __init__(self, texts: dict[str, str], k1: float = K1, b: float = B) -> None:
        self.k1, self.b = k1, b
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
        for doc_id, text in texts.items():
            counts = collections.Counter(tokenize(text))
            self.lengths[doc_id] = sum(counts.values())
            for word, tf in counts.items():
                self.postings[word].append((doc_id, tf))
        self.n = len(texts)
        self.average = sum(self.lengths.values()) / self.n if self.n else 0.0

    def idf(self, word: str) -> float:
        df = len(self.postings.get(word, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[str, float]:
        """Every chunk with a non-zero score for `query` (each distinct query word counted once)."""
        totals: dict[str, float] = collections.defaultdict(float)
        for word in set(tokenize(query)):
            weight = self.idf(word)
            for doc_id, tf in self.postings.get(word, ()):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[doc_id] / self.average)
                totals[doc_id] += weight * tf * (self.k1 + 1) / (tf + norm)
        return {doc_id: score for doc_id, score in totals.items() if score > 0}

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """The `k` best chunks, highest score first, equal scores ordered by chunk id."""
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]


def chunk_index(chunks: list[dict]) -> BM25:
    """The index over every frozen chunk, as the models read them."""
    return BM25({chunk["id"]: passage(chunk) for chunk in chunks})
