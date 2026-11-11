"""Code checks on every drafted question, run BEFORE any person or outside checker reads it.

Anything a rule can decide mechanically is decided here, so the reading effort goes only to what needs judgement.
A failed check is a REJECT with its reason (the draft is rewritten or skipped); a FLAG never rejects, it puts the
question in front of a person with the reason. Every limit below is fixed before the first draft exists.

A draft is a dict: id, chunk_id, question, kept_terms (the medical terms copied exactly from the passage), span
{start, end, text} (the exact body words that answer it, one sentence or less) and core {start, end, text} (the
exact words inside the span that ARE the answer). Offsets index the chunk body.

The checks:
- length: at most QUERY_TOKENS tokens, special tokens not counted, under every query-side tokenizer;
- span and core: inside the body, their text matches the body there, the core sits inside the span, the span
  holds no sentence end before its last character;
- kept terms: each occurs in the passage and in the question, and is at most MAX_TERM_WORDS words;
- copied wording: the longest run of consecutive question words also found consecutively in the passage, with
  kept terms ending a run, must stay under MAX_COPIED_RUN words;
- form: no banned phrase (they make a question depend on knowing its article), no yes/no opener;
- giveaway: no standalone number from the answer core in the question (digits inside a word such as GLP-1 or
  HbA1c, or inside a kept term such as "type 2", are not numbers here);
- flags: kept-term words over KEPT_SHARE_FLAG of the question's content words; another span number repeated;
- duplicates (across drafts): content-word Jaccard at or above DUPLICATE_STOP rejects the later question in
  sample order; READ_BAND is listed for a person to read; the spread of all pairs is reported beside it.
"""

# itertools.combinations: every pair of drafts for the duplicate check
import itertools

# statistics.median: the duplicate spread
import statistics

from navigator.answer_key.bm25 import tokenize
from navigator.chunks import QUERY_TOKENS

MAX_COPIED_RUN = 4  # a copied run of this many words or more is a reject
MAX_TERM_WORDS = 4  # a kept term longer than this is a reject (real drug, gene and test names are short)
KEPT_SHARE_FLAG = 0.6  # kept-term words above this share of content words: flagged for reading
DUPLICATE_STOP = 0.6  # content-word Jaccard at or above this: the later question is rejected
READ_BAND = (0.4, 0.6)  # at least the first, below the second: listed for reading

# The query-side tokenizers a question must fit: both rerankers (question + passage in 512) and MedCPT's query
# encoder (64 including its 2 special tokens).
QUERY_SIDE_KEYS = ("medcpt-cross", "minilm-cross", "medcpt-query")

# Phrases that make a question depend on knowing which article it came from.
BANNED_PHRASES = ("this study", "the authors", "the patients", "this trial", "the present study")

# First words that make a yes/no question.
YES_NO_OPENERS = frozenset(
    {"is", "are", "does", "do", "did", "can", "was", "were", "has", "have", "will", "should", "could"}
)

# Words before a full stop that do NOT end a sentence ("et al.", "vs.", "e.g.", "i.e.", "Fig."). Decimals never
# end one either: their full stop is followed by a digit, not by a space.
NOT_SENTENCE_ENDS = frozenset({"al", "vs", "e.g", "i.e", "fig"})

# Common function words left out of "content words" (the duplicate and kept-share checks). Kept terms count as
# content words. Written once, before any draft, and never edited to suit a result.
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "without",
        "and",
        "or",
        "but",
        "nor",
        "as",
        "than",
        "then",
        "that",
        "this",
        "these",
        "those",
        "which",
        "what",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "it",
        "its",
        "their",
        "they",
        "them",
        "there",
        "here",
        "into",
        "onto",
        "over",
        "under",
        "between",
        "among",
        "during",
        "after",
        "before",
        "about",
        "against",
        "through",
        "per",
        "not",
        "no",
        "any",
        "all",
        "each",
        "both",
        "more",
        "most",
        "less",
        "such",
        "so",
        "if",
        "while",
        "also",
        "only",
        "other",
        "same",
        "very",
        "up",
        "out",
        "off",
        "we",
        "you",
        "he",
        "she",
        "his",
        "her",
        "our",
        "your",
        "i",
        "me",
        "my",
        "us",
        "within",
        "upon",
        "via",
        "whether",
        "either",
        "neither",
        "one",
    ]
)

# Punctuation and signs peeled off a word before asking whether it is a number (chr(34) is the double quote).
NUMBER_STRIP = "()[]{},;:%'<>=+-±−~≈*" + chr(34)


def reject(code: str, detail: str) -> dict:
    return {"code": code, "detail": detail}


def words(text: str) -> list[str]:
    """The comparison words of a text: lowercased runs of letters and digits (the keyword search's rule)."""
    return tokenize(text)


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOP_WORDS]


def sentence_ends(text: str) -> list[int]:
    """Positions of sentence-ending marks inside `text` that are followed by a space (so not the final one)."""
    ends = []
    for i, char in enumerate(text[:-1]):
        if char in ".!?" and text[i + 1].isspace():
            before = text[:i].split()[-1].lower() if text[:i].split() else ""
            if char == "." and before.strip("(").rstrip(".") in NOT_SENTENCE_ENDS:
                continue
            ends.append(i)
    return ends


def term_positions(question_words: list[str], terms: list[str]) -> set[int]:
    """Indexes of question words that belong to an occurrence of a kept term."""
    marked = set()
    for term in terms:
        term_words = words(term)
        n = len(term_words)
        for i in range(len(question_words) - n + 1):
            if n and question_words[i : i + n] == term_words:
                marked.update(range(i, i + n))
    return marked


def longest_copied_run(question: str, body: str, terms: list[str]) -> tuple[int, str]:
    """The longest run of consecutive question words found consecutively in the body; a kept term ends a run."""
    q, b = words(question), words(body)
    kept = term_positions(q, terms)
    grams = {tuple(b[i : i + n]) for n in range(1, len(q) + 1) for i in range(len(b) - n + 1)}
    best, best_run = 0, ""
    for i in range(len(q)):
        j = i
        while j < len(q) and j not in kept and tuple(q[i : j + 1]) in grams:
            j += 1
        if j - i > best:
            best, best_run = j - i, " ".join(q[i:j])
    return best, best_run


def without_terms(text: str, terms: list[str]) -> str:
    """`text` with every kept-term occurrence blanked, so digits inside a term are never read as numbers."""
    for term in sorted(terms, key=len, reverse=True):
        text = text.replace(term, " ")
    return text


def standalone_numbers(text: str) -> set[str]:
    """Numbers that stand as their own word: "0.8%" gives 0.8, "1,000" gives 1000; "GLP-1" and "HbA1c" give none."""
    found = set()
    for piece in text.split():
        core = piece.strip(NUMBER_STRIP).rstrip(".")
        bare = core.replace(",", "")
        if bare and all(c.isdigit() or c == "." for c in bare) and any(c.isdigit() for c in bare):
            found.add(bare.strip("."))
    return found


def overlap_share(question: str, body: str, terms: list[str], with_terms: bool) -> float:
    """Share of the question's content words that also occur in the passage, with or without kept-term words."""
    q = words(question)
    kept = term_positions(q, terms)
    chosen = [w for i, w in enumerate(q) if w not in STOP_WORDS and (with_terms or i not in kept)]
    passage_words = set(words(body))
    return round(sum(w in passage_words for w in chosen) / len(chosen), 4) if chosen else 0.0


def check_draft(draft: dict, body: str, counters: dict, *, header: str) -> dict:
    """Every per-draft check. `counters` maps each query-side tokenizer key to a function: text -> tokens.

    `header` is the chunk's header (title and section line). The models and the keyword search read header and
    body together, so copied wording, kept terms and overlap are measured against BOTH; the span and core still
    point into the body only (the answer must be a body fact). It is a required keyword so no caller can leave
    the header out by accident (an earlier version measured the body alone, and title words slipped through).

    Returns {"rejects": [...], "flags": [...], "measures": {...}}; an empty rejects list means the draft passes.
    """
    passage = header + chr(10) * 2 + body if header else body
    question, terms = draft["question"], list(draft.get("kept_terms", []))
    span, core = draft["span"], draft["core"]
    rejects, flags = [], []

    lengths = {key: counters[key](question) for key in QUERY_SIDE_KEYS}
    if max(lengths.values()) > QUERY_TOKENS:
        rejects.append(reject("too_long", f"{max(lengths.values())} tokens (limit {QUERY_TOKENS})"))

    for name, part in (("span", span), ("core", core)):
        start, end = part["start"], part["end"]
        if not (0 <= start < end <= len(body)) or body[start:end] != part["text"]:
            rejects.append(reject(f"{name}_mismatch", f"{name} offsets do not hold its text in the body"))
    if not (span["start"] <= core["start"] and core["end"] <= span["end"]):
        rejects.append(reject("core_outside_span", "the answer core is not inside the span"))
    if sentence_ends(span["text"].rstrip()):
        rejects.append(reject("span_two_sentences", "the span holds more than one sentence"))

    for term in terms:
        if term not in passage:
            rejects.append(reject("term_not_in_passage", term))
        if term not in question:
            rejects.append(reject("term_not_in_question", term))
        if len(words(term)) > MAX_TERM_WORDS:
            rejects.append(reject("term_too_long", f"{term} ({len(words(term))} words)"))

    # header and body measured apart: a run must be consecutive in one of them (no run across the join)
    run, run_text = max(longest_copied_run(question, header, terms), longest_copied_run(question, body, terms))
    if run >= MAX_COPIED_RUN:
        rejects.append(reject("copied_run", f"{run} words copied: {run_text}"))

    lowered = " " + " ".join(words(question)) + " "
    for phrase in BANNED_PHRASES:
        if " " + phrase + " " in lowered:
            rejects.append(reject("banned_phrase", phrase))
    first = words(question)[:1]
    if first and first[0] in YES_NO_OPENERS:
        rejects.append(reject("yes_no", first[0]))

    question_numbers = standalone_numbers(without_terms(question, terms))
    core_numbers = standalone_numbers(without_terms(core["text"], terms))
    span_numbers = standalone_numbers(without_terms(span["text"], terms))
    if question_numbers & core_numbers:
        rejects.append(reject("gives_away_number", ", ".join(sorted(question_numbers & core_numbers))))
    repeated = (question_numbers & span_numbers) - core_numbers
    if repeated:
        flags.append({"code": "repeats_span_number", "detail": ", ".join(sorted(repeated))})

    content = content_words(question)
    kept_content = [
        w for i, w in enumerate(words(question)) if w not in STOP_WORDS and i in term_positions(words(question), terms)
    ]
    share = round(len(kept_content) / len(content), 4) if content else 0.0
    if share > KEPT_SHARE_FLAG:
        flags.append({"code": "kept_terms_share", "detail": f"{share:.0%} of content words are kept terms"})

    measures = {
        "tokens": lengths,
        "longest_copied_run": run,
        "kept_share": share,
        "overlap_with_terms": overlap_share(question, passage, terms, True),
        "overlap_without_terms": overlap_share(question, passage, terms, False),
    }
    return {"rejects": rejects, "flags": flags, "measures": measures}


def query_counters() -> dict:
    """Token counters for the query-side tokenizers, from the pinned local files (no network, no caps).

    Imported here, not at the top, so the checks themselves run without the tokenizer library.
    """
    from navigator.chunks import tokens
    from navigator.chunks.models import CANDIDATES, QUERY_SIDE

    specs = {spec.key: spec for spec in (*CANDIDATES, *QUERY_SIDE)}
    loaded = {key: tokens.load(specs[key]) for key in QUERY_SIDE_KEYS}
    return {key: (lambda text, t=tokenizer: tokens.count(t, text)) for key, tokenizer in loaded.items()}


def jaccard(left: str, right: str) -> float:
    a, b = set(content_words(left)), set(content_words(right))
    return round(len(a & b) / len(a | b), 4) if a | b else 0.0


def check_duplicates(drafts: list[dict]) -> dict:
    """Pairwise content-word Jaccard over `drafts` (given in sample order).

    Returns the rejected LATER ids with their earlier match, the pairs to read, and the spread of every pair,
    so the fixed cut-offs can be judged against how alike these questions really are.
    """
    rejected, to_read, scores = {}, [], []
    for earlier, later in itertools.combinations(drafts, 2):
        score = jaccard(earlier["question"], later["question"])
        scores.append(score)
        if score >= DUPLICATE_STOP and later["id"] not in rejected:
            rejected[later["id"]] = {"like": earlier["id"], "jaccard": score}
        elif READ_BAND[0] <= score < READ_BAND[1]:
            to_read.append({"ids": [earlier["id"], later["id"]], "jaccard": score})
    ordered = sorted(scores)
    spread = (
        {
            "pairs": len(ordered),
            "min": ordered[0],
            "median": statistics.median(ordered),
            "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            "max": ordered[-1],
        }
        if ordered
        else {"pairs": 0}
    )
    return {"rejected": rejected, "to_read": to_read, "spread": spread}
