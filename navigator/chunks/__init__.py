"""Frozen chunks: cut the frozen clean text into chunks that fit every candidate model, then freeze them.

Built step by step: `models.py` (the five candidate models and the rule that reads each one's real input limit),
`fetch.py` (their tokenizer and settings files, pinned, then read offline), `tokens.py` (counting with each
model's own tokenizer, caps removed), `probe.py` (the tokenizer probe on 10 audit articles), `split.py` (cutting
an article's clean text into chunk bodies, and each chunk's ID) and `header.py` (each chunk's section label).

Where things live (all paths derive from the project root):
- .hf_cache/   the downloaded tokenizer and settings files (git-ignored; no model weights);
- data/chunks/ the frozen chunks (git-ignored: they are full article text);
- results/     committed reports that carry counts only, never article text.
"""

# navigator: PROJECT_ROOT, resolved from the package location (importing it also loads .env)
import navigator

HF_CACHE_DIR = navigator.PROJECT_ROOT / ".hf_cache"
CHUNKS_DIR = navigator.PROJECT_ROOT / "data" / "chunks"
RESULTS_DIR = navigator.PROJECT_ROOT / "results"

# The decided chunk budget, counted WITHOUT special tokens unless a name says otherwise. A model with a 512-token
# limit reads header + body inside 448 tokens (its own 2 special tokens included), which leaves room for a
# 61-token question and the separator a reranker adds between question and passage: 448 + 61 + 1 = 510.
BODY_TOKENS = 384  # the chunk body
HEADER_TOKENS = 62  # the header text: a 64-token slot (448 - 384) less the 2 special tokens it holds
JOINED_TOKENS = 448  # header, blank line and body together, WITH a single text's special tokens
QUERY_TOKENS = 61  # the longest question the evaluation key may hold
SHORT_TOKENS = 64  # a chunk under this is counted as short in the report

# How the clean text is laid out (fixed by the clean-text stage, relied on here; chunk IDs hash these).
SECTION_SEPARATOR = " > "  # between the levels of a section path: "Methods > Statistical analysis"
BLOCK_JOINER = chr(10) * 2  # a blank line between blocks in an article's clean text, so also inside a chunk body
LINE_JOINER = chr(10)  # a line break between list items inside one block
