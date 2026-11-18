"""Hybrid retrieval over the frozen chunks on Pinecone: the index, keyword search, fusion, reranking, citations.

This package is the search pipeline the navigator runs. It reads what earlier packages froze (the chunks, the
bge-m3 vectors, the answer key) and never edits them: everything here imports from `chunks`, `embeddings` and
`answer_key` and writes only its own records (`results/retrieval_*.json`).

Every setting below is FIXED IN ADVANCE, before any search result is seen, and is recorded into each run record
so a published number can be traced to the settings that produced it.
"""

# One index holds every chunk: the meaning vectors, the searchable text, the citation and filter fields, and a
# keyword-weights field that is declared now and left empty. A schema cannot change once an index exists, so
# the field must be there from the start if our own keyword weights are ever needed; filling it later is an
# update, not a rebuild.
INDEX_NAME = "navigator-bge-m3"

# One namespace for both topics. Pinecone searches one namespace per call, and keyword scores from two
# namespaces are not comparable, while every check here needs one ranked list over the whole collection.
# Per-topic search is a filter on the `topic` / `topics` fields instead.
NAMESPACE = "articles"

# Field names in the index schema.
DENSE_FIELD = "dense"
SPARSE_FIELD = "sparse"
TEXT_FIELD = "passage"  # what bm25.passage(chunk) builds: header, blank line, body

# The dense field's settings. bge-m3 writes unit-length vectors, so dot product equals cosine; dot product is
# also what the embedding comparison used for its exact search, which keeps the parity check like for like.
DIMENSION = 1024
METRIC = "dotproduct"

# The text field's word handling: English, no stemming, no stop-word removal, the same choices as the local
# BM25 it is compared with. Word variants (diabetic, diabetes) are the meaning search's job; dropping stop
# words can change medical meaning ("vitamin A").
TEXT_SETTINGS = {"language": "en", "stemming": False, "stop_words": False}

# Starter's only region.
DEPLOYMENT = {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"}

# Upload limits: Pinecone accepts at most 1,000 documents or 2 MB per request. Batches are packed well under
# both, measured on the serialised request, never assumed from a document count.
MAX_BATCH_DOCUMENTS = 100
MAX_BATCH_BYTES = 1_800_000

# The pilot uploads this many chunks first, so the write units can be read on the console before the rest.
PILOT_SIZE = 1_000

# How deep each search's list is before merging, and the merge constant (from the earlier project's pipeline,
# read at source; never tuned on the key).
DENSE_DEPTH = 30
KEYWORD_DEPTH = 25
FUSED_DEPTH = 50
RRF_K = 60

# How many passages every setup hands the answer stage (the earlier project's RETRIEVAL_K, read at source:
# "the model must always be handed the same amount of text"). The rerankers are compared at this depth.
ANSWER_K = 5

# Parity: the hosted search must reproduce the exact local search closely before anything is built on it.
# The exact search found a correct passage in the top 30 for 83 of the 85 main questions.
PARITY_MIN_HITS = 82
PARITY_MIN_MEAN_OVERLAP = 0.95
