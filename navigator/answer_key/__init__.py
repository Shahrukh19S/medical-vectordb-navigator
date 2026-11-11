"""The frozen answer key: questions written from a seeded sample of the frozen chunks, each pointing at the chunk
ids that answer it, built before any model runs so no model can be fitted to it.

Built step by step: `sample.py` (which articles and chunks questions are written from), `bm25.py` and `checks.py`
(keyword search and the code checks on every draft), `drafts.py` (the drafting log: which chunk each question is
written from, every attempt and its check result). Later steps add the batches for the outside checker and the
freeze.

Where things live (all paths derive from the project root):
- data/key/  working files: drafts, candidates and checker batches carry passage text, and the plant list and its
             salt stay unseen until the reveal (git-ignored);
- results/   committed key records: ids, counts, offsets and hashes, never article text.

The constants below are fixed in the plan before any question exists, so no result can move them.
"""

# navigator: PROJECT_ROOT, resolved from the package location (importing it also loads .env)
import navigator

KEY_DIR = navigator.PROJECT_ROOT / "data" / "key"
RESULTS_DIR = navigator.PROJECT_ROOT / "results"
MANIFEST_FILE = navigator.PROJECT_ROOT / "manifest" / "manifest.json"

# The frozen chunks every answer must point into. A key built against other chunks would name ids that do not
# exist, so the sampler refuses to run unless the chunk file hashes to exactly this.
CHUNKS_FINGERPRINT = "8e6f4001160a48f84651b029753c74a0a2942c5e562ee8e66ece578f19e3377d"
CHUNKS_SHA256 = "81fc548f389d27cde74117029b3d05fe988499afcfeeae8aa8bb778b6c03c96d"

SEED = 2026  # the project seed, fixed before any chunk existed
MIN_BODY_TOKENS = 128  # a question is written only from a chunk body at least this long (about 85 words)
SAMPLE_SIZE = 150  # articles drawn, one question each: 85 main, 20 held-out, 45 extension (split after drafting)
PLANT_POOL_SIZE = 10  # articles set aside for the deliberately flawed checker controls
MAX_ATTEMPTS = 3  # a first draft plus at most 2 rewrites from the same chunk; then the chunk is skipped
CANDIDATE_K = 20  # keyword-search hits kept per route (question, answer span) in the whole-corpus check
