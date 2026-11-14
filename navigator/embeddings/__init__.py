"""Embeddings: turn the frozen chunks and the key's questions into vectors, search them exactly, and score them.

Built step by step: `weights.py` (each model's weight file, pinned and checked), `encoders.py` (one wrapper per
model, built from that model's own card and settings files), then the runs, search, scoring and the seal.

The contestants and the encoders behind them (a contestant is what gets scored; MedCPT needs two encoders):
- `medcpt-article`: chunks through the MedCPT article encoder, questions through the MedCPT query encoder;
- `bge-small`: one encoder for both, with the card's search instruction in front of each question;
- `bge-m3`: one encoder for both, no instruction (its card says none is needed).

Where things live (all paths derive from the project root):
- .hf_cache/       the downloaded model files (git-ignored), shared with the chunk stage's tokenizer files;
- data/embeddings/ the chunk vectors, one file per contestant (git-ignored: large, rebuilt from pinned models);
- results/         committed records with counts, hashes and timings only.
"""

# navigator: PROJECT_ROOT, resolved from the package location (importing it also loads .env)
import navigator

EMBEDDINGS_DIR = navigator.PROJECT_ROOT / "data" / "embeddings"

# contestant key -> (encoder for chunks, encoder for questions). Keys match the chunk records' `tokens` keys.
CONTESTANTS: dict[str, tuple[str, str]] = {
    "medcpt-article": ("medcpt-article", "medcpt-query"),
    "bge-small": ("bge-small", "bge-small"),
    "bge-m3": ("bge-m3", "bge-m3"),
}
