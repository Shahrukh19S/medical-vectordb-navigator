"""The embedding runs: a timing sample first, then the full run over every frozen chunk.

The timing sample answers "how long will the full run take on this card?" before committing an hour or more
of GPU time to it. It embeds the same 1,000 seeded chunks with each of the three chunk encoders and records
how fast each went, how much GPU memory it needed, and a projection for all 12,364 chunks.

How the clock is kept honest:
- The model is loaded BEFORE the clock starts: loading is a one-off cost, not a per-chunk one (it is recorded
  separately).
- The first batch is a warm-up and is dropped: the first GPU call pays one-off costs (starting the CUDA
  context, choosing kernels) that the other batches do not.
- Each batch is timed with the GPU synchronised before and after: GPU work runs asynchronously, so without a
  synchronise the clock would stop while the GPU is still busy.
- Chunks run longest first, in batches of 16: the hardest batch comes first (a memory problem shows at once),
  and chunks of similar length share a batch, so little work goes into padding. The full run uses the same
  rule, so the sample is timed the way the real run will go.

The projection: the sample's speed in TOKENS per second (warm-up excluded), times the model's total tokens
over all frozen chunks. Tokens, not chunks, because batches of long chunks take longer; a per-chunk rate from
a sample that is longer or shorter on average than the corpus would mislead. It is an INFERENCE until the
full run measures the real time.

The full run embeds every frozen chunk with one encoder and saves the vectors to the git-ignored
`data/embeddings/<key>.npy`, one row per chunk IN CHUNK-FILE ORDER (computed longest first for speed, then
put back), so row i is the chunk on line i of the chunk file. Before the run, the weight file is checked
against its pinned SHA-256; after it, every vector is checked (right shape, no NaN or infinity, length 1 where
the encoder normalises), 5 seeded chunks are re-embedded alone and compared with their saved rows, and a
committed record is written ONCE (`results/embedding_run_<key>.json`): what was embedded (model commit, weight
hash, chunk fingerprint, a hash of the chunk ids in row order), what came out (shape, file hash) and how long
the embedding itself took (the model load and the weight check are timed separately). A second run refuses:
the vectors and their record exist once.

No question, no answer key and no score is touched here.
"""

# hashlib: hashes of the vector file and of the chunk ids in row order
import hashlib

# json: serialise a record for the framing check
import json

# os: move the finished vector file into place in one step
import os

# random: the seeded samples of chunks
import random

# re: the framing check on each record before it is written
import re

# statistics: the median batch time
import statistics

# time: the wall clock for each batch (perf_counter: the highest-resolution clock available)
import time

# collections.abc: the type of an injectable clock and synchroniser (so tests can run without a GPU)
from collections.abc import Callable
from datetime import date
from importlib.metadata import version

# pathlib.Path: the vector file and the record file
from pathlib import Path

# numpy: the vector array, its checks and the .npy file
import numpy as np

# torch: GPU synchronisation, peak-memory counters and the card's facts
import torch

from navigator.answer_key import CHUNKS_FINGERPRINT, CHUNKS_SHA256
from navigator.chunks import RESULTS_DIR
from navigator.embeddings import CONTESTANTS, EMBEDDINGS_DIR
from navigator.embeddings.encoders import RULES, Encoder, passage_input
from navigator.embeddings.weights import encoder_specs, snapshot_folder, verify
from navigator.records import write_once, write_record

TIMING_SEED = 20261113  # fixed in the timing plan (2026-11-13) before any timing ran
SPOT_SEED = 20261114  # the 5 chunks re-embedded alone after a full run (fixed before the first run)
SPOT_SIZE = 5
SPOT_MIN_COSINE = 0.9999  # alone vs inside a batch: padding changes the order of arithmetic, not the meaning
NORM_TOLERANCE = 1e-3  # a normalised vector's length may differ from 1 by float rounding only
TIMING_SIZE = 1_000
BATCH_SIZE = 16
TIMING_FILE = RESULTS_DIR / "scratch" / "embedding_timing.json"  # git-ignored: an experiment, may be re-run

# The encoders that embed chunks (each contestant's first encoder); question encoders are not timed (85 questions).
CHUNK_ENCODERS: tuple[str, ...] = tuple(passage for passage, _ in CONTESTANTS.values())


def timing_sample(chunks: list[dict], size: int = TIMING_SIZE, seed: int = TIMING_SEED) -> list[dict]:
    """The same `size` chunks for every encoder, drawn with a fixed seed (same seed, same chunks, every run)."""
    return random.Random(seed).sample(chunks, size)


def longest_first(chunks: list[dict], key: str) -> list[dict]:
    """Chunks ordered by this encoder's token count, longest first; ties broken by chunk id (a fixed order)."""
    return sorted(chunks, key=lambda chunk: (-chunk["tokens"][key], chunk["id"]))


def batches(items: list, size: int = BATCH_SIZE) -> list[list]:
    """Consecutive batches of `size` (the last one may be shorter)."""
    return [items[start : start + size] for start in range(0, len(items), size)]


def cuda_sync() -> None:
    """Wait until the GPU has finished all queued work (no-op without a GPU)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_batches(
    run: Callable[[list], object],
    groups: list[list],
    clock: Callable[[], float] = time.perf_counter,
    sync: Callable[[], None] = cuda_sync,
) -> list[float]:
    """Seconds taken by `run` on each group, GPU-synchronised on both sides. Nothing is dropped here."""
    seconds = []
    for group in groups:
        sync()
        start = clock()
        run(group)
        sync()
        seconds.append(clock() - start)
    return seconds


def summarise(seconds: list[float], groups: list[list[dict]], key: str, all_chunks: list[dict]) -> dict:
    """Speed with the first (warm-up) batch dropped, and the projection for every chunk of the corpus.

    Raises:
        ValueError: fewer than 2 batches, so nothing is left after the warm-up.
    """
    if len(seconds) < 2:
        raise ValueError("at least 2 batches are needed: the first is a warm-up and is dropped")
    timed, timed_groups = seconds[1:], groups[1:]
    timed_chunks = sum(len(group) for group in timed_groups)
    timed_tokens = sum(chunk["tokens"][key] for group in timed_groups for chunk in group)
    total = sum(timed)
    tokens_per_second = timed_tokens / total
    corpus_tokens = sum(chunk["tokens"][key] for chunk in all_chunks)
    projected = corpus_tokens / tokens_per_second
    return {
        "batches_timed": len(timed),
        "warm_up_batches_dropped": 1,
        "chunks_timed": timed_chunks,
        "tokens_timed": timed_tokens,
        "seconds_timed": round(total, 3),
        "median_batch_seconds": round(statistics.median(timed), 4),
        "chunks_per_second": round(timed_chunks / total, 2),
        "tokens_per_second": round(tokens_per_second, 1),
        "corpus_chunks": len(all_chunks),
        "corpus_tokens": corpus_tokens,
        "projected_full_run_minutes": round(projected / 60, 1),
        "projection_status": "INFERRED (sample tokens per second x corpus tokens; the full run measures it)",
    }


def device_facts() -> dict:
    """What the measurement ran on, WITHOUT the card's model name (public-copy rule, 2026-11-13): its compute
    capability and memory are what decide speed and fit, and they are enough to reproduce the conditions."""
    facts = {
        "torch": version("torch"),
        "transformers": version("transformers"),
        "cuda_runtime": torch.version.cuda,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        facts["compute_capability"] = f"{props.major}.{props.minor}"
        facts["gpu_memory_gib"] = round(props.total_memory / 2**30, 2)
    return facts


def time_encoder(key: str, sample: list[dict], all_chunks: list[dict]) -> dict:
    """Load one encoder, time it on the sample (longest first, batches of 16), free it; return its summary."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    encoder = Encoder(key)
    load_seconds = time.perf_counter() - started
    try:
        groups = batches(longest_first(sample, key))
        seconds = time_batches(lambda group: encoder.encode([passage_input(key, c) for c in group], len(group)), groups)
        summary = summarise(seconds, groups, key, all_chunks)
        summary["load_seconds"] = round(load_seconds, 2)
        summary["dtype"] = str(encoder.dtype).removeprefix("torch.")
        if torch.cuda.is_available():
            summary["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        return summary
    finally:
        encoder.close()


def timing_record(all_chunks: list[dict], keys: tuple[str, ...] = CHUNK_ENCODERS) -> dict:
    """The whole timing sample: settings, the machine's facts, and one summary per chunk encoder."""
    sample = timing_sample(all_chunks)
    return {
        "date": date.today().isoformat(),
        "what": "timing sample before the full embedding run; no question, key or score involved",
        "settings": {
            "seed": TIMING_SEED,
            "sample_chunks": len(sample),
            "batch_size": BATCH_SIZE,
            "order": "longest first",
        },
        "machine": device_facts(),
        "encoders": {key: time_encoder(key, sample, all_chunks) for key in keys},
    }


def write_timing(record: dict, overwrite: bool) -> None:
    """Write the timing record to the git-ignored scratch folder (leak-scanned; replaced only with --overwrite)."""
    write_record(record, TIMING_FILE, overwrite)


# ---- the full run ----

# Words that must never reach a committed record (people, project-process ids and labels).
# They appear here, and planted in the tests that prove this check fires, only as words to REFUSE: a check
# has to name what it rejects, so these lines are the guard, not a description of the project.
FRAMING = re.compile(r"Creator|Claude|\bM\d+\b|[Mm]ilestone|BUILD-PLAN|[Hh]andoff|portfolio|learner")


class RunError(Exception):
    """A full run would replace existing vectors or a record, or its output failed a check."""


def vector_path(key: str) -> Path:
    """Where one encoder's chunk vectors live (git-ignored)."""
    return EMBEDDINGS_DIR / f"{key}.npy"


def run_record_path(key: str) -> Path:
    """Where one encoder's committed run record lives (written once)."""
    return RESULTS_DIR / f"embedding_run_{key}.json"


def ids_sha256(chunks: list[dict]) -> str:
    """SHA-256 of the chunk ids in row order, one per line: proves which chunk each row of the file holds."""
    return hashlib.sha256(chr(10).join(chunk["id"] for chunk in chunks).encode("utf-8")).hexdigest()


def embed_in_file_order(chunks: list[dict], key: str, encode: Callable[[list[dict]], np.ndarray]) -> np.ndarray:
    """Embed `chunks` in longest-first batches with `encode`, and return the rows in the ORIGINAL order."""
    position = {chunk["id"]: index for index, chunk in enumerate(chunks)}
    rows = None
    for group in batches(longest_first(chunks, key)):
        vectors = encode(group)
        if rows is None:
            rows = np.empty((len(chunks), vectors.shape[1]), dtype=np.float32)
        rows[[position[chunk["id"]] for chunk in group]] = vectors
    if rows is None:
        raise RunError("no chunks to embed")
    return rows


def check_vectors(vectors: np.ndarray, count: int, normalised: bool) -> dict:
    """Shape, finiteness and (for a normalising encoder) unit length; return the length range for the record."""
    if vectors.ndim != 2 or vectors.shape[0] != count:
        raise RunError(f"vectors have shape {vectors.shape}, expected {count} rows")
    if not np.isfinite(vectors).all():
        raise RunError("a vector holds NaN or infinity")
    norms = np.linalg.norm(vectors, axis=1)
    worst = float(np.abs(norms - 1).max())
    if normalised and worst > NORM_TOLERANCE:
        raise RunError(f"a normalised vector's length is off by {worst:.5f}")
    return {"norm_min": round(float(norms.min()), 4), "norm_max": round(float(norms.max()), 4)}


def framing_words(text: str) -> list[str]:
    """Every framing word found in a serialised record (must be none before it is written)."""
    return sorted(set(FRAMING.findall(text)))


def write_vectors(vectors: np.ndarray, path: Path) -> str:
    """Save the .npy under a temporary name, then move it into place in one step; return the file's SHA-256.

    An interrupted write therefore never leaves a half-written file under the real name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.npy")
    np.save(temporary, vectors)
    os.replace(temporary, path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def refuse_existing(key: str) -> None:
    """A full run happens once per encoder: refuse if its vectors or its record already exist."""
    for path in (run_record_path(key), vector_path(key)):
        if path.exists():
            raise RunError(f"{path.name} already exists: the full run for {key} is done once and never replaced")


def spot_check(chunks: list[dict], vectors: np.ndarray, encode: Callable[[list[dict]], np.ndarray]) -> float:
    """Re-embed SPOT_SIZE seeded chunks one at a time; return the lowest cosine against their saved rows."""
    rows = random.Random(SPOT_SEED).sample(range(len(chunks)), SPOT_SIZE)
    alone = np.concatenate([encode([chunks[i]]) for i in rows])
    saved = vectors[rows]
    cosines = (alone * saved).sum(1) / (np.linalg.norm(alone, axis=1) * np.linalg.norm(saved, axis=1))
    lowest = float(cosines.min())
    if lowest < SPOT_MIN_COSINE:
        raise RunError(f"a saved row differs from its chunk embedded alone (cosine {lowest:.6f})")
    return lowest


def full_run(key: str, chunks: list[dict]) -> dict:
    """Embed every chunk with one encoder, check and save the vectors, write the run record; return the record."""
    refuse_existing(key)
    spec = encoder_specs()[key]
    started = time.perf_counter()
    pin = verify(snapshot_folder(key), key)
    weight_check_seconds = time.perf_counter() - started
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    encoder = Encoder(key)
    load_seconds = time.perf_counter() - started
    try:

        def encode(group: list[dict]) -> np.ndarray:
            return encoder.encode([passage_input(key, chunk) for chunk in group], len(group))

        cuda_sync()
        started = time.perf_counter()
        vectors = embed_in_file_order(chunks, key, encode)
        cuda_sync()
        wall = time.perf_counter() - started
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
        norms = check_vectors(vectors, len(chunks), RULES[key].normalise)
        lowest = spot_check(chunks, vectors, encode)
        precision = str(encoder.dtype).removeprefix("torch.")
    finally:
        encoder.close()
    file_sha256 = write_vectors(vectors, vector_path(key))
    tokens = sum(chunk["tokens"][key] for chunk in chunks)
    record = {
        "what": "chunk vectors for one encoder: every frozen chunk, one row each, rows in chunk-file order",
        "encoder": {
            "key": key,
            "repo": spec.repo_id,
            "revision": spec.revision,
            "weight_file": pin.name,
            "weight_sha256": pin.sha256,
            "rule": {"pair_input": RULES[key].pair_input, "pooling": "cls", "normalised": RULES[key].normalise},
        },
        "chunks": {
            "count": len(chunks),
            "fingerprint": CHUNKS_FINGERPRINT,
            "chunks_jsonl_sha256": CHUNKS_SHA256,
            "ids_sha256_in_row_order": ids_sha256(chunks),
            "tokens": tokens,
        },
        "vectors": {
            "file": f"data/embeddings/{key}.npy",
            "shape": list(vectors.shape),
            "dtype": str(vectors.dtype),
            "sha256": file_sha256,
            **norms,
        },
        "run": {
            "date": date.today().isoformat(),
            "precision": precision,
            "batch_size": BATCH_SIZE,
            "order": "longest first, rows restored to chunk-file order",
            "embedding_seconds": round(wall, 1),
            "chunks_per_second": round(len(chunks) / wall, 2),
            "tokens_per_second": round(tokens / wall, 1),
            "excluded_from_timing": {
                "weight_check_seconds": round(weight_check_seconds, 1),
                "load_seconds": round(load_seconds, 1),
            },
            "peak_gpu_memory_gib": peak,
        },
        "spot_check": {"seed": SPOT_SEED, "chunks": SPOT_SIZE, "min_cosine_alone_vs_saved": round(lowest, 6)},
        "machine": device_facts(),
    }
    found = framing_words(json.dumps(record))
    try:
        if found:
            raise RunError(f"the run record holds framing words {found}: not written")
        write_once(record, run_record_path(key), RunError)
    except RunError:
        # vectors without their record would block every later run and prove nothing: remove them
        vector_path(key).unlink(missing_ok=True)
        raise
    return record
