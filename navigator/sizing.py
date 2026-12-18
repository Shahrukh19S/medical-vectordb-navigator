"""Pinecone sizing arithmetic: how much storage and how many write units a corpus will cost.

Why this lives in code and not in a document: a number that decides a plan (does the corpus fit the
free plan's 2 GB? how much of the monthly write allowance does one ingest use?) must be reproducible
from its inputs. Each input below is named and commented with where it comes from, so when the real
corpus is measured (chunk count, text size per chunk) the table is re-run, not re-typed.

Pinecone's cost rules used here (from its "understanding cost" docs, recorded in the private facts file):
- record size = ID bytes + metadata bytes + text field bytes + dimensions x 4 bytes + sparse values x 8 bytes
- one write unit (WU) per KB written; overwriting a record also charges for the old record
- the free Starter plan: 2 GB storage per organization, 2,000,000 write units a month
"""

# dataclasses: small typed records for one row of the fit table (readable, comparable in tests)
from dataclasses import asdict, dataclass

# --- Plan limits (Pinecone Starter, verified 2026-11-02 at the official pricing and limits pages) ---
STARTER_STORAGE_BYTES = 2_000_000_000  # 2 GB, decimal (Pinecone bills storage in decimal GB)
STARTER_MONTHLY_WRITE_UNITS = 2_000_000

# --- Corpus assumptions (the pre-build estimates behind the smoke record's table; the measured sizes are passed in
# by navigator/chunks/build.py, so these defaults are kept as they are) ---
# About 12,500 chunks: 500 articles x about 25 chunks each (an estimate from the source dataset's size).
DEFAULT_CHUNKS = 12_500
# Text stored per chunk: about 448 tokens of header plus body, at roughly 4 to 5 characters per token.
DEFAULT_TEXT_BYTES = 2_000
# Filterable metadata per chunk: IDs, journal, year, publication type, licence, citation fields.
DEFAULT_METADATA_BYTES = 500
# A content-hash chunk ID (32 hex characters) plus a short prefix.
DEFAULT_ID_BYTES = 40
# Dense vector sizes of the embedding candidates (384, 768, 1024 numbers per vector).
CANDIDATE_DIMENSIONS = (384, 768, 1024)

BYTES_PER_FLOAT = 4  # dense values are stored as 32-bit floats
BYTES_PER_SPARSE_VALUE = 8  # each non-zero sparse entry: a 4-byte index plus a 4-byte value
BYTES_PER_KB = 1_000  # write units are counted per decimal KB


@dataclass(frozen=True)
class FitRow:
    """One row of the fit table: a corpus at one vector size, and what it costs on Starter."""

    dimensions: int
    chunks: int
    record_bytes: int
    storage_gb: float
    storage_share_of_starter: float  # 0.0 to 1.0
    write_units_full_ingest: int
    write_units_reingest: int  # same IDs written again: the new record plus the overwritten old one
    write_share_of_month: float  # one full ingest as a share of the monthly allowance


def record_bytes(
    dimensions: int,
    text_bytes: int = DEFAULT_TEXT_BYTES,
    metadata_bytes: int = DEFAULT_METADATA_BYTES,
    id_bytes: int = DEFAULT_ID_BYTES,
    sparse_values: int = 0,
) -> int:
    """Return the stored size of one record, using Pinecone's published size rule."""
    return (
        id_bytes + metadata_bytes + text_bytes + dimensions * BYTES_PER_FLOAT + sparse_values * BYTES_PER_SPARSE_VALUE
    )


def fit_row(dimensions: int, chunks: int = DEFAULT_CHUNKS, **record_kwargs: int) -> FitRow:
    """Compute storage and write-unit cost for `chunks` records at `dimensions`.

    Write units are estimated as total KB written. Pinecone also charges a minimum of 5 write units
    per request, which only matters for tiny requests; ingest batches are large, so it is ignored here.
    """
    size = record_bytes(dimensions, **record_kwargs)
    total_bytes = size * chunks
    write_units = round(total_bytes / BYTES_PER_KB)
    return FitRow(
        dimensions=dimensions,
        chunks=chunks,
        record_bytes=size,
        storage_gb=total_bytes / 1_000_000_000,
        storage_share_of_starter=total_bytes / STARTER_STORAGE_BYTES,
        write_units_full_ingest=write_units,
        write_units_reingest=2 * write_units,
        write_share_of_month=write_units / STARTER_MONTHLY_WRITE_UNITS,
    )


def fit_table(
    chunks: int = DEFAULT_CHUNKS, dimensions: tuple[int, ...] = CANDIDATE_DIMENSIONS, **record_kwargs: int
) -> list[dict]:
    """Return the fit table as plain dicts (ready for a JSON run record), one row per vector size.

    `record_kwargs` (text_bytes, metadata_bytes, id_bytes, sparse_values) pass through to every row, so the
    table can be re-run with the measured sizes of the real corpus instead of the estimates above.
    """
    return [asdict(fit_row(d, chunks, **record_kwargs)) for d in dimensions]


if __name__ == "__main__":
    # `uv run python -m navigator.sizing` prints the table for the default (estimated) corpus.
    for row in fit_table():
        print(
            f"{row['dimensions']:>5} dims: {row['record_bytes']:>5} B/record, "
            f"{row['storage_gb']:.3f} GB ({row['storage_share_of_starter']:.1%} of Starter), "
            f"{row['write_units_full_ingest']:,} WU per ingest ({row['write_share_of_month']:.1%} of a month), "
            f"{row['write_units_reingest']:,} WU per re-ingest"
        )
