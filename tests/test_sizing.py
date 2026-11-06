"""Tests for the sizing arithmetic: the size rule, and that the table rows agree with each other."""

# pytest: approx for float comparisons
import pytest

# the module under test
from navigator import sizing


def test_record_bytes_follows_the_published_rule():
    # ID + metadata + text + dims x 4 + sparse x 8
    assert sizing.record_bytes(768, text_bytes=2000, metadata_bytes=500, id_bytes=40) == 40 + 500 + 2000 + 768 * 4
    assert sizing.record_bytes(10, text_bytes=0, metadata_bytes=0, id_bytes=0, sparse_values=3) == 40 + 24


def test_fit_row_is_internally_consistent():
    row = sizing.fit_row(768, chunks=12_500)
    total = row.record_bytes * row.chunks
    assert row.storage_gb == pytest.approx(total / 1e9)
    assert row.storage_share_of_starter == pytest.approx(total / sizing.STARTER_STORAGE_BYTES)
    assert row.write_units_reingest == 2 * row.write_units_full_ingest
    assert row.write_share_of_month == pytest.approx(row.write_units_full_ingest / sizing.STARTER_MONTHLY_WRITE_UNITS)


def test_table_has_one_row_per_candidate_size():
    rows = sizing.fit_table()
    assert [r["dimensions"] for r in rows] == list(sizing.CANDIDATE_DIMENSIONS)
    # Bigger vectors cost more: storage grows with dimension.
    assert rows[0]["storage_gb"] < rows[1]["storage_gb"] < rows[2]["storage_gb"]


def test_measured_sizes_pass_through_to_every_row():
    rows = sizing.fit_table(chunks=100, text_bytes=1_000, metadata_bytes=200, id_bytes=32)
    assert [r["record_bytes"] for r in rows] == [32 + 200 + 1_000 + d * 4 for d in sizing.CANDIDATE_DIMENSIONS]
    assert rows != sizing.fit_table(chunks=100)  # the estimates are no longer used
