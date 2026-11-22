"""Tests for navigator/operations/plan_limits.py: the allowances, the official read-unit rules and the capacity arithmetic.

Offline. One test reads the real, committed answer-run record (results/generation_main.json) to check the answers line.
The constants are pinned here on purpose: changing an allowance means changing this test, which makes it a visible edit.
"""

# json: the real committed answer-run record; re: the dated-constant format check
import json
import re

import pytest

import navigator
from navigator.operations import plan_limits as pl

ANSWER_RUN = navigator.PROJECT_ROOT / "results" / "generation_main.json"


# --- the constants -----------------------------------------------------------------------------------------------------


def test_the_starter_and_builder_allowances_are_the_ones_read_at_the_official_pages():
    assert (pl.STARTER.read_units_per_month, pl.STARTER.write_units_per_month) == (1_000_000, 2_000_000)
    assert pl.STARTER.returned_bytes_per_month == 1_000_000_000 and pl.STARTER.price_usd_per_month == 0
    assert (pl.BUILDER.read_units_per_month, pl.BUILDER.write_units_per_month) == (2_000_000, 5_000_000)
    assert pl.BUILDER.returned_bytes_per_month == 10_000_000_000 and pl.BUILDER.price_usd_per_month == 20


def test_the_zerogpu_visitor_quotas_are_two_five_and_forty_minutes():
    assert pl.ZEROGPU_QUOTA_SECONDS == {"anonymous": 120, "free_account": 300, "pro": 2400}


def test_every_figure_carries_the_day_it_was_read_and_where_it_came_from():
    for plan in (pl.STARTER, pl.BUILDER):
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", plan.verified) and plan.source
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", pl.ZEROGPU_VERIFIED)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", pl.HOSTED_TRIAL.date) and pl.HOSTED_TRIAL.source
    assert pl.HOSTED_TRIAL.searches == 5


# --- the official read-unit rules ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("gigabytes", "expected"), [(0.0, 0.25), (0.17, 0.25), (0.25, 0.25), (0.5, 0.5), (3.0, 3.0)])
def test_a_search_costs_one_unit_per_gigabyte_of_namespace_never_less_than_a_quarter(gigabytes, expected):
    assert pl.official_query_read_units(gigabytes) == expected


@pytest.mark.parametrize(("records", "units"), [(0, 1), (1, 1), (10, 1), (11, 2), (45, 5), (50, 5), (51, 6), (107, 11)])
def test_a_fetch_costs_one_unit_per_ten_records_rounded_up_and_at_least_one(records, units):
    """50 records = 5 and 107 records = 11 are the official page's own worked examples."""
    assert pl.official_fetch_read_units(records) == units


def test_one_page_search_is_two_searches_and_one_fetch():
    assert pl.official_page_search_read_units(0.17, 45) == 5.5  # 0.25 + 0.25 + 5


def test_negative_sizes_are_refused():
    with pytest.raises(ValueError):
        pl.official_query_read_units(-1)
    with pytest.raises(ValueError):
        pl.official_fetch_read_units(-1)


# --- how many searches fit -----------------------------------------------------------------------------------------------


def test_searches_that_fit_rounds_down_to_whole_searches():
    assert pl.searches_that_fit(1_000_000, 5.5) == 181_818
    assert pl.searches_that_fit(1_000_000_000, 92_129) == 10_854


def test_a_search_that_uses_nothing_has_no_capacity_figure_not_an_infinite_one():
    for bad in (0, -1):
        with pytest.raises(ValueError):
            pl.searches_that_fit(1000, bad)


def test_share_of_the_month_is_a_percentage_of_the_allowance():
    assert pl.share_of_allowance_percent(92_129_000, 1_000_000_000) == pytest.approx(9.2129)
    with pytest.raises(ValueError):
        pl.share_of_allowance_percent(1, 0)


# --- the three lines -------------------------------------------------------------------------------------------------------


def test_line_one_says_returned_data_binds_first_at_about_eleven_thousand_searches():
    line = pl.pinecone_line(pl.STARTER, read_units_per_search=5.5, bytes_per_search=92_129)
    assert line["binding_limit"] == "returned data" and line["searches_per_month"] == 10_854
    assert line["searches_per_month_by_read_units"] == 181_818
    assert line["read_units_per_1000"] == 5500 and line["read_units_share_percent"] == pytest.approx(0.55)
    assert line["returned_data_share_percent"] == pytest.approx(9.2129)


def test_line_one_flips_to_read_units_when_a_search_reads_a_lot_and_returns_little():
    line = pl.pinecone_line(pl.STARTER, read_units_per_search=50_000, bytes_per_search=100)
    assert line["binding_limit"] == "read units" and line["searches_per_month"] == 20


def test_line_one_on_the_paid_plan_has_ten_times_the_returned_data():
    starter = pl.pinecone_line(pl.STARTER, 5.5, 92_129)["searches_per_month_by_returned_data"]
    builder = pl.pinecone_line(pl.BUILDER, 5.5, 92_129)["searches_per_month_by_returned_data"]
    assert builder == pytest.approx(10 * starter, abs=10)


def test_line_two_turns_card_seconds_into_searches_per_visitor_per_day():
    line = pl.gpu_line()
    assert line["gpu_seconds_per_1000"] == pytest.approx(880.0)
    assert line["searches_per_visitor_per_day"] == {"anonymous": 136, "free_account": 340, "pro": 2727}
    assert line["searches_per_visitor_per_day_worst"] == {"anonymous": 109, "free_account": 272, "pro": 2181}


def test_line_three_reads_the_real_committed_answer_run():
    record = json.loads(ANSWER_RUN.read_text(encoding="utf-8"))
    line = pl.answers_line(record)
    assert line["answers"] == 20 and line["model"] == record["model"]
    assert line["usd_per_1000_median"] == pytest.approx(record["summary"]["cost_usd"]["median"] * 1000)
    assert 1.0 < line["usd_per_1000_median"] < 3.0 and line["usd_per_1000_p95"] >= line["usd_per_1000_median"]


def fake_run(unpriced):
    return {
        "model": "m",
        "summary": {
            "answered": 4,
            "cost_usd": {"median": 0.002, "p95": 0.003, "total": 0.008, "unpriced_answers": unpriced},
        },
    }


def test_line_three_refuses_when_any_answer_had_no_price():
    assert pl.answers_line(fake_run(0))["usd_per_1000_median"] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="no price"):
        pl.answers_line(fake_run(1))


def test_line_three_does_not_invent_a_figure_for_a_record_without_costs():
    with pytest.raises(KeyError):
        pl.answers_line({"model": "m", "summary": {"answered": 1}})


# --- the hosted trial's split (feeds the tab's where-the-time-goes pair) -------------------------------------------------------


def test_the_hosted_trial_carries_its_stage_medians_and_the_wait_per_gpu_call():
    trial = pl.HOSTED_TRIAL
    assert set(trial.stage_wall_seconds_median) == {"encode", "dense", "keyword", "fetch", "rerank"}
    assert set(trial.card_wait_seconds_median) == {"encode", "rerank"}
    assert (
        trial.card_wait_seconds_median["encode"] < trial.stage_wall_seconds_median["encode"]
    )  # a wait is part of the wall time


def test_the_hosted_split_separates_card_work_waiting_and_pinecone_and_nearly_adds_up():
    split = pl.hosted_split()
    assert split["card_work"] == 0.88 and split["card_wait"] == pytest.approx(1.39 + 1.44)
    assert split["pinecone"] == pytest.approx(0.15 + 0.10 + 0.19)
    assert split["whole"] == 4.14 and abs(split["unexplained"]) < 0.1


def test_the_namespace_size_is_the_consoles_and_costs_a_search_the_minimum_here_too():
    assert pl.official_query_read_units(pl.NAMESPACE_GB) == pl.QUERY_MIN_READ_UNITS
