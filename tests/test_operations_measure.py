"""Tests for navigator/operations/measure.py: one search's row, the warm-up rule, the percentiles, the summary, the record.

Offline: the search runs through the project's REAL `cited_search` against a fake index (the one the filter checks use)
wrapped in the real `UsageMeter`; no model, no Pinecone, no GPU. The live run itself (models + real index) is the
self-QA of the step, recorded in the project's notes.
"""

# json: read back the written files; types.SimpleNamespace: a stand-in for a Pinecone stats reply
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_retrieval_filter_checks import FakeReranker, FilteringIndex

from navigator.operations import __main__ as cli
from navigator.operations import measure as ms
from navigator.operations import plan_limits as pl
from navigator.operations import usage_meter as um

PIECE_A, PIECE_B = "Crea", "tor"  # a framing word built from pieces so this file holds none


def real_search_row(question="a question"):
    meter = um.UsageMeter(FilteringIndex())
    return ms.measure_search(
        question, "hybrid+medcpt-cross", meter, lambda text: np.zeros(4), {"question": 0}, lambda key: FakeReranker()
    )


def synthetic_row(read_units=8, bytes_returned=100_000, fetched=45, unmetered=0, whole=4.0):
    return {
        "id": "s001",
        "stage_seconds": {
            "encode": 0.1,
            "dense": 0.2,
            "keyword": 0.2,
            "fetch": 0.3,
            "rerank:medcpt-cross": whole - 0.8,
        },
        "stage_passages": {"fetch": fetched},
        "whole_search_seconds": whole,
        "wall_seconds": whole + 0.05,
        "usage": {
            "read_units": read_units,
            "bytes_returned": bytes_returned,
            "server_ms": 270,
            "unmetered_calls": unmetered,
            "unsized_calls": 0,
            "bytes_estimated": 0,
        },
    }


EARLIER = {"seconds": {name: {"median": 0.2, "p95": 0.3} for name in ("dense", "keyword", "fetch")}}
ANSWERS = {
    "model": "m",
    "summary": {"answered": 4, "cost_usd": {"median": 0.002, "p95": 0.003, "total": 0.008, "unpriced_answers": 0}},
}


# --- one search through the real search path --------------------------------------------------------------------------------


def test_a_search_row_holds_the_pages_stage_list_its_sum_a_wall_time_and_the_meters_calls():
    row = real_search_row()
    assert {"encode", "dense", "keyword", "fetch"} <= set(row["stage_seconds"])
    assert row["whole_search_seconds"] == pytest.approx(sum(row["stage_seconds"].values()))
    assert row["wall_seconds"] >= 0 and row["passages"] == 5
    assert [call["kind"] for call in row["calls"]] == ["search", "search", "fetch"]
    assert row["usage"]["calls"] == 3 and row["stage_passages"]["fetch"] > 0


def test_a_fake_index_without_usage_is_counted_as_unmetered_never_as_zero_cost():
    usage = real_search_row()["usage"]
    assert usage["unmetered_calls"] == 3 and usage["unsized_calls"] == 3


# --- the pass: one warm-up that is not counted --------------------------------------------------------------------------------


def test_the_warm_up_runs_once_first_and_is_not_one_of_the_rows():
    asked = []

    def search(text):
        asked.append(text)
        return {"whole_search_seconds": float(len(asked))}

    questions = [{"id": f"s{i}", "question": f"text {i}"} for i in range(3)]
    run = ms.measure(questions, search)
    assert asked == ["text 0", "text 0", "text 1", "text 2"]  # the first question once more as the warm-up
    assert [row["id"] for row in run["rows"]] == ["s0", "s1", "s2"]
    assert run["warm_up"] == {"id": "s0", "whole_search_seconds": 1.0}
    assert run["rows"][0]["whole_search_seconds"] == 2.0  # the counted pass starts after the warm-up


def test_the_question_text_never_enters_the_run():
    run = ms.measure([{"id": "s0", "question": "secret question words"}], lambda text: {"whole_search_seconds": 1.0})
    assert "secret question words" not in json.dumps(run)


# --- percentiles ----------------------------------------------------------------------------------------------------------


def test_the_percentiles_use_the_nearest_rank_rule_over_85_values():
    values = list(range(85, 0, -1))  # unsorted on purpose
    assert ms.percentiles([float(v) for v in values]) == {"p50": 43.0, "p95": 81.0, "slowest": 85.0, "n": 85}


def test_a_single_value_is_its_own_percentiles():
    assert ms.percentiles([2.5]) == {"p50": 2.5, "p95": 2.5, "slowest": 2.5, "n": 1}


# --- the summary -----------------------------------------------------------------------------------------------------------


def test_the_summary_turns_rows_into_latency_cost_per_search_and_the_three_lines():
    rows = [synthetic_row(whole=4.0), synthetic_row(whole=6.0, read_units=10, bytes_returned=120_000, fetched=50)]
    summary = ms.summarize(rows, EARLIER, ANSWERS)
    assert summary["whole_search_seconds"]["slowest"] == 6.0 and summary["whole_search_seconds"]["n"] == 2
    per = summary["per_search"]
    assert per["read_units_counted_mean"] == 9 and per["returned_bytes_mean"] == 110_000
    assert per["read_units_official_mean"] == pytest.approx((5.5 + 5.5) / 2)  # 0.25 + 0.25 + 5 for both fetch sizes
    assert per["fetched_records_mean"] == 47.5
    line = summary["lines"]["pinecone_counted"]
    assert line["searches_per_month"] == 9090 and line["binding_limit"] == "returned data"
    assert summary["lines"]["answers"]["usd_per_1000_median"] == pytest.approx(2.0)
    assert summary["lines"]["gpu"]["searches_per_visitor_per_day"]["anonymous"] == 136


def test_calls_without_usage_are_carried_into_the_summary_as_a_floor_warning():
    summary = ms.summarize([synthetic_row(unmetered=3)], EARLIER, ANSWERS)
    assert summary["per_search"]["unmetered_calls"] == 3


def test_every_stage_gets_its_own_percentiles():
    summary = ms.summarize([synthetic_row(), synthetic_row(whole=5.0)], EARLIER, ANSWERS)
    assert set(summary["stage_seconds"]) == {"encode", "dense", "keyword", "fetch", "rerank:medcpt-cross"}
    assert summary["stage_seconds"]["encode"]["n"] == 2


def test_the_cross_check_compares_the_first_stage_with_the_earlier_record():
    check = ms.summarize([synthetic_row()], EARLIER, ANSWERS)["first_stage_cross_check"]
    assert set(check) == {"dense", "keyword", "fetch"}
    assert check["dense"] == {
        "now_median": 0.2,
        "now_p95": 0.2,
        "earlier_median": 0.2,
        "earlier_p95": 0.3,
        "median_ratio": 1.0,
    }


def test_without_an_earlier_record_the_cross_check_is_absent_not_invented():
    assert ms.summarize([synthetic_row()], None, ANSWERS)["first_stage_cross_check"] is None


# --- the record, the preview and the promotion ----------------------------------------------------------------------------


def a_record(**extra):
    run = {"warm_up": {"id": "s001", "whole_search_seconds": 5.0}, "rows": [synthetic_row()]}
    summary = ms.summarize(run["rows"], EARLIER, ANSWERS)
    record = ms.build_record(
        run, summary, setup="hybrid+medcpt-cross", machine={"device": "cuda"}, index_before=12364, index_after=12364
    )
    record.update(extra)
    return record


def test_the_record_holds_the_ids_the_machine_and_the_before_and_after_counts_but_no_question_text():
    record = a_record()
    assert record["schema"] == ms.SCHEMA and record["questions"] == 1 and record["machine"] == {"device": "cuda"}
    assert record["index"]["records_before"] == record["index"]["records_after"] == 12364
    assert "question" not in json.dumps(record["rows"])  # rows carry an id and numbers only


def test_a_record_that_holds_a_framing_word_is_refused_by_the_preview_and_the_promotion(tmp_path):
    word = PIECE_A + PIECE_B
    bad = a_record(note=f"checked by the {word}")
    with pytest.raises(ms.MeasureError, match="framing words"):
        ms.write_preview(bad, tmp_path)
    (tmp_path / ms.PREVIEW_FILE).parent.mkdir(parents=True)
    (tmp_path / ms.PREVIEW_FILE).write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ms.MeasureError, match="framing words"):
        ms.promote(tmp_path)


def test_a_preview_can_be_replaced_by_a_rerun(tmp_path):
    ms.write_preview(a_record(), tmp_path)
    ms.write_preview(a_record(date="2000-01-01"), tmp_path)
    assert json.loads((tmp_path / ms.PREVIEW_FILE).read_text(encoding="utf-8"))["date"] == "2000-01-01"


def test_the_promotion_writes_the_preview_unchanged_and_exactly_once(tmp_path):
    preview = ms.write_preview(a_record(), tmp_path)
    path = ms.promote(tmp_path)
    assert path == tmp_path / ms.RECORD_FILE
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(preview.read_text(encoding="utf-8"))
    with pytest.raises(ms.MeasureError, match="written once"):
        ms.promote(tmp_path)


def test_the_promotion_refuses_a_missing_preview(tmp_path):
    with pytest.raises(ms.MeasureError, match="no preview"):
        ms.promote(tmp_path)


def test_the_promotion_refuses_a_preview_that_is_not_this_kind_of_record(tmp_path):
    ms.write_preview(a_record(schema=99), tmp_path)
    with pytest.raises(ms.MeasureError, match="not a record of this kind"):
        ms.promote(tmp_path)


def test_the_promotion_refuses_a_preview_that_leaks_a_key(tmp_path):
    ms.write_preview(a_record(), tmp_path)
    path = tmp_path / ms.PREVIEW_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    record["note"] = "pcsk_" + "abc"  # built from pieces: the leak scan's own pattern, planted
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ms.MeasureError):
        ms.promote(tmp_path)
    assert not (tmp_path / ms.RECORD_FILE).exists()


def test_the_record_count_is_read_from_the_index_stats():
    ix = SimpleNamespace(describe_index_stats=lambda: SimpleNamespace(total_vector_count=12364))
    assert ms._record_count(ix) == 12364


# --- the command line ------------------------------------------------------------------------------------------------------


def test_record_promotes_and_never_starts_a_run(monkeypatch, capsys):
    monkeypatch.setattr(ms, "promote", lambda: ms.ROOT / ms.RECORD_FILE)
    monkeypatch.setattr(ms, "run_live", lambda: (_ for _ in ()).throw(AssertionError("must not run")))
    assert cli.main(["measure", "--record"]) == 0
    assert "written once: results/operations_cost_speed.json" in capsys.readouterr().out


def test_measure_runs_prints_the_numbers_and_points_to_the_preview(monkeypatch, capsys):
    summary = ms.summarize([synthetic_row(), synthetic_row(whole=5.0)], EARLIER, ANSWERS)
    monkeypatch.setattr(ms, "run_live", lambda: ({"summary": summary}, ms.ROOT / ms.PREVIEW_FILE))
    assert cli.main(["measure"]) == 0
    out = capsys.readouterr().out
    assert "whole search over 2 questions" in out and "searches a month fit" in out
    assert "preview written: results/scratch/operations_cost_speed_preview.json" in out and "--record" in out


def test_the_run_warns_when_the_counted_figures_are_only_a_floor(monkeypatch, capsys):
    summary = ms.summarize([synthetic_row(unmetered=2)], EARLIER, ANSWERS)
    monkeypatch.setattr(ms, "run_live", lambda: ({"summary": summary}, ms.ROOT / ms.PREVIEW_FILE))
    cli.main(["measure"])
    assert "WARNING: 2 calls reported no usage" in capsys.readouterr().out


def test_the_namespace_size_is_the_consoles_and_costs_a_search_the_minimum():
    assert pl.NAMESPACE_GB == 0.17 and pl.official_query_read_units(pl.NAMESPACE_GB) == 0.25
