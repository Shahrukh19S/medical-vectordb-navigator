"""The measurement run: what one search costs and how long it takes, over the 85 main questions, once.

One warm-up search (not counted), then one measured pass. Each question goes through the SAME search path the local page
uses (`citations.cited_search`, both models resident), with the index handle wrapped in a `UsageMeter`, so every
Pinecone call's read units, bytes and seconds are written down as it happens. Nothing here changes how a search runs.

What a row holds, per question: its id (never its text), the page's own stage list in seconds (encode, dense, keyword,
fetch, load, fuse, rerank) and their sum (the whole-search time), the outer wall time as a cross-check, and the
meter's per-call numbers. What the record adds: median, 95th percentile (nearest rank, the same rule as the earlier
latency record) and the slowest of the pass, read units and returned data per search scaled to 1,000 searches against the
plan, the three cost lines, and a comparison with the first-stage times measured earlier.

Two files: `measure` writes a replaceable PREVIEW under results/scratch/; `measure --record` promotes exactly that
preview, unchanged, to the permanent write-once record (so what was read is what is recorded, with no second run).
"""

from __future__ import annotations

# datetime: the day the run was made; json: read the earlier records and the preview; time: the outer wall clock
import datetime
import json
import time

# dataclasses.asdict: a meter's Call as a plain dict; pathlib.Path / typing: types
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import navigator
from navigator.embeddings.build import device_facts, framing_words
from navigator.operations import plan_limits, usage_meter
from navigator.records import RecordError, write_once, write_record
from navigator.retrieval import citations

ROOT = navigator.PROJECT_ROOT
PREVIEW_FILE = "results/scratch/operations_cost_speed_preview.json"
RECORD_FILE = "results/operations_cost_speed.json"
LATENCY_RECORD = "results/retrieval_latency_main.json"  # the earlier first-stage timings, for the cross-check
ANSWER_RUN = "results/generation_main.json"  # the recorded answer run the answers line reads
SCHEMA = 1
FIRST_STAGE = ("dense", "keyword", "fetch")  # the stages the earlier latency record also timed


class MeasureError(RecordError):
    """The preview or the record cannot be written or promoted."""


# --- one search ---------------------------------------------------------------------------------------------------------


def measure_search(
    question: str,
    setup: str,
    meter: usage_meter.UsageMeter,
    encode: Callable[[str], Any],
    number: dict[str, int],
    load_reranker: Callable[[str], Any],
) -> dict:
    """One question through the real search path; returns its row (stage times, wall time, the meter's calls)."""
    mark = meter.mark()
    started = time.perf_counter()
    result = citations.cited_search(question, setup, meter, encode, number, load_reranker)
    wall = time.perf_counter() - started
    stage = {step.name: step.seconds for step in result.steps}
    calls = meter.since(mark)
    return {
        "stage_seconds": stage,
        "stage_passages": {step.name: step.passages for step in result.steps},
        "whole_search_seconds": sum(stage.values()),  # the page's own stage list, summed
        "wall_seconds": wall,  # measured around the whole call: a check that the stage list misses nothing
        "passages": len(result.passages),
        "usage": usage_meter.totals(calls),
        "calls": [asdict(call) for call in calls],
    }


def measure(questions: list[dict], search: Callable[[str], dict]) -> dict:
    """One warm-up search (not counted), then one measured pass in the key's order. `search` maps question text to a row."""
    warm = search(questions[0]["question"])
    rows = []
    for question in questions:
        row = search(question["question"])
        row["id"] = question["id"]  # the id only: the question's text never enters a record
        rows.append(row)
    return {
        "warm_up": {"id": questions[0]["id"], "whole_search_seconds": warm["whole_search_seconds"]},
        "rows": rows,
    }


# --- the numbers ---------------------------------------------------------------------------------------------------------


def percentiles(values: list[float]) -> dict:
    """Median, 95th percentile (nearest rank) and the slowest, with how many values they come from."""
    return {
        "p50": citations.percentile(values, 0.50),
        "p95": citations.percentile(values, 0.95),
        "slowest": max(values),
        "n": len(values),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(rows: list[dict], latency_record: dict | None, answer_run: dict) -> dict:
    """Everything the dashboard shows, computed from the rows: latency, per-search cost, the three lines, the cross-check."""
    stage_names = sorted({name for row in rows for name in row["stage_seconds"]})
    stages = {
        name: percentiles([row["stage_seconds"][name] for row in rows if name in row["stage_seconds"]])
        for name in stage_names
    }
    read_units = [row["usage"]["read_units"] for row in rows]
    bytes_returned = [row["usage"]["bytes_returned"] for row in rows]
    official = [
        plan_limits.official_page_search_read_units(plan_limits.NAMESPACE_GB, row["stage_passages"].get("fetch", 0))
        for row in rows
    ]
    unmetered = sum(row["usage"]["unmetered_calls"] for row in rows)
    unsized = sum(row["usage"]["unsized_calls"] for row in rows)
    per_search = {
        "read_units_counted_mean": _mean(read_units),
        "read_units_counted_max": max(read_units),
        "read_units_official_mean": _mean(official),
        "returned_bytes_mean": _mean(bytes_returned),
        "returned_bytes_max": max(bytes_returned),
        "pinecone_server_ms_mean": _mean([row["usage"]["server_ms"] for row in rows]),
        "fetched_records_mean": _mean([row["stage_passages"].get("fetch", 0) for row in rows]),
        "unmetered_calls": unmetered,  # calls whose response carried no usage: the counted figures are then a floor
        "unsized_calls": unsized,
        "estimated_sizes": sum(row["usage"]["bytes_estimated"] for row in rows),
    }
    lines = {
        "pinecone_counted": plan_limits.pinecone_line(
            plan_limits.STARTER, per_search["read_units_counted_mean"], per_search["returned_bytes_mean"]
        ),
        "pinecone_official": plan_limits.pinecone_line(
            plan_limits.STARTER, per_search["read_units_official_mean"], per_search["returned_bytes_mean"]
        ),
        "gpu": plan_limits.gpu_line(),
        "answers": plan_limits.answers_line(answer_run),
    }
    return {
        "whole_search_seconds": percentiles([row["whole_search_seconds"] for row in rows]),
        "wall_seconds": percentiles([row["wall_seconds"] for row in rows]),
        "stage_seconds": stages,
        "per_search": per_search,
        "lines": lines,
        "first_stage_cross_check": cross_check(stages, latency_record),
    }


def cross_check(stages: dict, latency_record: dict | None) -> dict | None:
    """The new first-stage numbers beside the earlier record's (median and 95th percentile, and the ratio of medians)."""
    if latency_record is None:
        return None
    earlier = latency_record["seconds"]
    return {
        name: {
            "now_median": stages[name]["p50"],
            "now_p95": stages[name]["p95"],
            "earlier_median": earlier[name]["median"],
            "earlier_p95": earlier[name]["p95"],
            "median_ratio": stages[name]["p50"] / earlier[name]["median"],
        }
        for name in FIRST_STAGE
        if name in stages and name in earlier
    }


# --- the record ---------------------------------------------------------------------------------------------------------


def build_record(run: dict, summary: dict, *, setup: str, machine: dict, index_before: int, index_after: int) -> dict:
    """The preview and the record: one document, no question text, the machine described without the card's name."""
    return {
        "what": "cost and speed of one search: the 85 main questions through the local page's search path, one warm-up then one measured pass",
        "schema": SCHEMA,
        "date": datetime.date.today().isoformat(),
        "setup": setup,
        "index": {"name": "the real index (read only)", "records_before": index_before, "records_after": index_after},
        "plan": {"name": plan_limits.STARTER.name, "verified": plan_limits.STARTER.verified},
        "machine": machine,
        "questions": len(run["rows"]),
        "warm_up": run["warm_up"],
        "summary": summary,
        "rows": run["rows"],
    }


def check_record(record: dict) -> None:
    """Refuse a record that holds a framing word anywhere: every writer of a record carries this check."""
    found = framing_words(json.dumps(record, ensure_ascii=False))
    if found:
        raise MeasureError(f"the record contains framing words {found}: it describes the project, not the measurement")


def write_preview(record: dict, root: Path = ROOT) -> Path:
    """Write the replaceable preview (a re-run replaces it) after the same checks the permanent record gets."""
    check_record(record)
    path = root / PREVIEW_FILE
    write_record(record, path, True, MeasureError)
    return path


def promote(root: Path = ROOT) -> Path:
    """Write the permanent record from the preview, unchanged. Refuses a missing or foreign preview and an existing record."""
    preview = root / PREVIEW_FILE
    if not preview.exists():
        raise MeasureError("no preview to promote: run `measure` first and read it")
    record = json.loads(preview.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or "summary" not in record or "rows" not in record:
        raise MeasureError("the preview is not a record of this kind: run `measure` again")
    check_record(record)
    path = root / RECORD_FILE
    write_once(record, path, MeasureError)
    return path


# --- the live run (needs the GPU, the models and the search key) ----------------------------------------------------------


def run_live(root: Path = ROOT) -> tuple[dict, Path]:
    """Load the page's engine, run the measurement over the 85 main questions, write the preview, return both."""
    from navigator.answer_key.key_loader import load_key  # the main key only: no gated key is opened
    from navigator.ui import app  # the page's own loader: resident models, the same search path

    engine = app.load_engine(hosted=False)
    meter = usage_meter.UsageMeter(engine.ix)
    resident = citations.Resident(engine.reranker)
    questions = [{"id": q["id"], "question": q["question"]} for q in load_key("main")]
    records_before = _record_count(engine.ix)

    def search(text: str) -> dict:
        return measure_search(text, engine.setup, meter, engine.encode, engine.number, lambda key: resident)

    run = measure(questions, search)
    records_after = _record_count(engine.ix)
    latency = root / LATENCY_RECORD
    summary = summarize(
        run["rows"],
        json.loads(latency.read_text(encoding="utf-8")) if latency.exists() else None,
        json.loads((root / ANSWER_RUN).read_text(encoding="utf-8")),
    )
    record = build_record(
        run, summary, setup=engine.setup, machine=device_facts(), index_before=records_before, index_after=records_after
    )
    return record, write_preview(record, root)


def _record_count(ix: Any) -> int:
    """How many records the real index holds (read only): a before-and-after check that the run wrote nothing."""
    stats = ix.describe_index_stats()
    return int(stats.total_vector_count)
