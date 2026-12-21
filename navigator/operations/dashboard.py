"""The "Cost and speed" tab, as plain text: functions that turn the measurement record into the sections the tab shows.

No Gradio here and no calls to anything: every function takes the record (a dict read from results/) and returns Markdown,
so a test can check each number. The page (navigator/ui/app.py) only places these strings in a tab. The tab is read-only
and exists on the local page only; the hosted page never imports this module (the Space bundle excludes the package).

What the tab says, in order: what "cost" means on a free plan; the terms used; the three cost lines, each against its own
limit; how long a search takes, whole and by stage; where the time goes locally compared with the hosted trial; the metrics
a vector database should be watched on, where each can be seen on this plan and what the console showed; and what was
measured and what is inferred. Every date is wrapped as a styled label (see `label_dates`).
"""

from __future__ import annotations

# json: read the record; re: find the dates to label; pathlib.Path: where the record lives
import json
import re
from pathlib import Path

import navigator
from navigator.operations import plan_limits
from navigator.operations.measure import RECORD_FILE, SCHEMA

TAB_LABEL = "Cost and speed"
ROOT = navigator.PROJECT_ROOT
DATE_CLASS = "date-label"  # styled by the page's stylesheet (a green label)
CONSOLE_SHOT_DATE = "2026-11-22"  # when the console graphs read below were looked at

# What the page's stage names mean, in plain words (a stage name ending in a reranker's key is matched by its prefix).
STAGE_LABELS = (
    ("rerank", "Rerank the candidates (GPU work)"),
    ("fetch", "Fetch the passages (Pinecone)"),
    ("dense", "Meaning search (Pinecone)"),
    ("keyword", "Keyword search (Pinecone)"),
    ("encode", "Encode the question (GPU work)"),
    ("load", "Load the reranker (includes its warm-up)"),
    ("fuse", "Merge the two result lists"),
)


def load_latest(root: Path = ROOT) -> dict | None:
    """The measurement record, or None when no measurement has been made yet. A record of another kind is refused."""
    path = root / RECORD_FILE
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or "summary" not in record:
        raise ValueError(f"{path.name} is not a cost-and-speed record this page can read")
    return record


def label_dates(text: str) -> str:
    """Wrap every YYYY-MM-DD in a span the stylesheet turns into a green label (inline, so no line has to start with one)."""
    return re.sub(r"\d{4}-\d{2}-\d{2}", lambda m: f'<span class="{DATE_CLASS}">{m.group(0)}</span>', text)


def _number(value: float) -> str:
    """A whole number with thousands separators."""
    return f"{round(value):,}"


def _millions(value: float) -> str:
    """1,000,000 -> 1M."""
    return f"{value / 1e6:g}M"


def _seconds(value: float) -> str:
    return f"{value:.2f} s"


def _percent(value: float) -> str:
    return f"{value:.1f}%" if value >= 0.1 else f"{value:.2f}%"


def _stage_label(name: str) -> str:
    for prefix, label in STAGE_LABELS:
        if name.startswith(prefix):
            return label
    return name


def _stage_median(stages: dict, prefix: str) -> float:
    """The median of one kind of stage (a reranker's stage names carry its key after the prefix); 0 when it did not run."""
    return sum(stats["p50"] for name, stats in stages.items() if name.startswith(prefix))


def _row(*cells: str) -> str:
    """One Markdown table row from its cells."""
    return "| " + " | ".join(cells) + " |"


def empty_section() -> str:
    """What the tab says before any measurement exists."""
    return (
        "No measurement yet. Run `python -m navigator.operations measure`, read the preview it writes, then "
        "`python -m navigator.operations measure --record`; this tab reads the record."
    )


def intro_section(record: dict) -> str:
    memory = record["machine"].get("gpu_memory_gib")
    gpu = f", using an older-generation {memory:g} GiB GPU" if memory else ""
    return (
        f"Measured with {record['questions']} searches (one warm-up, then one measured pass) through this page's own "
        f"search path, on {record['date']}{gpu}. On a free plan (Hugging Face or Pinecone) nothing is billed: a plan "
        "that limits you blocks you at the limit. So here, cost means how much of each monthly allowance a search or "
        "Space uses."
    )


def terms_section(record: dict) -> str:
    """The terms the rest of the tab uses: the hosted Space, the GPU, the Pinecone index and how they connect."""
    records = _number(record["index"]["records_before"])
    rows = [
        _row("Term", "What it means here"),
        "|---|---|",
        _row(
            "Hosted HF Space",
            "This search page running on Hugging Face Spaces: built with the Gradio SDK, on ZeroGPU Space hardware "
            "(a shared GPU lent for each GPU call, free).",
        ),
        _row(
            "GPU",
            "The graphics processor that runs the two models (encode the question, rerank the candidates). On this "
            "machine it is an older-generation GPU; on the Space it is a ZeroGPU slice.",
        ),
        _row(
            "Pinecone index",
            f"{records} records in 1 namespace (`articles`) on Pinecone's Free Starter plan. Each record holds a "
            "meaning vector (bge-m3, 1,024 numbers), a keyword (BM25) sparse vector and the passage text.",
        ),
        _row(
            "How they connect",
            "The Hosted HF Space is connected to this same Pinecone index, so that everyone can use the search.",
        ),
        _row(
            "Read unit",
            "Pinecone's measure of the work a search or fetch does; the free plan allows 1M a month.",
        ),
        _row(
            "Median and 95th percentile",
            "Half of the searches were faster than the median; 95 in 100 were faster than the 95th percentile.",
        ),
    ]
    return "#### Terms used\n\n" + "\n".join(rows)


def cost_section(record: dict) -> str:
    """The three cost lines, each against its own limit, and the paid-plan note."""
    lines = record["summary"]["lines"]
    counted, gpu, answers = lines["pinecone_counted"], lines["gpu"], lines["answers"]
    per_search = record["summary"]["per_search"]
    paid = plan_limits.pinecone_line(
        plan_limits.BUILDER, per_search["read_units_counted_mean"], per_search["returned_bytes_mean"]
    )
    visitors = gpu["searches_per_visitor_per_day"]
    rows = [
        _row("Line", "Per 1,000 searches", "Share of the month's allowance", "Searches that fit"),
        "|---|---|---|---|",
        _row(
            "Pinecone read units (counted by the SDK)",
            _number(counted["read_units_per_1000"]),
            f"{_percent(counted['read_units_share_percent'])} of {_millions(plan_limits.STARTER.read_units_per_month)}",
            f"{_number(counted['searches_per_month_by_read_units'])} a month",
        ),
        _row(
            "Pinecone data returned",
            f"{counted['returned_bytes_per_1000'] / 1e6:.1f} MB",
            f"{_percent(counted['returned_data_share_percent'])} of 1 GB",
            f"{_number(counted['searches_per_month_by_returned_data'])} a month",
        ),
        _row(
            "Hosted GPU time (from the HF Space)",
            f"{_number(gpu['gpu_seconds_per_1000'])} s of GPU time",
            "a visitor's daily quota: 2, 5 or 40 minutes",
            f"a day per visitor: {visitors['anonymous']} anonymous, {visitors['free_account']} with a free HF account, "
            f"{_number(visitors['pro'])} PRO",
        ),
        _row(
            f"Written answers (by {answers['model']}, GCP)",
            f"${answers['usd_per_1000_median']:.2f} per 1,000 answers (95th percentile ${answers['usd_per_1000_p95']:.2f})",
            "the model's price list",
            "-",
        ),
    ]
    return (
        "#### What 1,000 searches cost\n\n" + "\n".join(rows) + "\n\n"
        f"The limit that binds first is **{counted['binding_limit']}**: the Pinecone free plan fits about "
        f"{_number(counted['searches_per_month'])} searches a month. By the official read-unit rule a search uses "
        f"{per_search['read_units_official_mean']:.2f} read units (the SDK's whole numbers give "
        f"{per_search['read_units_counted_mean']:.2f}; a search call costs the minimum of 0.25 at this index size "
        f"and a fetch 1 per 10 passages). On the paid Builder plan ({plan_limits.BUILDER.price_usd_per_month:g} dollars a "
        f"month flat, figures read {plan_limits.BUILDER.verified}) about {_number(paid['searches_per_month'])} searches "
        "a month would fit. The allowances were read at the official pages/console on "
        f"{plan_limits.STARTER.verified}; the hosted GPU line comes from {gpu['from']}."
    )


def speed_section(record: dict) -> str:
    """How long a search takes: whole, and by stage."""
    summary = record["summary"]
    whole = summary["whole_search_seconds"]
    stages = summary["stage_seconds"]
    ordered = sorted(stages.items(), key=lambda item: item[1]["p50"], reverse=True)
    rows = [
        "| Stage | Median | 95th percentile | Share of the median search |",
        "|---|---|---|---|",
    ]
    for name, stats in ordered:
        share = 100 * stats["p50"] / whole["p50"]
        rows.append(
            f"| {_stage_label(name)} | {_seconds(stats['p50'])} | {_seconds(stats['p95'])} | {_percent(share)} |"
        )
    slow_calls = sum(
        1
        for row in record["rows"]
        if row["stage_seconds"].get("dense", 0) > 1 or row["stage_seconds"].get("fetch", 0) > 1
    )
    server_ms = summary["per_search"]["pinecone_server_ms_mean"]
    return (
        "#### How long a search takes\n\n"
        f"Over {whole['n']} searches: median **{_seconds(whole['p50'])}**, 95th percentile **{_seconds(whole['p95'])}**, "
        f"slowest {_seconds(whole['slowest'])} (the slowest of {whole['n']}: too few searches for a true 99th percentile).\n\n"
        + "\n".join(rows)
        + "\n\n"
        "Each stage's median comes from a different search, so the shares do not add up exactly. "
        f"The slow end of this run looks like network time, not the database (inferred): Pinecone's own time was "
        f"{server_ms:.0f} ms a search on average, while {slow_calls} of the {whole['n']} searches had a Pinecone stage "
        "that took over a second."
    )


def time_split_section(record: dict, trial: plan_limits.HostedTrial = plan_limits.HOSTED_TRIAL) -> str:
    """Where the time goes: this machine's measured run beside the hosted trial."""
    summary = record["summary"]
    stages = summary["stage_seconds"]
    local_work = _stage_median(stages, "encode") + _stage_median(stages, "rerank")
    local_pinecone = _stage_median(stages, "dense") + _stage_median(stages, "keyword") + _stage_median(stages, "fetch")
    local_other = _stage_median(stages, "load") + _stage_median(stages, "fuse")
    hosted = plan_limits.hosted_split(trial)
    memory = record["machine"].get("gpu_memory_gib")
    local_note = f" (on a {memory:g} GiB, older GPU)" if memory else ""
    rows = [
        "| Median search | This machine | The Hosted HF Space |",
        "|---|---|---|",
        f"| Whole search | {_seconds(summary['whole_search_seconds']['p50'])} | {_seconds(hosted['whole'])} |",
        f"| GPU work (encode and rerank) | {_seconds(local_work)}{local_note} | {_seconds(hosted['card_work'])} (on ZeroGPU, free) |",
        f"| Waiting to be given a GPU | none: the GPU is local | {_seconds(hosted['card_wait'])} |",
        f"| Pinecone calls (meaning, keyword, fetch) | {_seconds(local_pinecone)} | {_seconds(hosted['pinecone'])} |",
        f"| Loading and merging | {_seconds(local_other)} | about 0 s |",
    ]
    return (
        "#### Where the time goes\n\n" + "\n".join(rows) + "\n\n"
        "On this machine the reranking model's own compute is most of the search. On the Hosted HF Space the GPU does "
        "the same work in a fraction of the time, but each of the two GPU calls (encode and rerank) waits about "
        f"{trial.card_wait_seconds_median['encode']:.1f} s to be given a GPU, so waiting is most of the search there. "
        f"The hosted column is {trial.searches} searches typed by hand on {trial.date}: a trial, not a benchmark. "
        "Medians do not add up exactly."
    )


def monitoring_section(record: dict) -> str:
    """The metrics a vector database is watched on: where each can be seen on the free plan, and what the console showed."""
    index = record["index"]
    seen = f"Console graphs, read by eye on {CONSOLE_SHOT_DATE}"
    rows = [
        _row("Metric", "Where to see it on this plan", seen),
        "|---|---|---|",
        _row(
            "Query latency (95th and 99th percentile)",
            "This tab, for the whole search (95th percentile measured; no true 99th from 85 searches). "
            "The console's Request latency graph shows on Pinecone's side only.",
            "Query p50 about 50 to 80 ms in the busiest minutes, about 10 ms after; p99 up to about 200 ms.",
        ),
        _row(
            "Read units and write units",
            "The console's Read units and Write units graphs (account totals). This tab adds the read units one search uses.",
            "Read units: two bursts, peaks near 0.95/s and 0.65/s, zero otherwise. Write units: flat at zero (nothing written).",
        ),
        _row(
            "Requests per second",
            "The console's Requests per second graph, split by call type (query, fetch and others).",
            "One burst, peak near 0.4/s, made of queries and fetches only.",
        ),
        _row(
            "Record count and storage size",
            "The console's Record count and Storage size graphs. The measurement run read the count "
            f"({_number(index['records_before'])}) before and after.",
            "Record count flat near 12.4K; storage flat near 0.17 GB of the 2 GB allowance.",
        ),
        _row(
            "Failed scheduled backups",
            "Not available on Pinecone's Starter plan: there are no backups. The local frozen files are the backup.",
            "-",
        ),
        _row(
            "Index fullness",
            "Not available on Pinecone's Starter plan: it is reported for dedicated read nodes only.",
            "-",
        ),
    ]
    return (
        "#### What to watch, and where\n\n" + "\n".join(rows) + "\n\nPrometheus and Datadog export needs a paid plan."
    )


def notes_section(record: dict) -> str:
    return (
        "#### Measured and inferred\n\n"
        "- Measured: every number from the local run (one pass, one evening), the counted read units and returned bytes, "
        "and the hosted trial's seconds.\n"
        "- Inferred: that the slow end of the run is network time; the official read-unit rule's figure; the hosted "
        "waiting figure (the page's stage time minus the seconds inside the GPU call).\n"
        "- Read by eye: the console graph readings in the table above.\n"
        "- Not measured: a start after the Hosted HF Space has been idle; a larger pass for a true 99th percentile."
    )


def sections(root: Path = ROOT) -> list[str]:
    """Everything the tab shows, as a list of Markdown sections (dates labelled); one message when there is no record
    or it is unreadable."""
    try:
        record = load_latest(root)
        if record is None:
            return [empty_section()]
        built = [
            intro_section(record),
            terms_section(record),
            cost_section(record),
            speed_section(record),
            time_split_section(record),
            monitoring_section(record),
            notes_section(record),
        ]
        return [label_dates(text) for text in built]
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:  # json errors are ValueErrors too
        # A tab must never take the page down: a record this page cannot read becomes a message in the tab.
        return [f"The measurement record could not be read: {error!r}."]
    except Exception as error:  # noqa: BLE001 - any other failure (a record that is not a dict, a disk error) too
        return [f"The measurement record could not be read: {error!r}."]
