"""The allowances of the plans we run on, and the arithmetic that turns "a search costs X" into "N searches fit".

On a free plan nothing is billed: a plan that limits you BLOCKS you at the limit. So "cost" here means how much of
each monthly allowance a search uses. Three lines, each against its own limit:

1. Pinecone: read units and returned data per 1,000 searches (the free plan allows 1,000,000 read units and 1 GB of
   returned data a month, and whichever runs out first is the limit that binds).
2. Hosted GPU: seconds of card time per search, against a visitor's daily ZeroGPU quota.
3. Written answers: dollars per 1,000 answers, read from the answer run we already recorded (no new call).

Every constant carries the date it was read at the official page and where. Figures that came from our own trial
(no committed record exists for the hosted trial) are dated constants with their source, not hidden numbers.
"""

from __future__ import annotations

# math: floor and ceiling for "whole searches that fit" and "records per read unit"
import math

# collections.abc.Mapping, dataclasses.dataclass: types
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    """One Pinecone plan's monthly allowances. At a limit the free plans block; they never bill an overage."""

    name: str
    read_units_per_month: int
    write_units_per_month: int
    returned_bytes_per_month: int  # "data returned" (egress). The pages say "1 GB" without defining the unit.
    price_usd_per_month: float
    verified: str  # the day the figures were read at the official pages
    source: str


# 1 GB is taken as 10**9 bytes: the pages do not define the unit, and the decimal reading gives the smaller, more
# cautious number of searches that fit.
STARTER = Plan(
    name="Starter (free)",
    read_units_per_month=1_000_000,
    write_units_per_month=2_000_000,
    returned_bytes_per_month=1_000_000_000,
    price_usd_per_month=0.0,
    verified="2026-11-21",
    source="pinecone.io/pricing and docs.pinecone.io database-limits (rate limits)",
)
BUILDER = Plan(
    name="Builder",
    read_units_per_month=2_000_000,
    write_units_per_month=5_000_000,
    returned_bytes_per_month=10_000_000_000,
    price_usd_per_month=20.0,
    verified="2026-11-21",
    source="pinecone.io/pricing (flat monthly price; usage beyond its limits is blocked, not billed)",
)

# The official read-unit rules (docs.pinecone.io manage-cost/understanding-cost, read 2026-11-21). The SDK reports
# whole numbers per call, which is the official figure rounded up.
QUERY_MIN_READ_UNITS = 0.25  # a search or query costs 1 unit per GB of namespace size, never less than this
QUERY_READ_UNITS_PER_GB = 1.0
NAMESPACE_GB = 0.17  # the one namespace's size: the console's storage reading (0.17 GB, 2026-11-18); under 1 GB, so every query costs the minimum
FETCH_RECORDS_PER_READ_UNIT = 10  # a fetch costs 1 unit per 10 records fetched, at least 1
FETCH_MIN_READ_UNITS = 1

# A visitor's daily ZeroGPU quota in seconds of card time (huggingface.co/docs/hub/spaces-zerogpu, read 2026-11-21;
# it resets 24 hours after the visitor's first GPU use).
ZEROGPU_QUOTA_SECONDS = {"anonymous": 2 * 60, "free_account": 5 * 60, "pro": 40 * 60}
ZEROGPU_VERIFIED = "2026-11-21"


@dataclass(frozen=True)
class HostedTrial:
    """What five searches typed into the private Space measured (no committed record: it is a dated constant)."""

    searches: int
    date: str
    gpu_seconds_median: float  # seconds inside the GPU windows (encode + rerank), per search
    gpu_seconds_max: float
    whole_search_seconds_median: float  # wall time including the wait for a card
    stage_wall_seconds_median: (
        dict  # per stage, as the page showed it (a GPU stage's time includes the wait for a card)
    )
    card_wait_seconds_median: (
        dict  # per GPU call: the page's stage time minus the seconds inside the GPU window, per search
    )
    source: str


HOSTED_TRIAL = HostedTrial(
    searches=5,
    date="2026-11-20",
    gpu_seconds_median=0.88,
    gpu_seconds_max=1.10,
    whole_search_seconds_median=4.14,
    stage_wall_seconds_median={"encode": 1.77, "dense": 0.15, "keyword": 0.10, "fetch": 0.19, "rerank": 1.99},
    card_wait_seconds_median={"encode": 1.39, "rerank": 1.44},
    source="the project's hosting notes, section on Spaces, measured 2026-11-20 (five searches, private Space)",
)


def hosted_split(trial: HostedTrial = HOSTED_TRIAL) -> dict:
    """Where a hosted search's time went: card working, waiting to be given a card, Pinecone calls (medians, so they add up only roughly)."""
    pinecone = sum(trial.stage_wall_seconds_median[name] for name in ("dense", "keyword", "fetch"))
    waiting = sum(trial.card_wait_seconds_median.values())
    return {
        "whole": trial.whole_search_seconds_median,
        "card_work": trial.gpu_seconds_median,
        "card_wait": waiting,
        "pinecone": pinecone,
        "unexplained": trial.whole_search_seconds_median - trial.gpu_seconds_median - waiting - pinecone,
    }


# --- the official read-unit rules as arithmetic -----------------------------------------------------------------------


def official_query_read_units(namespace_gb: float) -> float:
    """What one search call costs by the official rule: 1 unit per GB of namespace, never less than 0.25."""
    if namespace_gb < 0:
        raise ValueError("a namespace cannot have a negative size")
    return max(QUERY_MIN_READ_UNITS, namespace_gb * QUERY_READ_UNITS_PER_GB)


def official_fetch_read_units(records: int) -> int:
    """What one fetch costs by the official rule: 1 unit per 10 records (rounded up), at least 1."""
    if records < 0:
        raise ValueError("a fetch cannot return a negative number of records")
    return max(FETCH_MIN_READ_UNITS, math.ceil(records / FETCH_RECORDS_PER_READ_UNIT))


def official_page_search_read_units(namespace_gb: float, fetched_records: int) -> float:
    """One page search by the official rule: a meaning search, a keyword search and one fetch of the candidates."""
    return 2 * official_query_read_units(namespace_gb) + official_fetch_read_units(fetched_records)


# --- how many searches fit ---------------------------------------------------------------------------------------------


def searches_that_fit(allowance: float, per_search: float) -> int:
    """Whole searches an allowance covers when each search uses `per_search` of it."""
    if per_search <= 0:
        raise ValueError("a search that uses nothing has no capacity to compute: check the measurement")
    return math.floor(allowance / per_search)


def share_of_allowance_percent(used_per_1000_searches: float, allowance: float) -> float:
    """How much of the monthly allowance 1,000 searches use, in percent."""
    if allowance <= 0:
        raise ValueError("an allowance must be positive")
    return 100.0 * used_per_1000_searches / allowance


# --- the three lines of the cost section --------------------------------------------------------------------------------


def pinecone_line(plan: Plan, read_units_per_search: float, bytes_per_search: float) -> dict:
    """Line 1: read units and returned data per 1,000 searches against the plan, and which limit binds first."""
    by_reads = searches_that_fit(plan.read_units_per_month, read_units_per_search)
    by_data = searches_that_fit(plan.returned_bytes_per_month, bytes_per_search)
    return {
        "plan": plan.name,
        "verified": plan.verified,
        "read_units_per_1000": read_units_per_search * 1000,
        "read_units_share_percent": share_of_allowance_percent(read_units_per_search * 1000, plan.read_units_per_month),
        "returned_bytes_per_1000": bytes_per_search * 1000,
        "returned_data_share_percent": share_of_allowance_percent(
            bytes_per_search * 1000, plan.returned_bytes_per_month
        ),
        "searches_per_month_by_read_units": by_reads,
        "searches_per_month_by_returned_data": by_data,
        "searches_per_month": min(by_reads, by_data),
        "binding_limit": "read units" if by_reads < by_data else "returned data",
    }


def gpu_line(trial: HostedTrial = HOSTED_TRIAL, quotas: Mapping[str, int] = ZEROGPU_QUOTA_SECONDS) -> dict:
    """Line 2: card seconds per 1,000 hosted searches, and how many searches a visitor's daily quota covers."""
    return {
        "from": f"{trial.searches} searches on {trial.date}",
        "gpu_seconds_per_1000": trial.gpu_seconds_median * 1000,
        "searches_per_visitor_per_day": {
            tier: searches_that_fit(seconds, trial.gpu_seconds_median) for tier, seconds in quotas.items()
        },
        "searches_per_visitor_per_day_worst": {
            tier: searches_that_fit(seconds, trial.gpu_seconds_max) for tier, seconds in quotas.items()
        },
    }


def answers_line(record: Mapping) -> dict:
    """Line 3: dollars per 1,000 written answers, read from the recorded answer run (its own priced costs).

    Refuses when any answer in the run had no price: an unpriced answer is never counted as zero.
    """
    summary = record["summary"]
    cost = summary["cost_usd"]
    if cost["unpriced_answers"]:
        raise ValueError(f"{cost['unpriced_answers']} answers in the record have no price: no honest dollar figure")
    return {
        "answers": summary["answered"],
        "usd_per_answer_median": cost["median"],
        "usd_per_1000_median": cost["median"] * 1000,
        "usd_per_1000_p95": cost["p95"] * 1000,
        "model": record["model"],
    }
