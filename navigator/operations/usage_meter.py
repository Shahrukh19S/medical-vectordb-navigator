"""A counter for Pinecone calls: read units, bytes returned and seconds, recorded per call.

Why it exists: the Pinecone console shows account totals, not what ONE search costs, and nothing about the time our
own GPU stages take. Every response from the SDK already carries its own cost (`response.usage.read_units`) and its
exact size (`response.response_info.raw_headers["content-length"]`); this module just writes them down as the search
runs.

How it fits without editing anything: the search code takes the index handle as a parameter (`ix`) and only ever
calls `ix.documents.search(...)` and `ix.documents.fetch(...)`. `UsageMeter(ix)` is a stand-in for that handle. It
forwards every call to the real handle, and for those two calls it also records a `Call`. A Python object that
defines `__getattr__` is asked for any attribute it does not have itself, so everything else (`describe_index_stats`,
`documents.upsert`, ...) is forwarded untouched.

Honesty rules: a response with no usage field is "unmetered" and is never counted as zero; a size taken from a JSON
estimate (no header) is labelled as such; a recorded number is never invented.
"""

from __future__ import annotations

# json: the fallback size estimate when a response carries no content-length header
import json

# time: the default clock for timing each call (tests pass a fake one)
import time

# collections.abc.Callable / Sequence, dataclasses.dataclass, typing.Any: type hints and the record type
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

CONTENT_LENGTH = "content-length"  # the response body's exact size in bytes, as the server reported it
SERVER_MS = "x-pinecone-request-latency-ms"  # Pinecone's own time for the call, in milliseconds
SIZE_FROM_HEADER = "content-length"
SIZE_FROM_JSON = "json"  # an estimate: the length of the response re-written as JSON


@dataclass(frozen=True)
class Call:
    """One Pinecone call as the meter saw it. None means "the response did not say", never zero."""

    kind: str  # "search" or "fetch"
    seconds: float  # wall time of the call as the caller experienced it (network included)
    read_units: float | None  # as the SDK reported it (whole numbers: it rounds each call up)
    bytes_returned: int | None
    bytes_source: str | None  # SIZE_FROM_HEADER, SIZE_FROM_JSON or None
    server_ms: int | None  # Pinecone's own time for the call


def _headers(response: Any) -> dict[str, str]:
    """The response's raw headers, or an empty dict when the response has none (a fake, an older SDK)."""
    info = getattr(response, "response_info", None)
    raw = getattr(info, "raw_headers", None)
    return dict(raw) if raw else {}


def _read_units(response: Any) -> float | None:
    """The read units the SDK reported for this response, or None when it reported none."""
    value = getattr(getattr(response, "usage", None), "read_units", None)
    return value if isinstance(value, int | float) else None


def _size(response: Any, headers: dict[str, str]) -> tuple[int | None, str | None]:
    """The response size in bytes and where the number came from: the header (exact), else a JSON estimate, else nothing."""
    if CONTENT_LENGTH in headers:
        try:
            return int(headers[CONTENT_LENGTH]), SIZE_FROM_HEADER
        except ValueError:
            pass  # a header that is not a number: fall through to the estimate
    to_dict = getattr(response, "to_dict", None)
    if callable(to_dict):
        try:
            return len(json.dumps(to_dict(), default=str).encode("utf-8")), SIZE_FROM_JSON
        except (TypeError, ValueError):
            return None, None
    return None, None


def _server_ms(headers: dict[str, str]) -> int | None:
    try:
        return int(headers[SERVER_MS])
    except (KeyError, ValueError):
        return None


def describe(kind: str, response: Any, seconds: float) -> Call:
    """Turn one response into a `Call`: the part that reads the numbers (kept apart so tests can feed it any response)."""
    headers = _headers(response)
    size, source = _size(response, headers)
    return Call(kind, seconds, _read_units(response), size, source, _server_ms(headers))


class _MeteredDocuments:
    """The `documents` part of the handle: search and fetch are timed and recorded, everything else passes through."""

    def __init__(self, inner: Any, meter: UsageMeter) -> None:
        self._inner = inner
        self._meter = meter

    def search(self, **kwargs: Any) -> Any:
        return self._timed("search", self._inner.search, kwargs)

    def fetch(self, **kwargs: Any) -> Any:
        return self._timed("fetch", self._inner.fetch, kwargs)

    def _timed(self, kind: str, call: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
        # The SDK's calls take keyword arguments only, so forwarding **kwargs is exactly the call the caller made.
        started = self._meter.clock()
        response = call(**kwargs)  # an error here propagates untouched and records nothing
        seconds = self._meter.clock() - started
        self._meter.calls.append(describe(kind, response, seconds))
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class UsageMeter:
    """A stand-in for the index handle that records every search and fetch it forwards.

    Use `mark()` before one search and `since(mark)` after it to get exactly that search's calls.
    """

    def __init__(self, ix: Any, clock: Callable[[], float] = time.perf_counter) -> None:
        self._ix = ix
        self.clock = clock
        self.calls: list[Call] = []

    @property
    def documents(self) -> _MeteredDocuments:
        return _MeteredDocuments(self._ix.documents, self)

    def mark(self) -> int:
        """A bookmark: how many calls have been recorded so far."""
        return len(self.calls)

    def since(self, mark: int) -> list[Call]:
        """The calls recorded after `mark`, oldest first."""
        return self.calls[mark:]

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes the meter does not define itself: forward them to the real handle.
        return getattr(self._ix, name)


def totals(calls: Sequence[Call]) -> dict[str, Any]:
    """Sum a group of calls (one search's, or a whole run's), keeping what is unknown separate from what is zero.

    `read_units` adds only the calls that reported units and `unmetered_calls` counts the rest, so a total is never a
    silent undercount; the same goes for bytes (`unsized_calls`). `bytes_estimated` counts sizes taken from JSON.
    """
    metered = [c.read_units for c in calls if c.read_units is not None]
    sized = [c for c in calls if c.bytes_returned is not None]
    timed_by_server = [c.server_ms for c in calls if c.server_ms is not None]
    return {
        "calls": len(calls),
        "search_calls": sum(c.kind == "search" for c in calls),
        "fetch_calls": sum(c.kind == "fetch" for c in calls),
        "read_units": sum(metered),
        "unmetered_calls": len(calls) - len(metered),
        "bytes_returned": sum(c.bytes_returned for c in sized),
        "unsized_calls": len(calls) - len(sized),
        "bytes_estimated": sum(c.bytes_source == SIZE_FROM_JSON for c in sized),
        "server_ms": sum(timed_by_server),
        "calls_without_server_ms": len(calls) - len(timed_by_server),
        "seconds": sum(c.seconds for c in calls),
    }
