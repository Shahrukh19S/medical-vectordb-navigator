"""The corpus web layer: polite, retrying, cached HTTP GETs using only the standard library.

Three jobs, each with a reason:
- Rate limit per host: Europe PMC's published guidance is a staff forum reply ("10 requests per second or
  500 per minute"); NCBI's services ask for restraint too. We stay at 5 per second per host, well under both.
- Retry only what waiting can fix (timeouts, 429 "too many requests", 5xx server errors), with a doubling
  pause capped at 8 seconds. A 404 is final: retrying it only adds load.
- Cache every successful response on disk, keyed by the URL. A second run then reads the same bytes without
  touching the network, which is what makes the corpus reproducible and the "same manifest twice" check
  meaningful. `offline=True` turns a cache miss into an error, so a re-run PROVES it made no calls.

No third-party HTTP library: these are simple GETs, and every dependency is something that can break.
"""

# hashlib: the cache file name is the SHA-256 of the URL (fixed length, safe on every file system)
import hashlib

# time: monotonic clock for the rate limiter; sleep for pauses (both injectable, so tests use a fake clock)
import time

# urllib: the standard-library HTTP client (request building, errors, URL parsing)
import urllib.error
import urllib.parse
import urllib.request

# collections.abc: type hints for the injectable clock, sleep and opener functions
from collections.abc import Callable

# pathlib: cache directory and files
from pathlib import Path

# A plain, honest client name. No email or personal contact detail is ever sent (project rule).
USER_AGENT = "medical-vectordb-navigator/0.1 (open-access research corpus build)"

# HTTP statuses where waiting can help; every other error status fails at once.
RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

DEFAULT_RATE_PER_S = 5.0  # per host; under Europe PMC's forum-stated 500 per minute (about 8.3 per second)
DEFAULT_ATTEMPTS = 4  # one try plus three retries
MAX_BACKOFF_S = 8.0  # the doubling pause never exceeds this
TIMEOUT_S = 60.0  # per request


class FetchError(Exception):
    """A GET that did not succeed. `status` is the HTTP status, or None for a network or offline failure."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RateLimiter:
    """Keeps calls at least 1/rate seconds apart (a simple, strict spacing, never a burst)."""

    def __init__(
        self,
        rate_per_s: float = DEFAULT_RATE_PER_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 1.0 / rate_per_s
        self.clock = clock
        self.sleep = sleep
        self._next_allowed = float("-inf")  # the first call never waits

    def wait(self) -> None:
        """Block until the next call is allowed, then reserve the slot after it."""
        now = self.clock()
        if now < self._next_allowed:
            self.sleep(self._next_allowed - now)
            now = self._next_allowed
        self._next_allowed = now + self.interval


def _default_opener(request: urllib.request.Request, timeout: float) -> bytes:
    """Perform one real GET and return the body (the only function here that touches the network)."""
    # URLs reaching here are built in code from fixed https bases (Europe PMC, the PMC Cloud bucket).
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


class Fetcher:
    """GET with a per-host rate limit, retries, and an on-disk cache keyed by URL."""

    def __init__(
        self,
        cache_dir: Path,
        rate_per_s: float = DEFAULT_RATE_PER_S,
        attempts: int = DEFAULT_ATTEMPTS,
        offline: bool = False,
        opener: Callable[[urllib.request.Request, float], bytes] = _default_opener,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = cache_dir
        self.rate_per_s = rate_per_s
        self.attempts = attempts
        self.offline = offline
        self.opener = opener
        self.clock = clock
        self.sleep = sleep
        self._limiters: dict[str, RateLimiter] = {}
        self.network_calls: dict[str, int] = {}  # per host, for the run report (cache hits are not counted)
        # Seconds each real request took, per host (cache hits excluded). A rate limit is only a ceiling; these
        # MEASURED durations are what a run's time should be estimated from.
        self.request_seconds: dict[str, list[float]] = {}

    def cache_path(self, url: str) -> Path:
        """Where the response for `url` is cached: <cache_dir>/<host>/<sha256 of url>.bin."""
        host = urllib.parse.urlsplit(url).hostname or "unknown-host"
        return self.cache_dir / host / (hashlib.sha256(url.encode("utf-8")).hexdigest() + ".bin")

    def _limiter(self, host: str) -> RateLimiter:
        if host not in self._limiters:
            self._limiters[host] = RateLimiter(self.rate_per_s, self.clock, self.sleep)
        return self._limiters[host]

    def get(self, url: str) -> bytes:
        """Return the body of `url`: from the cache if present, else from the network (then cached)."""
        cached = self.cache_path(url)
        if cached.exists():
            return cached.read_bytes()
        if self.offline:
            raise FetchError(f"offline and not cached: {url}")
        body = self._fetch_with_retries(url)
        # Write to a temporary name, then rename: an interrupted run never leaves a half-written cache file.
        cached.parent.mkdir(parents=True, exist_ok=True)
        partial = cached.with_suffix(".part")
        partial.write_bytes(body)
        partial.replace(cached)
        return body

    def _fetch_with_retries(self, url: str) -> bytes:
        host = urllib.parse.urlsplit(url).hostname or "unknown-host"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        pause = 1.0
        last_error: FetchError | None = None
        for attempt in range(1, self.attempts + 1):
            self._limiter(host).wait()
            self.network_calls[host] = self.network_calls.get(host, 0) + 1
            started = self.clock()
            try:
                return self.opener(request, TIMEOUT_S)
            except urllib.error.HTTPError as exc:
                last_error = FetchError(f"HTTP {exc.code} for {url}", status=exc.code)
                if exc.code not in RETRY_STATUSES:
                    raise last_error from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = FetchError(f"network error for {url}: {type(exc).__name__}")
            finally:
                # runs on success, failure and the 404 re-raise alike: every real request is timed
                self.request_seconds.setdefault(host, []).append(self.clock() - started)
            if attempt < self.attempts:
                self.sleep(pause)
                pause = min(pause * 2, MAX_BACKOFF_S)
        assert last_error is not None  # the loop ran at least once
        raise last_error

    def timing_summary(self) -> dict[str, dict]:
        """Per host: real requests made, total seconds, median and slowest request (MEASURED, for run records)."""
        summary = {}
        for host, durations in sorted(self.request_seconds.items()):
            ordered = sorted(durations)
            middle = len(ordered) // 2
            median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
            summary[host] = {
                "requests": len(ordered),
                "total_s": round(sum(ordered), 1),
                "median_s": round(median, 3),
                "max_s": round(ordered[-1], 3),
            }
        return summary
