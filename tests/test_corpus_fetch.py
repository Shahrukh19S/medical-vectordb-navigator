"""Offline tests for the corpus web layer: rate limit, retries, cache, offline mode. No network is used.

A fake clock stands in for time, and a fake opener stands in for the network, so every rule is proved
deterministically and instantly.
"""

# io: BytesIO gives HTTPError a body object, as the real urllib does
import io

# itertools: pairwise() gives successive (earlier, later) call times
import itertools

# urllib.error: the real exception types the fetcher must handle
import urllib.error

# pytest: assertions and the tmp_path fixture
import pytest

# the module under test
from navigator.corpus import fetch


class FakeClock:
    """A clock that only moves when `sleep` is called, recording every pause."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.org/x", code, "planted", {}, io.BytesIO(b""))


class ScriptedOpener:
    """Returns or raises the scripted outcomes in order, recording each call time."""

    def __init__(self, outcomes, clock: FakeClock) -> None:
        self.outcomes = list(outcomes)
        self.clock = clock
        self.call_times: list[float] = []

    def __call__(self, request, timeout):
        self.call_times.append(self.clock.now)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_fetcher(tmp_path, outcomes, **kwargs):
    fake = FakeClock()
    opener = ScriptedOpener(outcomes, fake)
    fetcher = fetch.Fetcher(tmp_path / "cache", opener=opener, clock=fake.clock, sleep=fake.sleep, **kwargs)
    return fetcher, opener, fake


def test_rate_limiter_spaces_calls_at_the_configured_rate():
    fake = FakeClock()
    limiter = fetch.RateLimiter(5.0, fake.clock, fake.sleep)
    times = []
    for _ in range(11):
        limiter.wait()
        times.append(fake.now)
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert all(gap >= 0.2 - 1e-9 for gap in gaps)  # never faster than 5 per second
    assert times[-1] == pytest.approx(2.0)  # 11 calls take 10 intervals, no more


def test_requests_to_one_host_never_exceed_five_per_second(tmp_path):
    urls = [f"https://www.ebi.ac.uk/q?page={i}" for i in range(20)]
    fetcher, opener, _ = make_fetcher(tmp_path, [b"ok"] * 20)
    for url in urls:
        fetcher.get(url)
    gaps = [b - a for a, b in itertools.pairwise(opener.call_times)]
    assert min(gaps) >= 0.2 - 1e-9


def test_cache_hit_makes_no_network_call(tmp_path):
    fetcher, opener, _ = make_fetcher(tmp_path, [b"body"])
    assert fetcher.get("https://example.org/a") == b"body"
    assert fetcher.get("https://example.org/a") == b"body"  # second call: from disk
    assert len(opener.call_times) == 1
    assert fetcher.network_calls == {"example.org": 1}


def test_offline_mode_reads_cache_and_refuses_a_miss(tmp_path):
    online, _, _ = make_fetcher(tmp_path, [b"body"])
    online.get("https://example.org/a")
    offline, opener, _ = make_fetcher(tmp_path, [], offline=True)
    assert offline.get("https://example.org/a") == b"body"
    with pytest.raises(fetch.FetchError):
        offline.get("https://example.org/never-fetched")
    assert opener.call_times == []  # proof: no network at all


def test_retries_a_server_error_then_succeeds_with_doubling_pauses(tmp_path):
    fetcher, opener, fake = make_fetcher(tmp_path, [http_error(503), http_error(429), b"ok"])
    assert fetcher.get("https://example.org/a") == b"ok"
    assert len(opener.call_times) == 3
    assert [s for s in fake.sleeps if s >= 1.0] == [1.0, 2.0]  # backoff pauses (rate-limit waits are < 1 s)


def test_not_found_fails_at_once_without_retry(tmp_path):
    fetcher, opener, _ = make_fetcher(tmp_path, [http_error(404)])
    with pytest.raises(fetch.FetchError) as caught:
        fetcher.get("https://example.org/missing")
    assert caught.value.status == 404
    assert len(opener.call_times) == 1


def test_gives_up_after_the_attempt_limit_and_caches_nothing(tmp_path):
    fetcher, opener, _ = make_fetcher(tmp_path, [http_error(500)] * 4)
    with pytest.raises(fetch.FetchError) as caught:
        fetcher.get("https://example.org/a")
    assert caught.value.status == 500
    assert len(opener.call_times) == fetch.DEFAULT_ATTEMPTS
    assert not fetcher.cache_path("https://example.org/a").exists()


def test_network_error_is_retried(tmp_path):
    fetcher, opener, _ = make_fetcher(tmp_path, [urllib.error.URLError("planted"), b"ok"])
    assert fetcher.get("https://example.org/a") == b"ok"
    assert len(opener.call_times) == 2


def test_backoff_never_exceeds_the_cap(tmp_path):
    fetcher, _, fake = make_fetcher(tmp_path, [http_error(503)] * 6 + [b"ok"], attempts=7)
    fetcher.get("https://example.org/a")
    assert max(fake.sleeps) == fetch.MAX_BACKOFF_S


def test_user_agent_carries_no_email():
    assert "@" not in fetch.USER_AGENT


def test_every_real_request_is_timed_and_cache_hits_are_not(tmp_path):
    fake = FakeClock()

    class SlowOpener:
        def __call__(self, request, timeout):
            fake.now += 0.5  # each real request takes half a second
            return b"ok"

    fetcher = fetch.Fetcher(tmp_path / "cache", opener=SlowOpener(), clock=fake.clock, sleep=fake.sleep)
    fetcher.get("https://example.org/a")
    fetcher.get("https://example.org/b")
    fetcher.get("https://example.org/a")  # cache hit: not a request, not timed
    summary = fetcher.timing_summary()["example.org"]
    assert summary == {"requests": 2, "total_s": 1.0, "median_s": 0.5, "max_s": 0.5}


def test_failed_requests_are_timed_too(tmp_path):
    fetcher, _, _ = make_fetcher(tmp_path, [http_error(404)])
    with pytest.raises(fetch.FetchError):
        fetcher.get("https://example.org/missing")
    assert fetcher.timing_summary()["example.org"]["requests"] == 1
