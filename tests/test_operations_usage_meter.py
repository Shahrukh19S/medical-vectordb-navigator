"""Tests for navigator/operations/usage_meter.py: the counter that wraps the index handle. All offline, no Pinecone.

The fakes below look like what the Pinecone SDK returns: a response with `usage.read_units`, `response_info.raw_headers`
(including `content-length`) and `to_dict()`. The last tests run the project's REAL search functions through the
meter, which is the proof that it fits where the index handle goes without editing any of them.
"""

# types.SimpleNamespace: small stand-in objects that look like SDK responses
from types import SimpleNamespace

import numpy as np
import pytest

from navigator.operations import usage_meter as um
from navigator.retrieval import citations, index, keywords


def response(read_units=1, content_length="266", server_ms="75", **fields):
    """A response shaped like the SDK's: usage, headers and to_dict, plus whatever the caller needs (matches...)."""
    headers = {}
    if content_length is not None:
        headers["content-length"] = content_length
    if server_ms is not None:
        headers["x-pinecone-request-latency-ms"] = server_ms
    usage = None if read_units is None else SimpleNamespace(read_units=read_units)
    body = {"fake": "body"}
    return SimpleNamespace(
        usage=usage, response_info=SimpleNamespace(raw_headers=headers), to_dict=lambda: body, **fields
    )


class FakeDocuments:
    """Returns the queued responses in order and remembers the keyword arguments of every call."""

    def __init__(self, *responses):
        self.queue = list(responses)
        self.seen = []
        self.upserted = []

    def search(self, **kwargs):
        self.seen.append(("search", kwargs))
        return self.queue.pop(0)

    def fetch(self, **kwargs):
        self.seen.append(("fetch", kwargs))
        return self.queue.pop(0)

    def upsert(self, **kwargs):
        self.upserted.append(kwargs)
        return "upserted"


class FakeIndex:
    def __init__(self, documents):
        self.documents = documents

    def describe_index_stats(self):
        return "stats"


def fake_clock(*times):
    """A clock that returns the given times in order: two readings per timed call."""
    ticks = iter(times)
    return lambda: next(ticks)


def meter_for(*responses, clock=None):
    docs = FakeDocuments(*responses)
    meter = um.UsageMeter(FakeIndex(docs), clock=clock or fake_clock(*[0.0, 0.5] * 10))
    return meter, docs


# --- what one call records ----------------------------------------------------------------------------------------------


def test_a_search_records_its_read_units_exact_size_server_time_and_seconds():
    meter, _ = meter_for(response(read_units=1, content_length="266", server_ms="75"), clock=fake_clock(10.0, 10.25))
    meter.documents.search(namespace="articles", top_k=3)
    (call,) = meter.calls
    assert call == um.Call("search", 0.25, 1, 266, "content-length", 75)


def test_a_fetch_is_recorded_as_a_fetch():
    meter, _ = meter_for(response(read_units=5, content_length="70885"))
    meter.documents.fetch(namespace="articles", ids=["a"])
    assert [(c.kind, c.read_units, c.bytes_returned) for c in meter.calls] == [("fetch", 5, 70885)]


def test_fractional_read_units_are_kept_as_reported():
    meter, _ = meter_for(response(read_units=0.25))
    meter.documents.search(namespace="x")
    assert meter.calls[0].read_units == 0.25


def test_a_response_with_no_usage_is_unmetered_never_zero():
    meter, _ = meter_for(response(read_units=None), response(read_units=2))
    meter.documents.search(namespace="x")
    meter.documents.search(namespace="x")
    assert meter.calls[0].read_units is None
    total = um.totals(meter.calls)
    assert total["read_units"] == 2 and total["unmetered_calls"] == 1  # the unknown call is counted as unknown


def test_without_a_content_length_header_the_size_is_a_labelled_json_estimate():
    meter, _ = meter_for(response(content_length=None))
    meter.documents.search(namespace="x")
    call = meter.calls[0]
    assert call.bytes_source == "json" and call.bytes_returned == len('{"fake": "body"}')
    assert um.totals(meter.calls)["bytes_estimated"] == 1


def test_a_header_that_is_not_a_number_falls_back_to_the_estimate():
    meter, _ = meter_for(response(content_length="not-a-number"))
    meter.documents.search(namespace="x")
    assert meter.calls[0].bytes_source == "json"


def test_with_neither_header_nor_to_dict_the_size_is_unknown_not_zero():
    bare = SimpleNamespace(usage=SimpleNamespace(read_units=1))
    meter, _ = meter_for(bare)
    meter.documents.search(namespace="x")
    assert meter.calls[0].bytes_returned is None and meter.calls[0].bytes_source is None
    total = um.totals(meter.calls)
    assert total["bytes_returned"] == 0 and total["unsized_calls"] == 1


def test_a_missing_server_time_header_is_unknown():
    meter, _ = meter_for(response(server_ms=None))
    meter.documents.search(namespace="x")
    assert meter.calls[0].server_ms is None
    assert um.totals(meter.calls)["calls_without_server_ms"] == 1


# --- forwarding ---------------------------------------------------------------------------------------------------------


def test_the_arguments_reach_the_real_call_exactly_and_the_response_comes_back_unchanged():
    reply = response()
    meter, docs = meter_for(reply)
    got = meter.documents.search(namespace="articles", top_k=7, score_by=[{"type": "x"}])
    assert got is reply
    assert docs.seen == [("search", {"namespace": "articles", "top_k": 7, "score_by": [{"type": "x"}]})]


def test_every_other_handle_and_documents_method_passes_through_and_records_nothing():
    meter, docs = meter_for()
    assert meter.describe_index_stats() == "stats"
    assert meter.documents.upsert(namespace="x", documents=[1]) == "upserted"
    assert docs.upserted == [{"namespace": "x", "documents": [1]}]
    assert meter.calls == []


def test_an_error_in_the_real_call_propagates_and_records_nothing():
    class Broken(FakeDocuments):
        def search(self, **kwargs):
            raise RuntimeError("service down")

    meter = um.UsageMeter(FakeIndex(Broken()))
    with pytest.raises(RuntimeError, match="service down"):
        meter.documents.search(namespace="x")
    assert meter.calls == []


# --- per-search grouping and sums ----------------------------------------------------------------------------------------


def test_mark_and_since_give_exactly_one_searchs_calls():
    meter, _ = meter_for(response(1), response(1), response(5), response(1))
    meter.documents.search(namespace="x")  # an earlier search
    mark = meter.mark()
    meter.documents.search(namespace="x")
    meter.documents.search(namespace="x")
    meter.documents.fetch(namespace="x", ids=["a"])
    mine = meter.since(mark)
    assert [c.kind for c in mine] == ["search", "search", "fetch"]
    assert len(meter.calls) == 4  # the earlier call is still on the full record


def test_totals_add_each_kind_separately_and_sum_the_numbers():
    meter, _ = meter_for(
        response(1, "266", "75"),
        response(1, "300", "80"),
        response(5, "70885", "112"),
        clock=fake_clock(*[0.0, 1.0] * 3),
    )
    meter.documents.search(namespace="x")
    meter.documents.search(namespace="x")
    meter.documents.fetch(namespace="x", ids=["a"])
    total = um.totals(meter.calls)
    assert total["calls"] == 3 and total["search_calls"] == 2 and total["fetch_calls"] == 1
    assert total["read_units"] == 7 and total["bytes_returned"] == 266 + 300 + 70885
    assert total["server_ms"] == 75 + 80 + 112 and total["seconds"] == pytest.approx(3.0)
    assert total["unmetered_calls"] == total["unsized_calls"] == 0


def test_totals_of_no_calls_is_all_zero_not_an_error():
    assert um.totals([])["calls"] == 0 and um.totals([])["read_units"] == 0


# --- fitting the project's real search code, unedited --------------------------------------------------------------------


def test_the_real_search_functions_run_through_the_meter_unedited():
    """index.dense_search, keywords.sparse_search and citations.fetch_fields only call ix.documents.search / fetch."""
    matches = SimpleNamespace(matches=[SimpleNamespace(id="c1", score=0.9), SimpleNamespace(id="c2", score=0.8)])
    dense_reply = response(1, "266", "70", **vars(matches))
    sparse_reply = response(1, "270", "71", **vars(matches))
    fetch_reply = response(1, "5000", "90", documents={"c1": {"passage": "text one"}, "c2": {"passage": "text two"}})
    meter, docs = meter_for(dense_reply, sparse_reply, fetch_reply)

    assert index.dense_search(meter, np.zeros(4), 2) == ["c1", "c2"]
    assert keywords.sparse_search(meter, {"indices": [1], "values": [1.0]}, 2) == [("c1", 0.9), ("c2", 0.8)]
    assert citations.fetch_fields(meter, ["c1", "c2"], ("passage",)) == {
        "c1": {"passage": "text one"},
        "c2": {"passage": "text two"},
    }
    assert [(c.kind, c.read_units, c.bytes_returned) for c in meter.calls] == [
        ("search", 1, 266),
        ("search", 1, 270),
        ("fetch", 1, 5000),
    ]
    assert [name for name, _ in docs.seen] == ["search", "search", "fetch"]
