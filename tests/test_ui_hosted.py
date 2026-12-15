"""Tests for the hosted start-up in navigator/ui/app.py: launch options, GPU wrapping, and the start-up order.

Offline, no models. The host's GPU decorator is replaced by a fake that records what it wrapped and what ran
inside a "GPU window", so the tests can say which calls were wrapped and which ran outside.
"""

import numpy as np
from test_retrieval_filter_checks import SMALL_VOCAB

from navigator.retrieval.rerankers import Reranker
from navigator.ui import app


class FakeGpu:
    """Stands in for `spaces.GPU`: wraps a function so every call is recorded as having run inside a window."""

    def __init__(self):
        self.calls = []

    def __call__(self, function):
        def inside(*args, **kwargs):
            self.calls.append(function.__name__)
            return function(*args, **kwargs)

        return inside


def bare_reranker():
    """A real Reranker object without loading a model: `rerank` is the real method, `score` a plain function."""
    reranker = Reranker.__new__(Reranker)
    reranker.warmed = 0

    def score(question, passages):
        return [float(len(p)) for p in passages], 0

    def warm():
        reranker.warmed += 1

    reranker.score, reranker.warm = score, warm
    return reranker


# --- launch options -------------------------------------------------------------------------------------------------


def test_hosted_launch_options_have_no_fixed_address_and_switch_server_side_rendering_off():
    options = app.launch_options(hosted=True)
    assert "server_name" not in options  # the host chooses the address; a pinned loopback address is unreachable
    assert options["ssr_mode"] is False
    assert options["share"] is False and options["mcp_server"] is False and options["show_error"] is False
    assert options["css"] == app.APP_CSS


def test_local_launch_options_are_the_pinned_local_ones_and_the_constant_is_not_changed_by_asking():
    before = dict(app.LAUNCH_OPTIONS)
    assert app.launch_options(hosted=False) == before
    app.launch_options(hosted=True)
    assert app.LAUNCH_OPTIONS == before and before["server_name"] == "127.0.0.1"


# --- GPU wrapping ---------------------------------------------------------------------------------------------------


def test_the_reranker_scores_inside_a_gpu_window_and_its_warm_up_is_switched_off():
    gpu, reranker = FakeGpu(), bare_reranker()
    wrapped = app.gpu_reranker(reranker, gpu)
    assert wrapped is reranker
    wrapped.warm()
    assert reranker.warmed == 0  # the warm-up would have run outside any GPU window
    order, cut = wrapped.rerank("q", ["b", "a"], ["xx", "yyyy"])
    assert order == ["a", "b"] and cut == 0  # the longer passage scores higher
    assert gpu.calls == ["score"]  # `rerank` reached the wrapped `score`


def test_the_question_encoder_runs_inside_a_gpu_window():
    gpu = FakeGpu()
    encode = app.gpu_encode(lambda text: np.ones(3), gpu)
    assert encode("a question").tolist() == [1.0, 1.0, 1.0]
    assert len(gpu.calls) == 1


def test_the_gpu_log_line_names_the_stage_and_never_the_question(capsys):
    encode = app.gpu_encode(lambda text: np.ones(3), FakeGpu())
    encode("does metformin lower HbA1c?")
    out = capsys.readouterr().out
    assert out.startswith("gpu_call stage=encode seconds=")
    assert "metformin" not in out and "HbA1c" not in out


def test_the_gpu_log_line_is_printed_even_when_the_call_fails(capsys):
    def broken(text):
        raise RuntimeError("no gpu")

    encode = app.gpu_encode(broken, FakeGpu())
    try:
        encode("q")
    except RuntimeError:
        pass
    assert "gpu_call stage=encode" in capsys.readouterr().out


# --- the start-up ---------------------------------------------------------------------------------------------------


def patch_models(monkeypatch, record):
    """Replace everything `load_engine` reaches for, so it runs without weights, a GPU or a network."""
    from navigator.embeddings import encoders, weights
    from navigator.retrieval import __main__ as command
    from navigator.retrieval import filters, rerankers

    class FakeEncoder:
        def __init__(self, key):
            record.append("encoder loaded")

    class FakeIndexClient:
        def index(self, name):
            return "the index"

    monkeypatch.setattr(weights, "verify", lambda *a: None)
    monkeypatch.setattr(weights, "snapshot_folder", lambda key: None)
    monkeypatch.setattr(encoders, "Encoder", FakeEncoder)
    monkeypatch.setattr(rerankers, "Reranker", lambda key: bare_reranker())
    monkeypatch.setattr(command, "connect", lambda: FakeIndexClient())
    monkeypatch.setattr(command, "chosen_setup", lambda: "hybrid+medcpt-cross")
    monkeypatch.setattr(command, "load_number", lambda: {"question": 0})
    monkeypatch.setattr(filters, "load_articles", lambda path: [])
    monkeypatch.setattr(filters, "vocabulary", lambda articles: SMALL_VOCAB)


def test_load_engine_on_the_host_wraps_both_models_before_the_warm_up(monkeypatch):
    record = []
    patch_models(monkeypatch, record)
    gpu = FakeGpu()
    engine = app.load_engine(hosted=True, gpu=gpu)
    assert engine.reranker.warmed == 0  # the start-up warm-up did not run outside a GPU window
    engine.reranker.rerank("q", ["a"], ["text"])
    assert gpu.calls == ["score"]
    assert engine.hosted and engine.answer_fn is None


def test_load_engine_off_the_host_is_unchanged_and_still_warms_the_reranker(monkeypatch):
    patch_models(monkeypatch, [])
    engine = app.load_engine(hosted=True)  # no gpu given: the local path (hosted mode simulated), nothing wrapped
    assert engine.reranker.warmed == 1


def test_run_hosted_connects_then_downloads_then_loads_then_builds_then_launches_without_a_fixed_address(monkeypatch):
    # the client is made first (a missing search key stops the start-up before the downloads) and handed to the engine
    from navigator.retrieval import __main__ as command

    steps, launched = [], {}
    client = object()

    class FakePage:
        def launch(self, **options):
            steps.append("launch")
            launched.update(options)

    gpu = FakeGpu()
    monkeypatch.setattr(command, "connect", lambda: steps.append("connect") or client)
    monkeypatch.setattr(app, "download_models", lambda: steps.append("download"))
    monkeypatch.setattr(
        app,
        "load_engine",
        lambda hosted, gpu=None, client=None: (
            steps.append(f"load hosted={hosted} gpu={gpu is not None} client={client is not None}") or "engine"
        ),
    )
    monkeypatch.setattr(app, "build_page", lambda engine: steps.append(f"build {engine}") or FakePage())
    app.run_hosted(gpu)
    assert steps == ["connect", "download", "load hosted=True gpu=True client=True", "build engine", "launch"]
    assert "server_name" not in launched and launched["ssr_mode"] is False


def test_run_hosted_can_stop_before_the_launch(monkeypatch):
    from navigator.retrieval import __main__ as command

    class FakePage:
        def launch(self, **options):
            raise AssertionError("must not launch")

    monkeypatch.setattr(command, "connect", lambda: object())
    monkeypatch.setattr(app, "download_models", lambda: None)
    monkeypatch.setattr(app, "load_engine", lambda hosted, gpu=None, client=None: "engine")
    monkeypatch.setattr(app, "build_page", lambda engine: FakePage())
    assert isinstance(app.run_hosted(FakeGpu(), launch=False), FakePage)
