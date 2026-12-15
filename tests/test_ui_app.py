"""Tests for navigator/ui/app.py: the page is built from the engine, wired to the plain functions, and launches.

Offline except for a local web server on this computer (the launch check starts the page on a free port, requests
it once and shuts it down). The models are fakes; the real ones are exercised by the reader's local run.
"""

# urllib.request: one plain GET against the page the launch check started
import urllib.request

import gradio as gr
import numpy as np
import pytest
from test_retrieval_filter_checks import SMALL_VOCAB, FakeReranker, FilteringIndex

from navigator.embeddings.score import SealError
from navigator.retrieval import citations as ct
from navigator.ui import app
from navigator.ui import page_logic as pl


def engine(hosted=False):
    return pl.Engine(
        ix=FilteringIndex(),
        encode=lambda text: np.zeros(4),
        number={"question": 0},
        reranker=FakeReranker(),
        setup="hybrid+medcpt-cross",
        vocab=SMALL_VOCAB,
        hosted=hosted,
        cap=pl.DailyCap(pl.HOSTED_DAILY_CAP if hosted else None),
        answer_fn=None if hosted else (lambda q, p: "### Answer\n\nwritten"),
    )


def components(page, kind):
    return [b for b in page.blocks.values() if isinstance(b, kind)]


def notices_component(page):
    """The fixed notice block: the one Markdown component holding the non-diagnostic statement."""
    holders = [b for b in components(page, gr.Markdown) if ct.NON_DIAGNOSTIC_STATEMENT in (b.value or "")]
    assert len(holders) == 1  # exactly one: the copy above the question box was removed
    return holders[0]


def search_function(page):
    """The function the Search button calls (the page registers one per trigger; they are the same function)."""
    functions = {f.fn for f in page.fns.values() if f.fn is not None}
    assert len(functions) == 1
    return functions.pop()


# --- what the page contains -------------------------------------------------------------------------------------------


def test_the_local_page_offers_the_answer_control_and_the_hosted_page_builds_none():
    local, hosted = app.build_page(engine(hosted=False)), app.build_page(engine(hosted=True))
    assert any("cited answer" in (c.label or "") for c in components(local, gr.Checkbox))
    assert components(hosted, gr.Checkbox) == []


def test_the_page_has_the_filters_the_corpus_offers_and_no_admin_controls():
    page = app.build_page(engine())
    groups = {c.label: c for c in components(page, gr.CheckboxGroup)}
    assert set(groups) == {"Topic", pl.STUDY_TYPE_LABEL}
    assert [value for _, value in groups["Topic"].choices] == ["t1", "t2"]
    journals = components(page, gr.Dropdown)[0]
    assert journals.multiselect and journals.filterable and len(journals.choices) == len(SMALL_VOCAB.journals)
    assert [s.minimum for s in components(page, gr.Slider)] == [2010, 2010] and [
        s.maximum for s in components(page, gr.Slider)
    ] == [2021, 2021]
    sliders = components(page, gr.Slider)
    assert [(s.label, s.value) for s in sliders] == [("From year", 2010), ("To year", 2021)]  # open at both ends
    # nothing that writes: no file upload, no code box, no extra buttons beyond Search
    assert [b.value for b in components(page, gr.Button)] == ["Search"]
    assert components(page, gr.File) == [] and components(page, gr.Code) == []


def test_analytics_are_off_and_the_search_event_has_no_public_api():
    page = app.build_page(engine())
    assert page.analytics_enabled is False
    # api_name=False is stored as a private endpoint: not offered in the page's public API
    assert all(f.api_visibility == "private" for f in page.fns.values())
    assert len(page.fns) == 2  # the Search button and pressing Enter in the question box


def test_the_search_button_calls_the_plain_function_with_the_controls_in_order():
    page = app.build_page(engine())
    fn = search_function(page)
    # question, topics, publication types, year from, year to, journals, answer
    answer, passages, times = fn("a question", ["t2"], [], 2010, 2021, [], False)
    assert "J2" in passages and "J1" not in passages
    assert answer["visible"] is False and times["visible"] is True and times["value"].startswith("**Time per stage")
    answer, passages, times = fn("a question", [], [], 2010, 2021, [], True)
    assert answer["visible"] is True and "written" in answer["value"]
    answer, passages, times = fn("", [], [], 2010, 2021, [], True)  # a message: no answer card, no time line
    assert answer["visible"] is False and times["visible"] is False and "Type a question first." in passages


def test_the_hosted_page_search_takes_no_answer_value_and_writes_none():
    page = app.build_page(engine(hosted=True))
    answer, passages, _ = search_function(page)("a question", [], [], 2010, 2021, [])
    assert "best passages" in passages and answer["visible"] is False and answer["value"] == ""


def test_the_notices_are_one_fixed_block_that_no_search_can_change():
    page = app.build_page(engine())
    block = notices_component(page)
    assert block.value == pl.notices_markdown() and block.visible is not False
    assert "notice-box" in block.elem_classes
    outputs = {component._id for f in page.fns.values() for component in f.outputs}
    assert block._id not in outputs  # no event writes to it, so a search can never empty or replace it
    # it sits below every results area, so it is the last thing on the page
    results = [c for c in components(page, gr.Markdown) if c is not block]
    assert block._id > max(c._id for c in results)


def test_the_text_above_the_question_box_no_longer_repeats_the_notices():
    for hosted in (False, True):
        page = app.build_page(engine(hosted=hosted))
        banner = [b for b in components(page, gr.Markdown) if (b.value or "") in (pl.HOSTED_NOTICE, pl.LOCAL_NOTICE)]
        assert len(banner) == 1 and ct.ATTRIBUTION_LINE not in banner[0].value
        assert pl.ATTRIBUTION_FILE not in banner[0].value


def test_both_pages_show_the_pointer_to_the_attribution_file_in_their_fixed_block():
    for hosted in (False, True):
        block = notices_component(app.build_page(engine(hosted=hosted)))
        assert block.value == pl.notices_markdown() and pl.attribution_pointer() in block.value


def test_the_results_areas_are_styled_by_class_and_hidden_until_used():
    page = app.build_page(engine())
    by_class = {tuple(b.elem_classes): b for b in components(page, gr.Markdown) if b.elem_classes}
    assert by_class[("answer-card",)].visible is False and by_class[("stage-times",)].visible is False
    assert by_class[("answer-card",)].line_breaks is True  # the model's paragraphs and line breaks are kept
    for name in ("notice-box", "answer-card", "stage-times"):
        assert f".{name}" in app.APP_CSS


# --- the question encoder that stays loaded -----------------------------------------------------------------------------


def test_the_resident_encoder_uses_the_card_instruction_and_refuses_an_overlong_question():
    from navigator.embeddings.encoders import load_tokenizer

    try:
        load_tokenizer("medcpt-query")
    except Exception:  # noqa: BLE001 - any failure to find the files means they were never downloaded here
        pytest.skip("query-encoder files not downloaded (.hf_cache/)")
    calls = []

    class FakeEncoder:
        tokenizer = load_tokenizer("medcpt-query")

        def encode(self, inputs, batch_size):
            calls.append((inputs, batch_size))
            return np.ones((len(inputs), 3))

    encode = app.make_encode(FakeEncoder(), "medcpt-query")
    assert encode("insulin and glucose").tolist() == [1.0, 1.0, 1.0] and calls == [(["insulin and glucose"], 1)]
    with pytest.raises(SealError, match="card limit"):
        encode("word " * 200)


# --- it launches ---------------------------------------------------------------------------------------------------------


def test_the_page_launches_locally_without_a_public_link_and_serves_both_notices(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    page = app.build_page(engine())
    _, url, share_url = page.launch(**app.LAUNCH_OPTIONS, prevent_thread_lock=True, quiet=True)
    try:
        body = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
    finally:
        page.close()
    assert share_url is None and url.startswith("http://127.0.0.1:")
    assert ct.NON_DIAGNOSTIC_STATEMENT in body and ct.ATTRIBUTION_LINE in body


# --- the launch command ---------------------------------------------------------------------------------------------------


def run_main(monkeypatch, argv):
    """Run the launch command with the models and the server replaced; return (the mode asked for, launch options)."""
    from navigator.ui import __main__ as launcher

    seen = {}

    def fake_load(hosted):
        seen["hosted"] = hosted
        return engine(hosted)

    monkeypatch.setattr(app, "load_engine", fake_load)
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **options: seen.update(options=options))
    monkeypatch.delenv("SPACE_ID", raising=False)
    launcher.main(argv)
    return seen


def test_the_launch_command_is_local_only_and_never_public(monkeypatch):
    seen = run_main(monkeypatch, ["--port", "7999"])
    options = seen["options"]
    assert options["share"] is False and options["mcp_server"] is False and options["show_error"] is False
    assert options["server_name"] == "127.0.0.1" and options["server_port"] == 7999
    assert options["css"] == app.APP_CSS  # the page is started with its stylesheet


def test_the_hosted_flag_asks_for_the_hosted_mode_and_the_default_does_not(monkeypatch):
    assert run_main(monkeypatch, ["--hosted"])["hosted"] is True
    assert run_main(monkeypatch, [])["hosted"] is False


# --- a missing search key stops the start-up before any model work ---------------------------------------------------


def test_a_missing_search_key_stops_the_engine_before_the_weight_check_and_the_models(monkeypatch):
    from navigator.embeddings import weights

    def model_work(*args):
        raise AssertionError("model work began before the search key was checked")

    monkeypatch.delenv("PINECONE_API_KEY", raising=False)  # the real connect() then refuses, with its own message
    monkeypatch.setattr(weights, "verify", model_work)
    monkeypatch.setattr(weights, "snapshot_folder", model_work)
    with pytest.raises(SystemExit, match="PINECONE_API_KEY is not set"):
        app.load_engine(hosted=False)


def test_the_hosted_start_up_checks_the_search_key_before_downloading_the_models(monkeypatch):
    downloads = []
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.setattr(app, "download_models", lambda: downloads.append("download"))
    with pytest.raises(SystemExit, match="PINECONE_API_KEY is not set"):
        app.run_hosted(gpu=lambda f: f, launch=False)
    assert downloads == []


def test_the_engine_uses_the_client_it_is_given_and_makes_no_second_one(monkeypatch):
    # the hosted start-up makes the client before its downloads and hands it on; the engine must not connect again
    from navigator.retrieval import __main__ as retrieval_cli

    def no_second_client():
        raise AssertionError("connected a second time")

    monkeypatch.setattr(retrieval_cli, "connect", no_second_client)

    class Stop(Exception):
        pass

    from navigator.embeddings import weights

    def stop_at_models(*args):
        raise Stop  # the client step passed; stop before loading real models

    # both model steps stop the run: the folder lookup comes first, and in a fresh clone it finds no downloaded weights
    monkeypatch.setattr(weights, "snapshot_folder", stop_at_models)
    monkeypatch.setattr(weights, "verify", stop_at_models)
    with pytest.raises(Stop):
        app.load_engine(hosted=True, client=object())
