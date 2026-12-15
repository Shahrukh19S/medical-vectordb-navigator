"""The search page, drawn with Gradio. It computes nothing: every decision is a function in `page_logic.py`.

Gradio in four ideas (this file uses all four):
- A *component* is a control or a display: `gr.Textbox`, `gr.CheckboxGroup`, `gr.Slider`, `gr.Dropdown`,
  `gr.Button`, `gr.Markdown`. Each one has a value the reader can see or change.
- `gr.Blocks()` is the page: components created inside its `with` block are laid out in order (`gr.Row` puts
  some side by side).
- An *event* connects them: `button.click(fn, inputs=[...], outputs=...)` means "when clicked, call fn with the
  current values of these components, and show what it returns in that component". Here fn is one plain function.
- `launch()` starts a small web server and prints its address. It is local unless you ask for a public link
  (`share=True`), which this app never does.
"""

from __future__ import annotations

# functools.wraps: the timing wrapper keeps the wrapped function's name and signature (the host's GPU decorator reads them)
import functools

# time: how long each call spends inside a GPU window (printed to the host's log by the hosted start-up)
import time
from collections.abc import Callable
from typing import Any

# gradio: the page library (a pinned dependency; analytics are switched off below)
import gradio as gr

from navigator.retrieval import filters
from navigator.ui import page_logic as logic

TITLE = "Medical VectorDB Navigator"
ENCODER = "bge-m3"  # the question encoder chosen by the embedding comparison (its vectors fill the index)

# Styling, attached to components by their elem_classes. In Gradio 6 the stylesheet is given to `launch()`, not to
# Blocks, so LAUNCH_OPTIONS below carries it and every way of starting the page uses the same one.
APP_CSS = """
.notice-box { border-left: 6px solid #d97706; background: rgba(217, 119, 6, 0.14); border-radius: 8px;
  padding: 14px 18px; font-size: 1.05rem; line-height: 1.55; }
.notice-box strong { font-size: 1.15rem; }
.stage-times { background: rgba(99, 102, 241, 0.14); border: 1px solid rgba(99, 102, 241, 0.5); border-radius: 8px;
  padding: 8px 14px; white-space: nowrap; overflow-x: auto; }
.stage-times p, .stage-times strong { font-size: 1.1rem; font-weight: 700; margin: 0; }
.answer-card { border: 2px solid var(--color-accent); border-radius: 14px; background: var(--block-background-fill);
  padding: 18px 26px; box-shadow: 0 2px 12px rgba(0, 0, 0, 0.3); }
.answer-card h3 { margin: 0 0 10px; padding-bottom: 8px; font-size: 1.4rem; color: var(--color-accent);
  border-bottom: 1px solid var(--border-color-primary); }
.answer-card p { font-size: 1.12rem; line-height: 1.75; margin: 0 0 12px; }
.answer-card em { font-size: 0.95rem; opacity: 0.8; }
/* The "Cost and speed" tab: big orange section titles, slate table borders with a tinted header, green date labels. */
.ops-tab h4 { font-size: 1.8rem; font-weight: 700; color: #f97316; margin: 26px 0 12px; }
.ops-tab table, .ops-tab th, .ops-tab td { border: 1px solid #64748b !important; }
.ops-tab th { background: rgba(249, 115, 22, 0.14); }
.ops-tab .date-label { display: inline-block; padding: 0 8px; border-radius: 6px; font-weight: 600; white-space: nowrap;
  background: rgba(34, 197, 94, 0.18); border: 1px solid #22c55e; }
"""

# How the page is started, in one place: this computer only, never a public link, not offered to assistants as a
# tool, no tracebacks on screen, and the stylesheet above. The launch command and the launch test both read it.
LAUNCH_OPTIONS = {
    "server_name": "127.0.0.1",
    "share": False,
    "mcp_server": False,
    "show_error": False,
    "css": APP_CSS,
}


def launch_options(hosted: bool) -> dict[str, Any]:
    """The start-up options for `launch()`: the local ones, or, on a host, the same without a fixed address.

    On a host the platform decides which address and port the page listens on (it sets them itself), and the page
    would be unreachable if it were pinned to this computer's loopback address. Server-side rendering is switched
    off explicitly so the hosted page is drawn exactly as the local one is (it is on by default on Spaces).
    """
    options = dict(LAUNCH_OPTIONS)
    if hosted:
        del options["server_name"]
        options["ssr_mode"] = False
    return options


SEARCH_TAB_LABEL = "Search"


def _search_ui(engine: logic.Engine):
    """The search controls and the results areas. Returns what the events need: (controls, button, question box, outputs)."""
    vocab = engine.vocab
    low, high = vocab.years
    question = gr.Textbox(label="Your question", lines=2, placeholder="What does the evidence say about ...?")
    with gr.Row():
        topics = gr.CheckboxGroup(choices=logic.labelled(vocab.topics), label="Topic")
        study_types = gr.CheckboxGroup(choices=logic.labelled(vocab.study_types), label=logic.STUDY_TYPE_LABEL)
    with gr.Row():
        year_from = gr.Slider(minimum=low, maximum=high, step=1, value=low, label="From year")
        year_to = gr.Slider(minimum=low, maximum=high, step=1, value=high, label="To year")
    journals = gr.Dropdown(
        choices=list(vocab.journals), multiselect=True, filterable=True, label="Journals (type to search)"
    )
    controls = [question, topics, study_types, year_from, year_to, journals]
    if not engine.hosted:  # the written answer exists only where the reader's own keys are used
        controls.append(gr.Checkbox(label="Also write a cited answer (uses your own model keys)", value=False))
    search = gr.Button("Search", variant="primary")
    # The results areas, top to bottom. The answer card and the time line are hidden until there is something
    # to show; line_breaks keeps the answer's paragraphs as the model wrote them.
    answer = gr.Markdown(visible=False, elem_classes=["answer-card"], line_breaks=True)
    passages = gr.Markdown(value=logic.initial_view().passages)
    times = gr.Markdown(visible=False, elem_classes=["stage-times"])
    return controls, search, question, [answer, passages, times]


def build_page(engine: logic.Engine) -> gr.Blocks:
    """The page for this engine.

    The hosted page is exactly the search controls and results, with no tabs and no control for a written answer. The
    local page puts the same search in a "Search" tab beside two read-only tabs, "Cost and speed" and "What we
    measured", built the same way (plain-text sections from committed records, one stylesheet class). Gradio basics: a
    `gr.Tabs()` holds `gr.Tab("label")` sections and the components created inside a tab belong to it. The notices are
    created AFTER the tabs, outside them, so they sit under whichever tab is open.
    """
    with gr.Blocks(title=TITLE, analytics_enabled=False) as page:
        gr.Markdown(f"# {TITLE}")
        gr.Markdown(logic.HOSTED_NOTICE if engine.hosted else logic.LOCAL_NOTICE)
        if engine.hosted:
            controls, search, question, outputs = _search_ui(engine)
        else:
            # Imported only here: the hosted page never reaches these lines and the Space bundle excludes both packages.
            from navigator.evaluation import results_tab
            from navigator.operations import dashboard

            with gr.Tabs():
                with gr.Tab(SEARCH_TAB_LABEL):
                    controls, search, question, outputs = _search_ui(engine)
                with gr.Tab(dashboard.TAB_LABEL):
                    for section in dashboard.sections():
                        gr.Markdown(section, elem_classes=["ops-tab"])
                # The results tab is built like the Cost and speed tab and styled by the same class.
                with gr.Tab(results_tab.TAB_LABEL):
                    for section in results_tab.sections():
                        gr.Markdown(section, elem_classes=["ops-tab"])
        # The notices: a fixed block. It is deliberately not an output of any event, so no search can change it.
        gr.Markdown(logic.notices_markdown(), elem_classes=["notice-box"])

        def on_search(*values):
            views = logic.run_search(engine, *values)
            # gr.update(...) changes a component's value and visibility; a plain string just sets the value
            return (
                gr.update(value=views.answer, visible=bool(views.answer)),
                views.passages,
                gr.update(value=views.times, visible=bool(views.times)),
            )

        # concurrency_id: both triggers share one lane, so only one search uses the models at a time
        # api_name=False: no public API endpoint is created for the event
        search.click(on_search, controls, outputs, concurrency_id="search", concurrency_limit=1, api_name=False)
        question.submit(on_search, controls, outputs, concurrency_id="search", concurrency_limit=1, api_name=False)
    return page


def make_encode(encoder, key: str):
    """question text -> its vector, using an encoder that stays loaded (the weights were verified once at start)."""
    from navigator.embeddings.encoders import query_input
    from navigator.embeddings.score import check_query_lengths

    def encode(text: str):
        inputs = [query_input(key, text)]
        check_query_lengths(key, encoder.tokenizer, inputs)
        return encoder.encode(inputs, 1)[0]

    return encode


def timed_gpu_call(function: Callable, label: str) -> Callable:
    """`function`, printing one line per call with the seconds spent inside it (never the call's arguments).

    On the host these lines land in the Space's log, which is how the GPU time per search is read: the page's own
    stage times are wall time and include the wait to get a GPU. The label names the stage, nothing else.
    """

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            print(f"gpu_call stage={label} seconds={time.perf_counter() - started:.2f}", flush=True)

    return wrapper


def gpu_encode(encode: Callable, gpu: Callable) -> Callable:
    """The question encoder run inside a GPU window. `gpu` is the host's decorator (`spaces.GPU`); it does nothing
    off the host, so the same code serves tests and the local page."""
    return gpu(timed_gpu_call(encode, "encode"))


def gpu_reranker(reranker: Any, gpu: Callable) -> Any:
    """The reranker with its scoring run inside a GPU window and its warm-up switched off; returns the same object.

    `rerank` calls `self.score`, so replacing `score` on the instance is enough. The warm-up (one throwaway pair,
    which would run outside any GPU window on the host) is skipped: the host gives a GPU per call, so there is no
    first-call set-up to move out of the timed stage.
    """
    reranker.score = gpu(timed_gpu_call(reranker.score, "rerank"))
    reranker.warm = lambda: None
    return reranker


def load_engine(hosted: bool, gpu: Callable | None = None, client: Any = None) -> logic.Engine:
    """Load the models once and connect to the index. Slow (a few seconds) and needs the GPU and the search key.

    The search client is made FIRST: making it reads the search key and stops with a plain message when the key is
    missing, so that mistake shows at once instead of after the models load. Making the client contacts nothing.
    `client` is given when the caller already made it (the hosted start-up does, before its downloads).
    `gpu` is given only on the host: the host's GPU decorator, applied to the encode and rerank calls before the
    reranker's warm-up would run (see `gpu_reranker`).
    """
    from navigator import retrieval as cfg
    from navigator.embeddings import CONTESTANTS
    from navigator.embeddings.encoders import Encoder
    from navigator.embeddings.weights import snapshot_folder, verify
    from navigator.retrieval import hybrid_pipeline
    from navigator.retrieval import index as retrieval_index
    from navigator.retrieval.__main__ import chosen_setup, connect, load_number
    from navigator.retrieval.rerankers import Reranker

    client = client or connect()  # before any model work: a missing search key stops here, in seconds
    key = CONTESTANTS[ENCODER][1]
    verify(snapshot_folder(key), key)  # hash the 2.2 GB weight file once, at start (not on every question)
    encoder = Encoder(key)
    setup = chosen_setup()
    reranker = Reranker(hybrid_pipeline.SETUPS[setup])
    encode = make_encode(encoder, key)
    if gpu is not None:
        reranker, encode = gpu_reranker(reranker, gpu), gpu_encode(encode, gpu)
    reranker.warm()  # a no-op once the reranker is GPU-wrapped

    def make_chain():
        from navigator.generation import providers

        return providers.ProviderChain()

    return logic.Engine(
        ix=client.index(name=cfg.INDEX_NAME),
        encode=encode,
        number=load_number(),
        reranker=reranker,
        setup=setup,
        vocab=filters.vocabulary(filters.load_articles(retrieval_index.ROOT / retrieval_index.MANIFEST_FILE)),
        hosted=hosted,
        cap=logic.make_cap(hosted),
        answer_fn=logic.answer_fn_for(hosted, make_chain),
    )


def download_models() -> None:
    """Fetch the weights the page uses at their pinned revisions into the project cache (hashes are checked after).

    The host's disk starts empty at every cold start, so the hosted start-up downloads before it loads.
    """
    from navigator.embeddings import CONTESTANTS, weights
    from navigator.retrieval import rerankers

    weights.download(CONTESTANTS[ENCODER][1])
    rerankers.download()


def run_hosted(gpu: Callable, launch: bool = True) -> gr.Blocks:
    """The hosted start-up: download, verify and load the models, build the page, launch it.

    The Space's `app.py` calls this once at module level (the host runs that file as a script). `gpu` is the host's
    decorator, `spaces.GPU`. `launch=False` stops before the launch (a test builds the page without a server).
    """
    from navigator.retrieval.__main__ import connect

    client = connect()  # first: a missing search key stops the start-up before the downloads, not after
    download_models()
    page = build_page(load_engine(hosted=True, gpu=gpu, client=client))
    if launch:
        page.launch(**launch_options(hosted=True))
    return page
