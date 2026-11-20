"""Page logic: everything the search page does, as plain functions a test can call without a server.

The page file (`app.py`) only draws components and connects them to these functions. Keeping the work here has
three payoffs: tests need no browser, no GPU and no network (the engine's parts are injected), the local page and
the hosted page run exactly the same code, and the two rules that must hold are enforced in one place:

1. The non-diagnostic statement and the attribution line are a fixed block of the page (`notices_markdown`): no
   search result, message or error can replace or empty it, so every view of the page carries both. The search
   returns `Views` (answer, passages, time line) and never contains the notices itself, so they cannot be shown twice.
2. The hosted page has no written-answer path at all: in hosted mode the engine has no answer function, and the
   page builds no control for one. A reader's keys are never handled, because nothing there uses a key but ours
   (the search service key, kept as a secret on the host).

Gradio concepts used by the page that calls this module (explained in the docstring of `app.py`): Blocks,
components, events.
"""

from __future__ import annotations

# datetime: the daily limit counts per UTC day
import datetime

# html: titles and passages come from article text, so they are escaped before the page renders them as Markdown
import html

# os: whether the app runs on the host's platform (the host sets SPACE_ID)
import os

# threading.Lock: several readers can search at once; the daily counter must not lose a count
import threading

# Mapping: the environment, injectable so a test can supply its own
from collections.abc import Callable, Mapping

# dataclass: the engine is a small bundle of already-loaded parts
from dataclasses import dataclass

# typing.Any: injectable parts (the real index and models, or fakes in tests)
from typing import Any

from navigator.retrieval import citations, filters

# The hosted page answers at most this many searches a day, all readers together. Sized from the measured size of
# what one search fetches (about 92 KB, at most 108 KB, over 5 questions): 100 searches a day is at most about
# 11 MB a day, about a third of the free plan's 1 GB monthly return limit, which leaves room for testing.
HOSTED_DAILY_CAP = 100
MAX_QUESTION_CHARS = 500  # bounds the work one search can ask of the models
PAGE_EXCERPT_CHARACTERS = 600  # how much of each passage the page shows
HOSTED_NOTICE = (
    "Hosted demo: search and citations only. Written answers are available when you run the app yourself "
    "with your own keys."
)
LOCAL_NOTICE = "Running locally. A written answer, if you ask for one, uses the keys in your own settings."
INTRO = "Ask a question about type 2 diabetes or fatty liver disease. You get the passages that answer it, with their sources."
STUDY_TYPE_LABEL = "Publication type"  # what the filter is called on the page (an "Unspecified" group exists)


class PageError(Exception):
    """A reader's input cannot be searched; the message is shown to them as written."""


class CapReached(Exception):
    """The hosted page's searches for today are used up."""


# --- what the page shows ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Views:
    """The three results areas of the page. An empty string hides that area (no answer asked for, no timing)."""

    passages: str = ""  # the cited passages, or a plain message (an error, a limit, nothing found)
    times: str = ""  # one line: how long each stage took
    answer: str = ""  # the written answer (local page only)


def notices_markdown() -> str:
    """The two notices as the fixed block of the page: the statement first and bold, the attribution under it."""
    return f"**{citations.NON_DIAGNOSTIC_STATEMENT}**  \n{citations.ATTRIBUTION_LINE}"


def initial_view() -> Views:
    """What the results area shows before any search."""
    return Views(passages=INTRO)


def message_view(text: str) -> Views:
    """A plain message (an error, a limit, nothing found) as a view."""
    return Views(passages=f"**{html.escape(text, quote=False)}**")


# --- the mode and the daily limit -------------------------------------------------------------------------------------


def is_hosted(env: Mapping[str, str] = os.environ) -> bool:
    """True on the host's platform (it sets SPACE_ID) or when asked for explicitly (NAVIGATOR_HOSTED=1)."""
    return bool(env.get("SPACE_ID")) or env.get("NAVIGATOR_HOSTED") == "1"


class DailyCap:
    """A shared counter of searches per UTC day; `limit=None` means no limit (the local page)."""

    def __init__(
        self,
        limit: int | None,
        today: Callable[[], datetime.date] = lambda: datetime.datetime.now(datetime.UTC).date(),
    ) -> None:
        self.limit = limit
        self._today = today
        self._day = today()
        self._count = 0
        self._lock = threading.Lock()

    def take(self) -> None:
        """Count one search, or raise CapReached when today's are used up."""
        with self._lock:
            if self._today() != self._day:
                self._day, self._count = self._today(), 0
            if self.limit is not None and self._count >= self.limit:
                raise CapReached
            self._count += 1


def make_cap(hosted: bool) -> DailyCap:
    """The hosted page gets the daily limit; the local page, which uses the reader's own services, gets none."""
    return DailyCap(HOSTED_DAILY_CAP if hosted else None)


@dataclass
class Engine:
    """The loaded parts a search needs. `answer_fn` is None on the hosted page: there is no answer path to reach."""

    ix: Any  # the hosted index handle
    encode: Callable[[str], Any]  # question text -> its vector (the encoder stays loaded)
    number: dict[str, int]  # the keyword vocabulary (word -> position)
    reranker: Any  # the loaded reranker (stays loaded)
    setup: str  # the pipeline chosen under the seal
    vocab: filters.Vocabulary
    hosted: bool
    cap: DailyCap
    answer_fn: Callable[[str, list], str] | None = None


# --- the filters ------------------------------------------------------------------------------------------------------


def pretty(value: str) -> str:
    """'meta-analysis-or-systematic-review' -> 'Meta analysis or systematic review' (the label a reader sees)."""
    return value.replace("-", " ").capitalize()


def labelled(values: tuple[str, ...]) -> list[tuple[str, str]]:
    """(label, value) pairs for a checkbox group: readers see the label, the filter gets the stored value."""
    return [(pretty(v), v) for v in values]


def make_filter(
    vocab: filters.Vocabulary,
    topics: list[str] | None,
    study_types: list[str] | None,
    year_from: float | None,
    year_to: float | None,
    journals: list[str] | None,
) -> filters.Filter:
    """A Filter from the page's controls. A year slider left at its end means no limit on that side.

    Raises:
        PageError: a value the corpus does not contain, or a range that starts after it ends.
    """
    low, high = vocab.years
    year_min = int(year_from) if year_from is not None and int(year_from) > low else None
    year_max = int(year_to) if year_to is not None and int(year_to) < high else None
    try:
        return filters.build(
            vocab,
            topics=topics or [],
            study_types=study_types or [],
            year_min=year_min,
            year_max=year_max,
            journals=journals or [],
        )
    except filters.FilterError as error:
        raise PageError(str(error)) from error


def clean_question(question: str | None) -> str:
    """The question trimmed; refuses an empty one or one too long to be a genuine question."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise PageError("Type a question first.")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise PageError(f"The question is {len(cleaned)} characters; the limit is {MAX_QUESTION_CHARS}.")
    return cleaned


# --- rendering --------------------------------------------------------------------------------------------------------


def escape(text: str) -> str:
    """Article text shown as plain words: angle brackets and ampersands are escaped, never rendered as markup."""
    return html.escape(text, quote=False)


def safe_link(url: str) -> str | None:
    """The url if it is a plain https link, else None (a stored value is never trusted to be a link)."""
    return url if url.startswith("https://") and " " not in url and ")" not in url else None


def strip_header(text: str) -> str:
    """The passage without its header (the article title and section lines the index stores in front of the body).

    The stored passage is the header, a blank line, then the body, and a header never holds a blank line, so the
    first blank line is the exact boundary. The citation above the excerpt already names the article and section.
    """
    _, separator, body = text.partition("\n\n")
    return body if separator and body.strip() else text


def render_times(steps: list) -> str:
    """The stage times as one line."""
    return "**Time per stage (s):** " + " · ".join(f"{s.name} {s.seconds:.2f}" for s in steps)


def render_passages(passages: list[tuple[citations.Citation, str]]) -> str:
    """The cited passages as Markdown: a citation line, then the start of the passage's body, for each."""
    lines = [f"### The {len(passages)} best passages"]
    for rank, (cite, text) in enumerate(passages, start=1):
        ids = f"PMID {cite.pmid} · {cite.pmcid}" if cite.pmid else cite.pmcid
        link = safe_link(cite.url)
        source = f" · [source]({link})" if link else ""
        lines.append(
            f"**{rank}. {escape(cite.title)}**  \n"
            f"{escape(cite.journal)} ({cite.year}) · {ids} · section: {escape(cite.section)} · "
            f"characters {cite.start} to {cite.end} · {escape(cite.licence)}{source}"
        )
        excerpt = " ".join(strip_header(text).split())[:PAGE_EXCERPT_CHARACTERS]
        lines.append(f"> {escape(excerpt)}...")
    return "\n\n".join(lines)


# --- the search -------------------------------------------------------------------------------------------------------


def run_search(
    engine: Engine,
    question: str | None,
    topics: list[str] | None = None,
    study_types: list[str] | None = None,
    year_from: float | None = None,
    year_to: float | None = None,
    journals: list[str] | None = None,
    want_answer: bool = False,
) -> Views:
    """One search from the page's controls to what the page shows. Never raises: every failure is a message.

    `want_answer` is honoured only when the engine has an answer function (the local page); the hosted engine has none.
    """
    try:
        cleaned = clean_question(question)
        flt = make_filter(engine.vocab, topics, study_types, year_from, year_to, journals)
        if engine.hosted:
            engine.cap.take()
    except PageError as error:
        return message_view(str(error))
    except CapReached:
        return message_view("Today's searches on this demo are used up. Try again tomorrow, or run the app yourself.")
    try:
        result = citations.cited_search(
            cleaned,
            engine.setup,
            engine.ix,
            engine.encode,
            engine.number,
            lambda key: citations.Resident(engine.reranker),
            first_stage=filters.first_stage_for(flt),
        )
    except Exception:  # noqa: BLE001 - a page must never show a traceback or a setting, so any failure is a message
        return message_view("The search did not complete. Please try again.")
    if not result.passages:
        return message_view(f"{filters.NO_MATCH} Try removing a filter.")
    answer = ""
    if want_answer and engine.answer_fn is not None:
        answer = engine.answer_fn(cleaned, result.passages)
    return Views(passages=render_passages(result.passages), times=render_times(result.steps), answer=answer)


def answer_fn_for(hosted: bool, make_chain: Callable[[], Any]) -> Callable[[str, list], str] | None:
    """None on the hosted page (no answer path exists there); the local page's answer function otherwise.

    `make_chain` is called only for the local page, so the hosted page never builds a provider chain.
    """
    return None if hosted else build_answer_fn(make_chain())


def build_answer_fn(chain: Any) -> Callable[[str, list], str]:
    """The local page's answer function: the provider chain writes a cited answer from the passages, labelled by model.

    Imported lazily: the hosted page never builds this, so it never needs the answer code or its libraries.
    """
    from navigator.generation import prompt, providers

    def answer(question: str, passages: list) -> str:
        try:
            generation = chain.generate(prompt.build_messages(question, passages))
        except providers.ProvidersExhausted:
            return "### No answer\n\nNo answer model replied. The passages below are still the evidence found."
        outcome = prompt.classify(generation.text, len(passages))
        return answer_markdown(outcome.kind, generation.text, generation.model, generation.fell_back, outcome.invalid)

    return answer


# What the answer card's heading says for each way a reply can end (the kinds the answer prompt sorts replies into).
ANSWER_HEADINGS = {
    "answer": "Cited answer",
    "invalid_citation": "Answer that cites a passage number that was not given",
    "uncited": "Answer without citations",
    "not_supported": "The passages do not answer this question",
    "did_not_follow": "The model did not follow the answer format",
    "fixed_sentence_with_extra": "Answer with extra text beyond the fixed sentence",
}


def answer_markdown(kind: str, text: str, model: str, fell_back: bool, invalid: list[int]) -> str:
    """The answer card's Markdown: a heading by outcome, who wrote it, then the text with its paragraphs kept."""
    heading = ANSWER_HEADINGS.get(kind, pretty(kind))
    writer = f"{model} (fallback model)" if fell_back else model
    lines = [
        f"### {heading}",
        f"*Written by {escape(writer)} from the passages below. The numbers in square brackets point to them.*",
        escape(text.strip()),
    ]
    if invalid:
        lines.append(f"*Check these numbers: {', '.join(str(n) for n in invalid)} are not among the passages.*")
    return "\n\n".join(lines)
