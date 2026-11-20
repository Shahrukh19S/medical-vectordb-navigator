"""Tests for what the page shows: the stripped passage header, the time line, and the answer card's text.

Offline. The header test also reads the real chunks file: the claim "the first blank line ends the header" is a fact
about the data, so it is checked on all of it, not on a made-up example.
"""

# json: the real chunks file
import json

import pytest
from test_retrieval_filter_checks import FilteringIndex
from test_ui_page_logic import engine

from navigator.answer_key.bm25 import passage
from navigator.retrieval import citations as ct
from navigator.retrieval import index
from navigator.ui import page_logic as pl

# --- the passage header is not repeated under the citation ------------------------------------------------------------


def test_the_header_is_removed_and_the_body_paragraphs_are_kept():
    text = "A study of insulin\nIntroduction\n\nFirst paragraph.\n\nSecond paragraph."
    assert pl.strip_header(text) == "First paragraph.\n\nSecond paragraph."


@pytest.mark.parametrize("text", ["no blank line at all", "Title\nIntroduction\n\n", "Title\nIntroduction\n\n   "])
def test_a_text_without_a_body_after_a_header_is_left_alone(text):
    assert pl.strip_header(text) == text


@pytest.mark.skipif(
    not (index.ROOT / index.CHUNKS_FILE).is_file(),
    reason="frozen chunks not present (a fresh clone before the data steps)",
)
def test_on_every_real_chunk_the_first_blank_line_is_exactly_the_end_of_the_header():
    checked = 0
    with (index.ROOT / index.CHUNKS_FILE).open(encoding="utf-8") as handle:
        for line in handle:
            chunk = json.loads(line)
            stored = passage(chunk)
            assert stored.partition("\n\n")[0] == chunk["header"]
            assert pl.strip_header(stored) == chunk["body"]
            checked += 1
    assert checked == 12364


def test_the_page_shows_the_title_once_in_the_citation_and_not_again_in_the_excerpt():
    class WithHeader(FilteringIndex):
        def fetch(self, namespace, ids, include_fields):
            reply = super().fetch(namespace, ids, include_fields)
            for doc in reply.documents.values():
                doc["title"] = "A study of insulin"
                doc[ct.cfg.TEXT_FIELD] = "A study of insulin\nIntroduction\n\nThe body sentence."
            return reply

    views = pl.run_search(engine(ix=WithHeader()), "a question")
    # each of the five citations names the title once; none of the excerpts repeat it
    assert views.passages.count("A study of insulin") == 5 and "The body sentence." in views.passages


# --- the parts of a search ----------------------------------------------------------------------------------------------


def test_the_time_line_is_one_line_apart_from_the_passages():
    views = pl.run_search(engine(), "a question")
    assert "\n" not in views.times and views.times.startswith("**Time per stage (s):** encode ")
    assert "Time per stage" not in views.passages


def test_the_answer_is_its_own_part_and_is_empty_unless_asked_for():
    local = engine(answer_fn=lambda question, passages: "### Cited answer\n\nthe written text")
    asked = pl.run_search(local, "a question", want_answer=True)
    assert asked.answer.startswith("### Cited answer") and "the written text" not in asked.passages
    assert pl.run_search(local, "a question").answer == ""


def test_a_message_has_no_time_line_and_no_answer():
    views = pl.run_search(engine(), "   ")
    assert views.times == "" and views.answer == "" and "Type a question first." in views.passages


# --- the answer card's text ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind, heading", list(pl.ANSWER_HEADINGS.items()))
def test_each_kind_of_reply_has_its_own_heading(kind, heading):
    card = pl.answer_markdown(kind, "text", "model-x", False, [])
    assert card.startswith(f"### {heading}")


def test_the_card_names_the_writer_marks_a_fallback_keeps_paragraphs_and_escapes_markup():
    card = pl.answer_markdown("answer", "Para one [1].\n\nPara two <b>[2]</b>.", "model-x", True, [])
    assert "Written by model-x (fallback model)" in card
    assert "Para one [1].\n\nPara two &lt;b&gt;[2]&lt;/b&gt;." in card


def test_numbers_that_are_not_among_the_passages_are_called_out():
    card = pl.answer_markdown("invalid_citation", "text [7]", "model-x", False, [7])
    assert "Check these numbers: 7 are not among the passages." in card
    assert "Check these numbers" not in pl.answer_markdown("answer", "text [1]", "model-x", False, [])


def test_every_kind_the_answer_prompt_can_return_has_a_heading():
    from navigator.generation import prompt

    assert set(prompt.KINDS) == set(pl.ANSWER_HEADINGS)
