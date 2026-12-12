"""Tests for navigator/evaluation/results_tab.py and the "What we measured" tab in navigator/ui/app.py.

Offline. Every number the tab shows is checked against the committed record it comes from (the records are tracked, so
these run in a fresh clone too). The held-out section is checked now, before the opening, against a small synthetic
held-out record of the shape the opening will write. Missing and malformed records must become a message inside their own
section, never an error on the page. The page tests reuse the fakes the Cost and speed tab tests use.
"""

# ast: read app.py's source to check where the evaluation import sits; copy/json/re: synthetic records and text checks
import ast
import copy
import json
import re

import gradio as gr
import pytest
from test_ui_app import engine

import navigator
from navigator.embeddings.build import FRAMING
from navigator.evaluation import __main__ as commands
from navigator.evaluation import results_tab as tab
from navigator.ui import app
from navigator.ui import page_logic as logic

ROOT = navigator.PROJECT_ROOT


def record(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def built():
    """The six sections from the real records, built once (the answer section reads the key and passages)."""
    return tab.sections()


@pytest.fixture(scope="module")
def summary():
    return commands.report_numbers(record(tab.ANSWERS_MAIN), record(tab.GRADES_MAIN), ROOT)


# --- every number against its record ------------------------------------------------------------------------------------


def test_the_key_section_shows_the_key_report_counts(built):
    report, text = record(tab.KEY_REPORT), built[0]
    files, rates = report["key_files"], report["checkers"]["catch_rates"]
    assert f"Drafted: {report['drafting']['sampled_150']['items']} questions" in text
    for group in ("main", "heldout", "extension"):
        assert f": {files[group]['count']}." in text
    assert f"ChatGPT caught {rates['chatgpt']['plants_caught']} of 10" in text
    assert f"DeepSeek {rates['deepseek']['plants_caught']} of 10" in text
    assert f"caught {rates['whole_corpus_reviewer_flag']['plants_caught']} of 10" in text
    assert f"{len(report['replacements']['replaced'])} questions failed and were replaced" in text


def test_the_embedding_section_shows_each_system_and_the_rule(built):
    scores, text = record(tab.EMBEDDING_SCORES), built[1]
    for key in tab.EMBEDDING_ORDER:
        s = scores["summaries"][key]
        assert (
            tab._row(tab._name(key), f"{s['primary_hit_count']} of {s['questions']}", f"{s['mrr_value']:.3f}") in text
        )
    assert "; ".join(scores["winner"]["steps"]) in text
    assert f"McNemar p {scores['comparisons']['primary_mcnemar_p']:.2f}" in text
    assert f"it was {scores['comparisons']['trigger']['half_width']}" in text


def test_the_pipeline_section_shows_each_setup_with_its_interval_and_the_rule(built):
    scores, text = record(tab.RETRIEVAL_SCORES), built[2]
    for key in tab.PIPELINE_ORDER:
        s = scores["summaries"][key]
        low, high = s["primary_wilson_95"]
        assert f"{s['primary_hit_count']} of {s['questions']} ({low:.3f} to {high:.3f})" in text
    assert "; ".join(scores["winner"]["steps"]) in text
    assert f"{scores['median_seconds_per_question'][scores['winner']['winner']]:.2f} seconds" in text


def test_the_answer_section_shows_the_report_numbers(built, summary):
    text = built[3]
    yes, recall, relevance = summary["correctness"]["yes"], summary["context_recall"], summary["relevance"]
    assert f"(correctness): {yes['count']} of {yes['n']} ({yes['low']:.3f} to {yes['high']:.3f})" in text
    assert f"(context recall): {recall['count']} of {recall['n']}" in text
    assert f"decided by code {recall['decided_by_code']}, by the judge {recall['decided_by_judge']}" in text
    assert f"(relevance): {relevance['count']} of {relevance['n']}" in text
    assert f"{summary['faithfulness']['mean']:.3f} (bootstrap" in text
    assert f"Refusals (counted apart, on none of the four measures): {summary['refusals']['count']}" in text
    noise = summary["noise"]["faithfulness"]
    assert f"faithfulness {noise['not_all_equal']} of {noise['answers']}" in text
    check = summary["number_check"]
    if check is None:  # a fresh clone has no frozen passages
        assert "Number check: not shown here" in text
    else:
        assert f"{check['number_stated']} of {check['answers_with_a_number']} answers" in text
        assert ", ".join(check["differs_from_judge"]) in text


def test_the_answer_section_keeps_refusals_out_of_recall(built, summary):
    answered = summary["answers"] - summary["refusals"]["count"]
    assert summary["context_recall"]["n"] == answered
    assert f"{summary['context_recall']['count']} of {answered}" in built[3]


def test_the_trust_section_shows_the_audition_and_the_review(built):
    selection, review, text = record(tab.JUDGE_SELECTION), record(tab.REVIEW), built[5]
    chosen = selection["candidates"][selection["winner"]]
    assert f"caught {chosen['rung1_caught']['count']} of {chosen['rung1_caught']['of']}" in text
    assert f"{chosen['rung4_agreement']['matches']} of {chosen['rung4_agreement']['of']} comparisons" in text
    for metric in ("correctness", "faithfulness"):
        a = review["agreement"][metric]
        assert f"{metric}: {a['agree']} of {a['reviewed']} ({a['outcome']})" in text
        assert f"on the random answers {a['random_agree']} of {a['random_reviewed']}" in text
    assert f"{review['sizes']['flagged_reviewed']} flagged and {review['sizes']['fine_reviewed']} drawn" in text
    assert ", ".join(sorted(selection["candidates"])) in text and "items twice" in text
    assert tab.PICKED_BY[selection["decided_by"]] in text and "rung" not in text  # the rule's inner step names stay out
    assert "Departures" not in text  # the departures are read in the pre-registration itself, never shown here


def test_the_trust_section_points_to_the_pre_registration_and_does_not_repeat_its_disclosures(built):
    text = built[5]
    assert tab.PREREGISTRATION_NOTE in text and f"<code>{tab.PREREGISTRATION}</code>" in tab.PREREGISTRATION_NOTE
    assert 'class="stage-times"' in tab.PREREGISTRATION_NOTE  # the search page's indigo note box, no new styling
    assert (ROOT / tab.PREREGISTRATION).exists()  # the pointer names a file that is there
    # Lines from both parts' disclosures (part 1, part 2) must not appear in the tab.
    assert "Refusal handling is barely auditioned" not in text and "metformin and cardiovascular risk" not in text
    assert "Disclosures" not in text


def test_the_note_points_to_the_departures_and_the_tab_repeats_none_of_them(built):
    # The note says the departures and plain-word notes close the same file; none of their lines appears in the tab.
    assert "every departure from those rules and a few notes in plain words" in tab.PREREGISTRATION_NOTE
    doc = (ROOT / tab.PREREGISTRATION).read_text(encoding="utf-8")
    appendix = doc[doc.index("## Departures") :] if "## Departures" in doc else ""
    tab_text = "\n".join(built)
    lines = [line.strip("- ").strip() for line in appendix.splitlines() if line.startswith("- ")]
    assert all(line not in tab_text for line in lines)


# --- the held-out section, before and after the opening ------------------------------------------------------------------


def heldout_record(summary):
    """A synthetic held-out record of the shape the opening writes (numbers chosen to differ from main's)."""
    held = copy.deepcopy(summary)
    held["answers"] = 20
    held["correctness"]["yes"].update(count=17, n=19)
    held["relevance"].update(count=18, n=19)
    held["context_recall"].update(count=16, n=19)
    held["faithfulness"]["mean"] = 0.912
    held["refusals"]["count"] = 1
    return {
        "schema": tab.HELDOUT_SCHEMA,
        "retrieval": {"setup": "hybrid+medcpt-cross", "hit_count": 18, "questions": 20},
        "summary": held,
        "flagged_count": 4,
    }


def test_each_answer_line_shows_its_own_count_and_total(summary):
    # On the real records count and total are equal (83 of 83), so a line that printed the total twice would pass the
    # checks above; these synthetic figures all differ, so each count must come from its own field.
    lines = "\n".join(tab._answer_lines(heldout_record(summary)["summary"]))
    assert "(correctness): 17 of 19" in lines and "(relevance): 18 of 19" in lines
    assert (
        "(context recall): 16 of 19" in lines and "Refusals (counted apart, on none of the four measures): 1" in lines
    )


def test_the_held_out_section_says_not_opened_yet_before_the_opening(summary):
    # Built with no held-out record, as before the opening (the real record now exists, so the real tab cannot show this).
    main_retrieval = record(tab.RETRIEVAL_SCORES)["summaries"]["hybrid+medcpt-cross"]
    assert "Not opened yet." in tab.heldout_section(None, summary, main_retrieval)


def test_the_real_held_out_section_shows_the_written_record(built):
    # Each held-out figure on the real tab is read from results/evaluation_heldout.json; it is skipped in a fresh clone
    # only if that record is absent.
    path = ROOT / tab.HELDOUT
    if not path.exists():
        pytest.skip("no held-out record: the held-out key has not been opened")
    held = record(tab.HELDOUT)
    text = built[4]
    assert "Not opened yet." not in text
    hits = held["retrieval"]["hit_count"]
    assert f"| Correct passage among the 5 handed on | 83 of 85 | {hits} of 20 |" in text
    correct = held["summary"]["correctness"]["yes"]
    assert f"| States the exact answer | 83 of 83 | {correct['count']} of {correct['n']} |" in text
    assert f"| Refusals | 2 | {held['summary']['refusals']['count']} |" in text
    assert f"flagged by the same rules as main: {held['flagged_count']} " in text


def test_the_held_out_section_sets_held_out_beside_main_with_no_claim_of_a_difference(summary):
    main_retrieval = record(tab.RETRIEVAL_SCORES)["summaries"]["hybrid+medcpt-cross"]
    text = tab.heldout_section(heldout_record(summary), summary, main_retrieval)
    assert tab._row("Measure", "Main", "Held-out") in text
    assert tab._row("Correct passage among the 5 handed on", "83 of 85", "18 of 20") in text
    assert "| States the exact answer | 83 of 83 | 17 of 19 |" in text
    assert "| Faithfulness (mean) | 0.996 | 0.912 |" in text
    assert "flagged by the same rules as main: 4" in text
    # Shown side by side only: no column, test or wording that compares the two.
    assert all(line.count("|") == 4 for line in text.splitlines() if line.startswith("|"))
    assert not re.search(r"McNemar|significan|p value|interval|higher|lower|drop|gap", text, flags=re.IGNORECASE)


def test_a_held_out_record_of_another_shape_is_refused_into_a_message(tmp_path, summary):
    with pytest.raises(ValueError, match="not a held-out record"):
        tab.check_heldout({"schema": "something else"})
    assert "could not be read" in tab._safe(lambda: tab.heldout_section({"schema": "x"}, summary, {}), "held-out")


# --- missing and malformed records stay inside their own section ---------------------------------------------------------


def copy_records(root, names):
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())


def test_a_missing_record_becomes_a_message_and_the_other_sections_still_show(tmp_path):
    copy_records(tmp_path, [tab.KEY_REPORT, tab.RETRIEVAL_SCORES])  # no embedding scores, no evaluation records
    sections = tab.sections(tmp_path)
    assert len(sections) == 6
    assert sections[0].startswith("#### 1. The question key")
    assert sections[1] == "The embedding section has no record yet."
    assert sections[2].startswith("#### 3. Choosing the search pipeline")
    assert sections[3] == "The answer quality section has no record yet."


def test_a_malformed_record_becomes_a_message_in_its_own_section(tmp_path):
    copy_records(tmp_path, [tab.KEY_REPORT, tab.EMBEDDING_SCORES])
    broken = record(tab.EMBEDDING_SCORES)
    del broken["summaries"]["bm25"]
    (tmp_path / tab.EMBEDDING_SCORES).write_text(json.dumps(broken), encoding="utf-8")
    sections = tab.sections(tmp_path)
    assert sections[0].startswith("#### 1.")
    assert sections[1].startswith("The embedding section could not be read: KeyError")
    (tmp_path / tab.KEY_REPORT).write_text("not json", encoding="utf-8")
    assert tab.sections(tmp_path)[0].startswith("The question key section could not be read")


# --- public copy: dates labelled, no quality words, no framing words ------------------------------------------------------

QUALITY_WORDS = (
    r"\b(good|great|excellent|strong|impressive|poor|weak|best|worst|better|worse|outstanding|perfect|remarkable)\b"
)


def test_the_tab_text_has_no_quality_words_and_no_framing_words(built, summary):
    main_retrieval = record(tab.RETRIEVAL_SCORES)["summaries"]["hybrid+medcpt-cross"]
    text = "\n".join(built) + tab.heldout_section(heldout_record(summary), summary, main_retrieval)
    assert not re.findall(QUALITY_WORDS, text, flags=re.IGNORECASE)
    # The model name "BGE-M3" matches the framing pattern's M<number>; that exact name is allowed, nothing else is.
    assert not FRAMING.findall(text.replace("BGE-M3", ""))
    assert "BGE-M3" in text  # the allowance is used, so it cannot hide a different hit unnoticed


def test_every_date_is_a_green_label_inline_and_no_line_starts_with_one(built):
    for section in built:
        bare = re.sub(r'<span class="date-label">[^<]*</span>', "", section)
        assert not re.search(r"\d{4}-\d{2}-\d{2}", bare)
        assert not any(line.lstrip("|- ").startswith('<span class="date-label">') for line in section.splitlines())


# --- the page: the tab exists on the local page only, built like the Cost and speed tab ------------------------------------


def test_the_local_page_shows_the_tab_with_the_cost_and_speed_style():
    page = app.build_page(engine(hosted=False))
    tab_block = next(b for b in page.blocks.values() if isinstance(b, gr.Tab) and b.label == tab.TAB_LABEL)
    texts = [b for b in page.blocks.values() if isinstance(b, gr.Markdown) and b.parent is tab_block]
    assert len(texts) == 6 and all("ops-tab" in (b.elem_classes or []) for b in texts)


def test_the_hosted_page_never_shows_the_tab():
    page = app.build_page(engine(hosted=True))
    assert not any(tab.TAB_LABEL in str(getattr(b, "value", "") or "") for b in page.blocks.values())
    assert not any(isinstance(b, gr.Tab) for b in page.blocks.values())
    assert tab.TAB_LABEL == "What we measured" and logic.HOSTED_NOTICE not in "".join(tab.sections())


def test_the_evaluation_package_is_imported_only_inside_the_local_branch_of_build_page():
    tree = ast.parse((ROOT / "navigator/ui/app.py").read_text(encoding="utf-8"))
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("navigator.evaluation")
    ]
    assert len(imports) == 1
    build_page = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "build_page")
    hosted_check = next(
        n for n in ast.walk(build_page) if isinstance(n, ast.If) and ast.unparse(n.test) == "engine.hosted"
    )
    assert any(imports[0] is inner for stmt in hosted_check.orelse for inner in ast.walk(stmt))


def test_the_tab_and_the_report_command_get_their_numbers_from_one_function(built, summary):
    assert tab.main_summary(ROOT) == summary
