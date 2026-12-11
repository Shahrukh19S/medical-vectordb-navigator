"""Tests for navigator/operations/dashboard.py and the "Cost and speed" tab in navigator/ui/app.py.

Offline. The text builders are checked against the REAL committed measurement record (results/operations_cost_speed.json) and
against small synthetic records for the branches the real one does not take. The page tests build the page with the same
fakes the other page tests use: the hosted page must have no tabs at all, the local page three (Search, Cost and speed, and
What we measured, tested in test_evaluation_results_tab.py), and the notice block must stay
last and outside the tabs.
"""

# ast: read app.py's source to check where the operations import sits; copy/json: synthetic records from the real one
import ast
import copy
import json

import gradio as gr
import pytest
from test_ui_app import engine

import navigator
from navigator.operations import dashboard as dash
from navigator.operations import plan_limits as pl
from navigator.ui import app
from navigator.ui import page_logic as logic

RECORD_PATH = navigator.PROJECT_ROOT / "results" / "operations_cost_speed.json"
REAL = json.loads(RECORD_PATH.read_text(encoding="utf-8"))


def write_record(root, record):
    path = root / dash.RECORD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


# --- finding the record -------------------------------------------------------------------------------------------------


def test_no_record_means_none_and_the_tab_says_no_measurement_yet(tmp_path):
    assert dash.load_latest(tmp_path) is None
    (message,) = dash.sections(tmp_path)
    assert "No measurement yet" in message and "measure --record" in message


def test_the_real_record_loads():
    assert dash.load_latest()["questions"] == 85


def test_a_record_of_another_kind_is_refused_and_the_tab_says_it_could_not_be_read(tmp_path):
    write_record(tmp_path, {"schema": 99, "summary": {}})
    with pytest.raises(ValueError, match="not a cost-and-speed record"):
        dash.load_latest(tmp_path)
    (message,) = dash.sections(tmp_path)
    assert "could not be read" in message


def test_a_record_missing_a_field_is_reported_not_crashed_on(tmp_path):
    broken = copy.deepcopy(REAL)
    del broken["summary"]["lines"]
    write_record(tmp_path, broken)
    # the sections read the lines: the failure is a message in the tab, never an error on the page
    (message,) = dash.sections(tmp_path)
    assert "could not be read" in message


# --- what the real record shows -------------------------------------------------------------------------------------------


def sections():
    return dash.sections()


def test_there_are_seven_sections_in_the_promised_order():
    intro, terms, cost, speed, split, watch, notes = sections()
    assert intro.startswith("Measured with 85 searches") and REAL["date"] in intro
    assert "free plan (Hugging Face or Pinecone) nothing is billed" in intro and "older-generation 4 GiB GPU" in intro
    assert terms.startswith("#### Terms used")
    assert cost.startswith("#### What 1,000 searches cost") and speed.startswith("#### How long a search takes")
    assert split.startswith("#### Where the time goes") and watch.startswith("#### What to watch, and where")
    assert notes.startswith("#### Measured and inferred")


def test_the_cost_section_has_the_three_lines_each_with_its_own_limit_and_says_what_binds():
    cost = sections()[2]
    counted = REAL["summary"]["lines"]["pinecone_counted"]
    assert f"{counted['searches_per_month_by_returned_data']:,} a month" in cost
    assert f"{counted['searches_per_month_by_read_units']:,} a month" in cost
    assert "**returned data**" in cost and "of 1M" in cost and "of 1 GB" in cost
    answers = REAL["summary"]["lines"]["answers"]
    assert f"${answers['usd_per_1000_median']:.2f} per 1,000 answers" in cost and answers["model"] in cost
    assert "136 anonymous, 340 with a free HF account, 2,727 PRO" in cost
    assert "Builder" in cost and "20 dollars a month flat" in cost  # the one-line paid-plan note


def test_the_cost_section_gives_both_read_unit_figures_and_names_the_official_rule():
    per = REAL["summary"]["per_search"]
    cost = sections()[2]
    assert (
        f"{per['read_units_official_mean']:.2f} read units" in cost and f"{per['read_units_counted_mean']:.2f}" in cost
    )
    assert "minimum of 0.25" in cost


def test_the_speed_section_states_the_whole_search_percentiles_and_the_sample_size():
    speed = sections()[3]
    whole = REAL["summary"]["whole_search_seconds"]
    assert f"**{whole['p50']:.2f} s**" in speed and f"**{whole['p95']:.2f} s**" in speed
    assert f"slowest {whole['slowest']:.2f} s" in speed and "too few searches for a true 99th percentile" in speed


def test_the_stages_are_listed_slowest_first_in_plain_words_and_the_reranker_leads():
    speed = sections()[3]
    rows = [line for line in speed.splitlines() if line.startswith("| ") and "---" not in line][1:]  # skip the header
    assert rows[0].startswith("| Rerank the candidates (GPU work)")
    medians = [float(row.split("|")[2].split()[0]) for row in rows]
    assert medians == sorted(medians, reverse=True)
    stage = REAL["summary"]["stage_seconds"]["rerank:medcpt-cross"]["p50"]
    share = 100 * stage / REAL["summary"]["whole_search_seconds"]["p50"]
    assert f"{share:.1f}%" in rows[0]


def test_the_speed_section_says_the_slow_end_is_network_time_and_marks_it_inferred():
    speed = sections()[3]
    slow = sum(1 for r in REAL["rows"] if r["stage_seconds"]["dense"] > 1 or r["stage_seconds"]["fetch"] > 1)
    assert "(inferred)" in speed and f"{slow} of the 85 searches" in speed and "ms a search on average" in speed


def test_the_time_split_sets_this_machine_beside_the_hosted_trial():
    split = sections()[4]
    hosted = pl.hosted_split()
    assert f"{hosted['card_wait']:.2f} s" in split and f"{hosted['card_work']:.2f} s" in split
    assert "none: the GPU is local" in split and "The Hosted HF Space" in split and "a trial, not a benchmark" in split
    stages = REAL["summary"]["stage_seconds"]
    work = stages["encode"]["p50"] + stages["rerank:medcpt-cross"]["p50"]
    assert f"{work:.2f} s" in split  # the local card's work is the encode and rerank medians


def test_the_hosted_split_adds_up_to_the_whole_within_rounding():
    split = pl.hosted_split()
    parts = split["card_work"] + split["card_wait"] + split["pinecone"]
    assert abs(split["whole"] - parts) < 0.1 and abs(split["unexplained"]) < 0.1
    assert split["card_wait"] > split["card_work"]  # on the host waiting is the larger part


def test_the_monitoring_map_covers_the_five_metrics_and_marks_the_two_that_do_not_exist_on_starter():
    watch = sections()[5]
    for metric in (
        "Query latency",
        "Read units and write units",
        "Record count and storage size",
        "Failed scheduled backups",
        "Index fullness",
    ):
        assert metric in watch
    assert watch.count("Not available on Pinecone's Starter plan") == 2
    assert "12,364" in watch and "Requests per second" in watch and "Prometheus" in watch


def test_the_notes_separate_what_was_measured_from_what_is_inferred():
    notes = sections()[6]
    assert "- Measured:" in notes and "- Inferred:" in notes and "- Not measured:" in notes


def test_no_section_holds_an_em_or_en_dash():
    text = "".join(sections())
    assert chr(0x2014) not in text and chr(0x2013) not in text


# --- the branches the real record does not take ---------------------------------------------------------------------------


def test_stage_names_map_to_plain_words_and_an_unknown_name_passes_through():
    assert dash._stage_label("rerank:medcpt-cross") == "Rerank the candidates (GPU work)"
    assert dash._stage_label("load:minilm-cross").startswith("Load the reranker")
    assert dash._stage_label("something_new") == "something_new"


def test_a_record_without_a_memory_fact_still_gets_an_intro():
    record = copy.deepcopy(REAL)
    record["machine"] = {"device": "cpu"}
    assert "with a card that has" not in dash.intro_section(record)


def test_a_stage_that_did_not_run_counts_as_zero_in_the_split():
    record = copy.deepcopy(REAL)
    record["summary"]["stage_seconds"] = {"encode": record["summary"]["stage_seconds"]["encode"]}
    assert "0.00 s" in dash.time_split_section(record)


# --- the page: tabs only when not hosted ---------------------------------------------------------------------------------


def tabs_of(page):
    return [b for b in page.blocks.values() if isinstance(b, gr.Tab)]


def markdown_ids(page):
    return [b._id for b in page.blocks.values() if isinstance(b, gr.Markdown)]


def test_the_local_page_has_a_search_tab_and_a_cost_and_speed_tab():
    page = app.build_page(engine(hosted=False))
    assert [tab.label for tab in tabs_of(page)] == ["Search", "Cost and speed", "What we measured"]
    assert any(isinstance(b, gr.Tabs) for b in page.blocks.values())


def test_the_hosted_page_has_no_tabs_at_all_and_no_cost_and_speed_text():
    page = app.build_page(engine(hosted=True))
    assert not any(isinstance(b, (gr.Tabs, gr.Tab)) for b in page.blocks.values())
    assert not any("Cost and speed" in str(getattr(b, "value", "") or "") for b in page.blocks.values())


def test_the_notices_stay_last_and_outside_the_tabs_in_both_layouts():
    for hosted in (False, True):
        page = app.build_page(engine(hosted=hosted))
        block = next(
            b for b in page.blocks.values() if isinstance(b, gr.Markdown) and "notice-box" in (b.elem_classes or [])
        )
        assert block._id == max(markdown_ids(page))
        assert block.parent is page or not isinstance(block.parent, gr.Tab)  # not inside a tab


def test_the_tab_shows_the_record_and_a_missing_record_gives_one_message(monkeypatch):
    page = app.build_page(engine(hosted=False))
    texts = [b.value for b in page.blocks.values() if isinstance(b, gr.Markdown)]
    assert any("What 1,000 searches cost" in (t or "") for t in texts)
    monkeypatch.setattr(dash, "sections", lambda: [dash.empty_section()])
    empty = app.build_page(engine(hosted=False))
    assert any("No measurement yet" in (b.value or "") for b in empty.blocks.values() if isinstance(b, gr.Markdown))


def test_the_search_events_are_unchanged_by_the_tab():
    for hosted in (False, True):
        page = app.build_page(engine(hosted=hosted))
        functions = {f.fn for f in page.fns.values() if f.fn is not None}
        assert len(functions) == 1  # the one search function, wired to the button and to Enter


def test_the_operations_package_is_imported_only_inside_the_local_branch_of_build_page():
    tree = ast.parse((navigator.PROJECT_ROOT / "navigator/ui/app.py").read_text(encoding="utf-8"))
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("navigator.operations")
    ]
    assert len(imports) == 1
    build_page = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "build_page")
    hosted_check = next(
        n for n in ast.walk(build_page) if isinstance(n, ast.If) and ast.unparse(n.test) == "engine.hosted"
    )
    assert any(
        imports[0] is inner for stmt in hosted_check.orelse for inner in ast.walk(stmt)
    )  # the else (local) branch


def test_the_tab_label_constants_match_what_the_page_shows():
    assert dash.TAB_LABEL == "Cost and speed" and app.SEARCH_TAB_LABEL == "Search"
    assert logic.HOSTED_NOTICE not in "".join(dash.sections())  # the tab is not a place for the hosted notice


# --- review additions: dates, terms, the card-to-GPU rename, console readings -------------------------------------


def test_every_date_is_a_green_label_inline_and_no_line_starts_with_one():
    import re

    for section in sections():
        bare = re.sub(r'<span class="date-label">[^<]*</span>', "", section)
        assert not re.search(r"\d{4}-\d{2}-\d{2}", bare)  # no date left unlabelled
        assert not any(line.lstrip("| ").startswith('<span class="date-label">') for line in section.splitlines())
    assert dash.label_dates("on 2026-11-20 and 2026-11-21").count('class="date-label"') == 2


def test_the_terms_table_names_the_space_the_gpu_the_index_and_how_they_connect():
    terms = sections()[1]
    assert "Gradio SDK" in terms and "ZeroGPU" in terms and "12,364 records in 1 namespace" in terms
    assert "Free Starter plan" in terms and "1,024 numbers" in terms and "BM25" in terms
    assert "connected to this same Pinecone index" in terms


def test_the_word_card_is_gone_from_the_tab():
    assert "card" not in "".join(sections()).lower()


def test_the_answers_line_names_the_model_and_gcp_and_the_last_cell_is_a_dash():
    cost = sections()[2]
    row = next(line for line in cost.splitlines() if line.startswith("| Written answers"))
    assert "GCP" in row and REAL["summary"]["lines"]["answers"]["model"] in row and row.rstrip().endswith("| - |")


def test_the_monitoring_table_carries_the_console_readings_for_all_six_graphs():
    watch = sections()[5]
    for graph in (
        "Read units",
        "Write units",
        "Requests per second",
        "Request latency",
        "Record count",
        "Storage size",
    ):
        assert graph in watch
    assert "read by eye" in watch and "0.95/s" in watch and "0.17 GB" in watch


def test_the_page_gives_the_tab_its_styles():
    css = app.APP_CSS
    for rule in (".ops-tab h4", "#f97316", ".ops-tab table", ".ops-tab .date-label"):
        assert rule in css
