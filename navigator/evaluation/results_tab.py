"""The "What we measured" tab, as plain text: functions that turn the committed records into the sections the tab shows.

Built the same way as the "Cost and speed" tab (navigator/operations/dashboard.py): no Gradio here and no calls to
anything; every function takes records (dicts read from results/) and returns Markdown, so a test can check each number
against its record. The page (navigator/ui/app.py) only places these strings in a tab, with the same stylesheet class,
on the local page only; the hosted page never imports this module (the Space bundle excludes the package).

What the tab says, in story order:
1. the question key: how many questions were written, how they were split and how they were checked;
2. choosing the embedding model;
3. choosing the search pipeline;
4. answer quality on the 85 main questions: four measures with intervals, refusals counted apart, the code's number
   check beside correctness, and how often the three grades of one answer differed;
5. the held-out check: "not opened yet" until the one opening, then the held-out figures beside main's;
6. how far to trust it: the judge's audition, a person's review of the judge, a pointer to the pre-registration (its
   rules and disclosures are not repeated here) and its list of departures.

Each section is built on its own, so a missing or unreadable record turns only its own section into a message; the tab
never takes the page down. Results are shown as one question line, one line per system with its count and a second
figure, then how the rule written in advance picked. Figures are described, never praised: the pre-registration allows
descriptive figures with their intervals only, and for the held-out set no claim that it differs from main.
"""

from __future__ import annotations

# json: read the records; re: cut sections out of the pre-registration; pathlib.Path: where the records live
import json
import re
from collections.abc import Callable
from pathlib import Path

import navigator
from navigator.operations.dashboard import label_dates

TAB_LABEL = "What we measured"
ROOT = navigator.PROJECT_ROOT

KEY_REPORT = "results/key_report.json"
EMBEDDING_SCORES = "results/embedding_scores_main.json"
RETRIEVAL_SCORES = "results/retrieval_scores_main.json"
ANSWERS_MAIN = "results/evaluation_answers_main.json"
GRADES_MAIN = "results/evaluation_grades_main.json"
JUDGE_SELECTION = "results/evaluation_judge_selection.json"
REVIEW = "results/evaluation_review.json"
HELDOUT = "results/evaluation_heldout.json"
PREREGISTRATION = "docs/EVALUATION-PREREGISTRATION.md"

# The held-out record this tab reads, written once by the held-out opening. Its shape is fixed here so the section can be
# built and tested before the opening exists: a schema tag, the chosen setup's retrieval count, and the same summary
# the main report produces (refusals apart, four measures, the number check, noise) plus the flagged count.
HELDOUT_SCHEMA = "evaluation-heldout/1"

# Display names for the systems compared earlier (the record keys stay as they are).
SYSTEM_NAMES = {
    "bge-m3": "BGE-M3",
    "bge-small": "bge-small",
    "medcpt-article": "MedCPT",
    "bm25": "BM25 keyword control",
    "dense": "meaning search alone",
    "keyword": "keyword search alone",
    "hybrid": "both merged, no reranker",
    "hybrid+minilm-cross": "merged + MiniLM reranker",
    "hybrid+medcpt-cross": "merged + MedCPT reranker",
}
# How the judge trial's rule ended, in plain words (the record keeps the rule's own short name for the step that decided).
PICKED_BY = {
    "rung 5: faster": "Both candidates met every check, so the rule chose the faster one",
}
MEASURE_NAMES = {
    "context_recall": "context recall",
    "correctness": "correctness",
    "faithfulness": "faithfulness",
    "relevance": "relevance",
}
EMBEDDING_ORDER = ("bge-m3", "bge-small", "medcpt-article", "bm25")
PIPELINE_ORDER = ("dense", "keyword", "hybrid", "hybrid+minilm-cross", "hybrid+medcpt-cross")


def read_record(relative: str, root: Path = ROOT) -> dict | None:
    """A committed record, or None when it does not exist yet."""
    path = root / relative
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _row(*cells: str) -> str:
    """One Markdown table row from its cells."""
    return "| " + " | ".join(cells) + " |"


def _share(count: int, n: int, interval: list[float] | tuple[float, float] | None = None) -> str:
    """'83 of 85 (0.918 to 0.994)': a count, its total and, when given, its 95 percent interval."""
    text = f"{count} of {n}"
    if interval is not None:
        text += f" ({interval[0]:.3f} to {interval[1]:.3f})"
    return text


def _name(key: str) -> str:
    return SYSTEM_NAMES.get(key, key)


def key_section(report: dict) -> str:
    """How many questions were written, how they were split, and how they were checked."""
    files = report["key_files"]
    drafted = report["drafting"]["sampled_150"]
    rates = report["checkers"]["catch_rates"]
    replaced = report["replacements"]["replaced"]
    return (
        "#### 1. The question key\n\n"
        "How many test questions were written before any search was scored, and what each group is for:\n\n"
        f"- Drafted: {drafted['items']} questions, each tied to the passage that answers it.\n"
        f"- Main: {files['main']['count']}. Every choice below (embedding model, search pipeline, answer prompt) was made "
        "on these.\n"
        f"- Held-out: {files['heldout']['count']}. Sealed; opened once, at the end, to check the choices on questions they "
        "never saw.\n"
        f"- Extension: {files['extension']['count']}. Kept in reserve for a close comparison; not used (section 2 says "
        "why).\n\n"
        "How the questions were checked: outside models were first tried as checkers on questions with planted flaws "
        f"(bar: {report['checkers']['trust_bar']}). ChatGPT caught {rates['chatgpt']['plants_caught']} of 10 and "
        f"DeepSeek {rates['deepseek']['plants_caught']} of 10, so neither was trusted alone; a whole-corpus reviewer "
        f"caught {rates['whole_corpus_reviewer_flag']['plants_caught']} of 10, and a person then read every flagged "
        f"question and a share of the rest. {len(replaced)} questions failed and were replaced before the key was sealed."
    )


def embedding_section(scores: dict) -> str:
    """The embedding comparison: hits in the top 30 per model, MRR beside each, and how the sealed rule picked."""
    summaries = scores["summaries"]
    rows = [_row("System", "Correct passage in top 30", "MRR"), _row("---", "---", "---")]
    for key in EMBEDDING_ORDER:
        s = summaries[key]
        rows.append(_row(_name(key), _share(s["primary_hit_count"], s["questions"]), f"{s['mrr_value']:.3f}"))
    comparison = scores["comparisons"]
    difference = comparison["primary_difference"]
    trigger = comparison["trigger"]
    return (
        "#### 2. Choosing the embedding model\n\n"
        "How many of the main questions had a correct passage in each system's top 30, with MRR beside each:\n\n"
        + "\n".join(rows)
        + f"\n\nHow the rule picked: {'; '.join(scores['winner']['steps'])}. Chosen: {_name(scores['winner']['winner'])}."
        + f"\n\nThe comparison written in advance ({difference['order']}) is not significant (McNemar p "
        f"{comparison['primary_mcnemar_p']:.2f}; difference {difference['delta']:.3f}, interval {difference['low']:.3f} "
        f"to {difference['high']:.3f}). The extension questions were to be checked only if that interval's half-width "
        f"exceeded {trigger['threshold']}; it was {trigger['half_width']}, so they were not used. The keyword control "
        f"is a reference, not a candidate; it found {summaries['bm25']['primary_hit_count']} at this depth. Section 3 "
        "compares keyword search, meaning search and the two merged."
    )


def pipeline_section(scores: dict) -> str:
    """The search pipeline comparison: hits among the 5 passages handed on, MRR beside each, and how the rule picked."""
    summaries = scores["summaries"]
    rows = [_row("Setup", "Correct passage among the 5 handed on", "MRR"), _row("---", "---", "---")]
    for key in PIPELINE_ORDER:
        s = summaries[key]
        rows.append(
            _row(
                _name(key),
                _share(s["primary_hit_count"], s["questions"], s["primary_wilson_95"]),
                f"{s['mrr_value']:.3f}",
            )
        )
    winner = scores["winner"]["winner"]
    pair = scores["pairs"]["hybrid vs hybrid+medcpt-cross"]
    seconds = scores["median_seconds_per_question"][winner]
    return (
        "#### 3. Choosing the search pipeline\n\n"
        "How many of the main questions had a correct passage among the 5 passages handed to the answer model, with "
        "MRR beside each:\n\n"
        + "\n".join(rows)
        + f"\n\nHow the rule picked: {'; '.join(scores['winner']['steps'])}. Chosen: {_name(winner)}."
        + f"\n\nThe reranker's gain over the merged list is not significant (McNemar p {pair['mcnemar_p']:.2f}; "
        f"difference {pair['delta']:.3f}, interval {pair['low']:.3f} to {pair['high']:.3f}). The chosen setup takes "
        f"{seconds:.2f} seconds per question here (median)."
    )


def _answer_lines(summary: dict) -> list[str]:
    """The four measures, refusals and the number check, one line each, from a report summary."""
    correct = summary["correctness"]
    recall = summary["context_recall"]
    relevance = summary["relevance"]
    faith = summary["faithfulness"]
    refusals = summary["refusals"]
    yes = correct["yes"]
    correct_text = _share(yes["count"], yes["n"], (yes["low"], yes["high"]))
    relevance_text = _share(relevance["count"], relevance["n"], (relevance["low"], relevance["high"]))
    recall_text = _share(recall["count"], recall["n"], (recall["low"], recall["high"]))
    lines = [
        (
            f"- States the key's exact answer (correctness): {correct_text}; "
            f"partly {correct['counts']['partly']}, no {correct['counts']['no']}."
        ),
        f"- Addresses the question (relevance): {relevance_text}.",
        (
            f"- A correct passage was among the five (context recall): {recall_text}; "
            f"decided by code {recall['decided_by_code']}, by the judge {recall['decided_by_judge']}."
        ),
        (
            f"- Supported by the passages (faithfulness, mean): {faith['mean']:.3f} (bootstrap {faith['low']:.3f} to "
            f"{faith['high']:.3f}, over {faith['n']} answers)."
        ),
        (
            f"- Refusals (counted apart, on none of the four measures): {refusals['count']}; right by the code's rule "
            f"(no correct passage was among the five handed on): {refusals['right']}. A refusal gets an extra flag only "
            f"if the judge thinks the passages held the fact after all: {len(refusals['needs_review'])} here. The "
            "person's check of the refusals is in section 6."
        ),
    ]
    check = summary.get("number_check")
    if check is None:
        lines.append("- Number check: not shown here (it needs the frozen passages, which this copy does not hold).")
    else:
        differs = ", ".join(check["differs_from_judge"]) or "none"
        lines.append(
            f"- Number check by code, beside correctness: {check['number_stated']} of {check['answers_with_a_number']} "
            f"answers whose exact answer is a number state it; differs from the judge on: {differs}."
        )
    return lines


def answers_section(summary: dict, answers: dict, grades: dict) -> str:
    """Answer quality on the main questions."""
    noise = summary["noise"]
    noisy = ", ".join(
        f"{MEASURE_NAMES.get(m, m)} {v['not_all_equal']} of {v['answers']}" for m, v in sorted(noise.items())
    )
    lines = _answer_lines(summary)
    return (
        "#### 4. Answer quality\n\n"
        f"How the {summary['answers']} main answers were graded, each {grades['gradings_per_answer']} times by the "
        f"judge ({grades['judge']['model']}, effort {grades['judge']['effort']}); answers by {answers['model']} under "
        f"prompt {answers['prompt']['version']}, from the {_name(answers['setup'])} passages:\n\n"
        + "\n".join(lines)
        + f"\n\nHow often one answer's grades were not all equal: {noisy}. "
        "A blank grade is graded once more; there were "
        f"{grades['blank_regrades']['count']}."
    )


def check_heldout(record: dict) -> dict:
    """The held-out record, refused unless it has the shape this tab reads."""
    if record.get("schema") != HELDOUT_SCHEMA or "summary" not in record or "retrieval" not in record:
        raise ValueError("evaluation_heldout.json is not a held-out record this tab can read")
    return record


def heldout_section(heldout: dict | None, main_summary: dict, main_retrieval: dict) -> str:
    """'Not opened yet' before the opening; after it, held-out beside main, with no claim that they differ."""
    title = "#### 5. The held-out check\n\n"
    if heldout is None:
        return (
            title + "Not opened yet. The 20 held-out questions are opened once, after the code that scores them is "
            "pinned; until then this section stays empty by design."
        )
    held = check_heldout(heldout)
    hs, ms = held["summary"], main_summary
    retrieval = held["retrieval"]

    def pair(s: dict, measure: str) -> str:
        m = s[measure]
        if measure == "faithfulness":
            return f"{m['mean']:.3f}"
        if measure == "correctness":
            return _share(m["yes"]["count"], m["yes"]["n"])
        return _share(m["count"], m["n"])

    rows = [
        _row("Measure", "Main", "Held-out"),
        _row("---", "---", "---"),
        _row(
            "Correct passage among the 5 handed on",
            _share(main_retrieval["primary_hit_count"], main_retrieval["questions"]),
            _share(retrieval["hit_count"], retrieval["questions"]),
        ),
        _row("States the exact answer", pair(ms, "correctness"), pair(hs, "correctness")),
        _row("Addresses the question", pair(ms, "relevance"), pair(hs, "relevance")),
        _row("Context recall", pair(ms, "context_recall"), pair(hs, "context_recall")),
        _row("Faithfulness (mean)", pair(ms, "faithfulness"), pair(hs, "faithfulness")),
        _row("Refusals", str(ms["refusals"]["count"]), str(hs["refusals"]["count"])),
    ]
    return (
        title + "The held-out figures beside main's, as a check on questions no choice was made on. They are shown "
        "side by side only: no test is run between them and no claim is made that they differ.\n\n"
        + "\n".join(rows)
        + f"\n\nHeld-out answers flagged by the same rules as main: {held['flagged_count']} (held-out answers are not "
        "reviewed by a person; the count is reported)."
    )


def _doc_parts(text: str, heading: str) -> list[str]:
    """The body under EVERY Markdown heading that starts with `heading`, each up to the next heading of the same or a
    higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    pattern = rf"^{re.escape(heading)}[^\n]*\n(.*?)(?=^#{{1,{level}}} |\Z)"
    return [body.strip() for body in re.findall(pattern, text, flags=re.MULTILINE | re.DOTALL)]


# A short pointer to the pre-registration, in the same indigo box the search page uses for its stage times (class
# "stage-times"), so it reads as a note and needs no new styling. The disclosures themselves are not repeated here:
# they are in that file, word for word, and the tab shows only what the file does not already say.
PREREGISTRATION_NOTE = (
    '<div class="stage-times"><p>Every rule behind these figures, and the disclosures a reader should know about, were '
    "written down before the measurements, in <code>docs/EVALUATION-PREREGISTRATION.md</code>.</p></div>"
)


def trust_section(selection: dict, review: dict, preregistration: str) -> str:
    """How far to trust the figures: the audition, the person's review, a pointer to the pre-registration, departures."""
    winner = selection["winner"]
    chosen = selection["candidates"][winner]
    agreement = review["agreement"]
    sizes = review["sizes"]
    departures_found = _doc_parts(preregistration, "## Departures")
    departures = departures_found[0] if departures_found else None
    return (
        "#### 6. How far to trust it\n\n"
        f"The judge was chosen by a trial written in advance between {len(selection['candidates'])} candidates "
        f"({', '.join(sorted(selection['candidates']))}); each graded the same "
        f"{chosen['rung3_unstable']['of'] + len(selection['plants'])} items twice: "
        f"{chosen['rung3_unstable']['of']} answers saved from an earlier run, and {len(selection['plants'])} copies of "
        "them with one fault planted by code. "
        f"{winner} caught {chosen['rung1_caught']['count']} of {chosen['rung1_caught']['of']} planted faults, gave "
        f"{chosen['rung2_blanks']['count']} blank grades in {chosen['rung2_blanks']['of']}, and matched a person's "
        f"blind labels on {chosen['rung4_agreement']['matches']} of {chosen['rung4_agreement']['of']} comparisons. "
        f"{PICKED_BY.get(selection['decided_by'], 'It was picked by the rule: ' + selection['decided_by'])}.\n\n"
        f"A person without clinical training then reviewed the judge on the main answers: {sizes['flagged_reviewed']} "
        f"flagged and {sizes['fine_reviewed']} drawn at random from those graded fine, marked blind before a second "
        "read. Agreement with the judge:\n\n"
        f"- correctness: {agreement['correctness']['agree']} of {agreement['correctness']['reviewed']} "
        f"({agreement['correctness']['outcome']}); on the random answers {agreement['correctness']['random_agree']} of "
        f"{agreement['correctness']['random_reviewed']};\n"
        f"- faithfulness: {agreement['faithfulness']['agree']} of {agreement['faithfulness']['reviewed']} "
        f"({agreement['faithfulness']['outcome']}); on the random answers {agreement['faithfulness']['random_agree']} "
        f"of {agreement['faithfulness']['random_reviewed']};\n"
        f"- refusals, against the code's verdict: {agreement['refusals']['agree_with_code']} of "
        f"{agreement['refusals']['reviewed']}.\n\n"
        "The pass line, written before any grade existed, is 80 percent.\n\n"
        + PREREGISTRATION_NOTE
        + "\n\n#### Departures from the pre-registration\n\n"
        + (departures or "None listed yet: the list is written at the close of the evaluation.")
    )


def _safe(build: Callable[[], str], what: str) -> str:
    """One section, or a message in its place when its record is missing or unreadable."""
    try:
        return label_dates(build())
    except FileNotFoundError:
        return f"The {what} section has no record yet."
    except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as error:  # json errors are ValueErrors
        # A tab must never take the page down: a record this page cannot read becomes a message in the tab.
        return f"The {what} section could not be read: {error!r}."


def _required(relative: str, root: Path) -> dict:
    record = read_record(relative, root)
    if record is None:
        raise FileNotFoundError(relative)
    return record


def main_summary(root: Path = ROOT) -> dict:
    """The main report's numbers, computed the way `python -m navigator.evaluation report` computes them."""
    # Imported here: the command module pulls in the judge and its client, needed only once a record exists.
    from navigator.evaluation import __main__ as commands

    answers, grades = _required(ANSWERS_MAIN, root), _required(GRADES_MAIN, root)
    return commands.report_numbers(answers, grades, root)


def sections(root: Path = ROOT) -> list[str]:
    """Everything the tab shows, as a list of Markdown sections, each built on its own (dates labelled)."""

    def answers_text() -> str:
        return answers_section(main_summary(root), _required(ANSWERS_MAIN, root), _required(GRADES_MAIN, root))

    def heldout_text() -> str:
        scores = _required(RETRIEVAL_SCORES, root)
        chosen = scores["summaries"][scores["winner"]["winner"]]
        return heldout_section(read_record(HELDOUT, root), main_summary(root), chosen)

    def trust_text() -> str:
        text = (root / PREREGISTRATION).read_text(encoding="utf-8")
        return trust_section(_required(JUDGE_SELECTION, root), _required(REVIEW, root), text)

    return [
        _safe(lambda: key_section(_required(KEY_REPORT, root)), "question key"),
        _safe(lambda: embedding_section(_required(EMBEDDING_SCORES, root)), "embedding"),
        _safe(lambda: pipeline_section(_required(RETRIEVAL_SCORES, root)), "search pipeline"),
        _safe(answers_text, "answer quality"),
        _safe(heldout_text, "held-out"),
        _safe(trust_text, "trust"),
    ]
