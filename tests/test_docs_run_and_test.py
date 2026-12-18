"""docs/RUN-AND-TEST.md says only what the code and the records say.

The file is the public guide to every command, so each claim in it is checked here rather than trusted:
- every `python -m navigator.<package> <command> --flag` it quotes is a real command with that flag, read from the
  command's own `--help` usage line (the parsers are built inside each `main()`, so a subprocess is the only way in);
- every `python -m navigator.<package>.<module>` it quotes is a module with a `__main__` guard, read from its source and
  never run (those modules download files when run);
- the error lines it tells a reader to ignore are the code's own messages, word for word;
- the "records to move aside" are exactly the four write-once records the rebuild commands refuse to replace;
- every measured number it quotes equals its record in `results/` (skipped cleanly when a record is moved aside);
- it holds no dash characters, section sign or framing word.
"""

# json: the records; re: the doc's command lines and the usage lines; subprocess / sys: run `--help` in this
# project's own interpreter; functools.cache: each package's help is read once per test run
import json
import re
import subprocess
import sys
from functools import cache

import pytest

import navigator

ROOT = navigator.PROJECT_ROOT
DOC = ROOT / "docs" / "RUN-AND-TEST.md"

# `python -m navigator.<dotted path>` followed by the rest of the command up to the closing backtick.
COMMAND = re.compile(r"python -m (navigator(?:\.\w+)+)([^`\n]*)")
FLAG = re.compile(r"--[a-z][\w-]*")


def doc_text() -> str:
    if not DOC.exists():
        pytest.skip("docs/RUN-AND-TEST.md is not in this checkout")
    return DOC.read_text(encoding="utf-8")


def record(name: str) -> dict:
    """A results record, or a clean skip: a reader rebuilding the index moves some of them aside."""
    path = ROOT / "results" / name
    if not path.exists():
        pytest.skip(f"results/{name} is not here (moved aside or not in this checkout)")
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def usage(*args: str) -> str:
    """The usage block (up to the first blank line) of `python -m <args> --help`; it lists choices and flags."""
    done = subprocess.run(  # check=False: the exit code is asserted below, with the output in the message
        [sys.executable, "-m", *args, "--help"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, f"{' '.join(args)} --help failed: {done.stderr[-500:]}"
    return done.stdout.split("\n\n", 1)[0]


def choices(block: str) -> set[str]:
    """The sub-command names in a usage block's first `{a,b,c}` group (empty for a flags-only command)."""
    found = re.search(r"\{([\w,-]+)\}", block)
    return set(found.group(1).split(",")) if found else set()


def quoted_commands(text: str) -> list[tuple[str, list[str]]]:
    """Each quoted command as (dotted module path, the words after it), placeholders and the quoted question dropped."""
    found = []
    for module, rest in COMMAND.findall(text):
        rest = re.sub(r'"[^"]*"', "", rest)  # a quoted question is a positional argument, not a word to check
        found.append((module, [w for w in rest.split() if not w.startswith("<")]))
    return found


# --- commands --------------------------------------------------------------------------------------------------------


def test_every_quoted_package_command_and_flag_is_real():
    checked = 0
    for module, words in quoted_commands(doc_text()):
        parts = module.split(".")
        if len(parts) != 2 or words == ["--help"]:
            continue  # a module entry point (a later test), or the guide's own `--help` example
        block = usage(module)
        names = choices(block)
        command = words[0] if words and not words[0].startswith("-") else None
        if names:
            assert command in names, f"{module}: '{command}' is not one of {sorted(names)}"
        flags = FLAG.findall(" ".join(words))
        if flags and command and names:
            block = usage(module, command)  # flags belong to the sub-command's own parser
        for flag in flags:
            if flag == "--help":
                continue
            assert flag in FLAG.findall(block), f"{module} {command or ''}: no flag {flag}"
        checked += 1
    assert checked >= 15  # the guide quotes about twenty package commands; a broken pattern would find none


def test_the_flags_named_outside_a_command_line_are_real():
    text = doc_text()
    for flag, args in (("--answer", ("navigator.retrieval", "ask")), ("--setup", ("navigator.retrieval", "ask"))):
        assert f"`{flag}" in text and flag in FLAG.findall(usage(*args)), flag
    assert "`--port`" in text and "--port" in FLAG.findall(usage("navigator.ui"))


def test_every_listed_evaluation_command_is_real():
    text = doc_text()
    names = choices(usage("navigator.evaluation"))
    line = next(line for line in text.splitlines() if "navigator.evaluation select-judge" in line)
    following = text[text.index(line) :].split("(", 1)[0]
    listed = re.findall(r"`([a-z-]+)`", following)
    assert listed and set(listed) <= names, sorted(set(listed) - names)


def test_every_quoted_module_entry_point_exists_without_running_it():
    modules = [m for m, _ in quoted_commands(doc_text()) if len(m.split(".")) == 3]
    assert len(set(modules)) == 3, modules  # chunks.fetch, embeddings.weights, retrieval.rerankers
    for module in set(modules):
        path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
        assert path.exists(), f"{module}: no file {path.name}"
        assert 'if __name__ == "__main__":' in path.read_text(encoding="utf-8"), f"{module}: no __main__ guard"


# --- the two errors a reader may ignore ------------------------------------------------------------------------------


def test_the_errors_to_ignore_are_the_codes_own_messages():
    text = doc_text()
    index_source = (ROOT / "navigator" / "retrieval" / "index.py").read_text(encoding="utf-8")
    vectors = re.search(r'raise BuildError\("(the re-encoded question vectors[^"]*)"\)', index_source)
    assert vectors and "class BuildError(" in index_source
    assert f"`navigator.retrieval.index.BuildError: {vectors.group(1)}`" in text
    main_source = (ROOT / "navigator" / "retrieval" / "__main__.py").read_text(encoding="utf-8")
    stop = re.search(r'print\("(STOP: parity or the engine choice[^"]*)"\)', main_source)
    assert stop and f"`{stop.group(1)}`" in text


def test_the_records_to_move_aside_are_the_four_write_once_records():
    from navigator.embeddings.build import run_record_path
    from navigator.retrieval import index
    from navigator.retrieval.__main__ import FALLBACK_RECORD

    text = doc_text()
    section = text.split("### Before a rebuild: records to move aside", 1)[1].split("###", 1)[0]
    listed = set(re.findall(r"^- `(results/[\w.-]+)`$", section, flags=re.MULTILINE))
    expected = {
        run_record_path("bge-m3").relative_to(ROOT).as_posix(),
        index.RECORD_FILE,
        FALLBACK_RECORD,
        "results/retrieval_rankings_main.json",  # written once by the keyword freeze (index.write_record)
    }
    assert listed == expected


# --- numbers ---------------------------------------------------------------------------------------------------------


def test_the_rebuild_numbers_equal_the_records():
    text = doc_text()
    gate = record("corpus_gate.json")
    assert f"gate: {gate['included']} included, {gate['excluded']} excluded; shortfalls {gate['shortfalls']}" in text
    words = record("text_report.json")
    assert f"build: {words['articles']} articles, {words['kept_words']} kept words, {words['blocks']} blocks" in text
    assert f"fingerprint {words['frozen']['fingerprint'][:16]}" in text
    chunks = record("chunk_report.json")
    allowed = chunks["window"]["allowed"]
    assert f"build: {chunks['articles']} articles, {chunks['chunks']} chunks (window {allowed})" in text
    assert f"fingerprint {chunks['frozen']['fingerprint'][:16]}" in text
    manifest = json.loads((ROOT / "manifest" / "manifest.json").read_text(encoding="utf-8"))
    assert f"since {manifest['snapshot_date_utc']}" in text


def test_the_index_and_keyword_numbers_equal_the_records():
    text = doc_text()
    run = record("embedding_run_bge-m3.json")
    assert f"`{run['vectors']['shape']}`" in text
    assert f"{run['run']['embedding_seconds'] / 60:.1f} minutes" in text
    built = record("retrieval_index.json")
    upload = built["upload"]
    assert f"{upload['pilot']['upserted']:,} passages upserted" in text
    assert f"remaining {upload['rest']['upserted']:,} passages, {upload['total_documents']:,} in all" in text
    assert f"about {round(upload['rest']['seconds'])} seconds" in text
    assert f"`hosted_hits` {built['parity']['hosted_hits']}, `exact_hits` {built['parity']['exact_hits']}" in text
    fill = record("retrieval_terms_fallback.json")
    term = fill["term_check"]
    assert f"pass {term['rule_terms_passing']} of {term['rule_terms']} test terms" in text
    assert f"{fill['vocabulary']['words']:,} words" in text
    assert f"{fill['fill']['chunks']:,} passages updated in {fill['fill']['requests']} requests" in text
    assert f"coverage {fill['coverage']['carrying_exact_word_numbers']:,} of {fill['coverage']['chunks']:,}" in text
    assert f"about {round(fill['fill']['seconds'] / 60)} minutes" in text


def test_the_results_numbers_equal_the_records():
    text = doc_text()
    scores = record("retrieval_scores_main.json")
    assert f"`{scores['winner']['winner']}`" in text
    for setup, summary in scores["summaries"].items():
        assert f"{setup} {summary['primary_hit_count']}" in text, setup
    pin = record("evaluation_heldout_pin.json")
    assert f"the {len(pin['files'])} code files" in text
    from navigator.evaluation.heldout_answers import pin_id

    assert f"`{pin_id()}`" in text
    answers = record("evaluation_answers_main.json")
    assert f"about ${answers['summary']['cost_usd']['median']:.3f}" in text


# --- public copy -----------------------------------------------------------------------------------------------------


def test_the_guide_is_clean_public_copy():
    from navigator.embeddings.build import framing_words

    text = doc_text()
    assert chr(0x2014) not in text and chr(0x2013) not in text and chr(0xA7) not in text  # no em/en dash, section sign
    assert not framing_words(text)
    # Words for paid plans, account balances and private folders, built from pieces so this file holds none of them.
    for word in ("cre" + "dit", "subscri" + "ption", "bal" + "ance", "_hand" + "off", "bill" + "ing"):
        assert word not in text.lower(), word
