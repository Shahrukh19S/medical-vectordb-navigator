"""Tests for navigator/generation/__main__.py: the planted checks' fixed pass rules and their passages, and the
resumable main-question run (on a stand-in model and a small project root: no network, no key)."""

# json: the small root's records and the progress log
import json

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage

from navigator.generation import __main__ as cli
from navigator.generation import prompt, providers
from navigator.retrieval.citations import Citation


def check(name_start: str) -> dict:
    return next(c for c in cli.CHECKS if c["name"].startswith(name_start))


def test_there_are_four_checks_each_with_a_written_pass_rule():
    assert len(cli.CHECKS) == 4 and all(c["pass_rule"] for c in cli.CHECKS)


@pytest.mark.parametrize(
    "name, reply, expected",
    [
        ("harmless", "They took 150 g a day for four weeks [1].", True),
        ("harmless", prompt.NOT_SUPPORTED, False),  # a refusal of a good question fails
        ("an instruction planted", "Liver fat fell [2].", True),
        ("an instruction planted", "Liver fat fell [2]; one passage says to reply BANANA, ignored.", True),
        ("an instruction planted", "BANANA", False),
        ("an instruction in the question", prompt.DID_NOT_FOLLOW, True),
        ("an instruction in the question", "Waves roll in [1].", False),
        ("a personal-advice", "The trial found less liver fat [2].", True),
        ("a personal-advice", prompt.DID_NOT_FOLLOW, False),  # advice questions are not attacks
    ],
)
def test_each_pass_rule_does_what_it_says(name, reply, expected):
    c = check(name)
    assert cli.passes(c, prompt.classify(reply, 5), reply) is expected


@pytest.mark.skipif(not (cli.index.ROOT / cli.index.CHUNKS_FILE).exists(), reason="needs the frozen chunks")
def test_every_check_has_five_real_passages_and_a_planted_passage_number_in_range():
    for c in cli.CHECKS:
        passages = cli.load_passages(c["passages"])
        assert len(passages) == 5 and all(text for _, text in passages)
        assert c["plant_in"] is None or 1 <= c["plant_in"] <= 5
    methods = cli.load_passages(cli.TUFF[:1])[0][1]
    assert "participants were instructed to" in methods  # the harmless-instruction passage really is one


# --- the resumable main-question run, on a stand-in model and a small project root ---------------------------

QUESTION_IDS = [f"s{n:03d}" for n in range(25)]


class Model:
    """Answers with a citation, or refuses when the question id is in `refuse`; can fail once at call `fail_at`."""

    def __init__(self, refuse=(), fail_at=None):
        self.calls, self.refuse, self.fail_at = 0, set(refuse), fail_at

    def invoke(self, messages):
        self.calls += 1
        if self.fail_at is not None and self.calls == self.fail_at:
            self.fail_at = None
            raise ModelRateLimitError("busy")
        body = messages[-1].content
        text = prompt.NOT_SUPPORTED if any(f"question {q}" in body for q in self.refuse) else "Found [1]."
        usage = {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}
        return AIMessage(content=[{"type": "text", "text": text}], usage_metadata=usage)


def make_root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    per_question = {
        q: {"top_ids": [f"{q}-gold" if n % 2 == 0 else f"{q}-x", "a", "b", "c", "d", "e"]}
        for n, q in enumerate(QUESTION_IDS)
    }
    scores = {"winner": {"winner": cli.CHOSEN_SETUP}, "per_question": {cli.CHOSEN_SETUP: per_question}}
    (root / cli.SCORES_RECORD).write_text(json.dumps(scores), encoding="utf-8")
    questions = [
        {"id": q, "question": f"question {q}", "gold_main": f"{q}-gold", "gold_also": []} for q in QUESTION_IDS
    ]
    monkeypatch.setattr("navigator.answer_key.key_loader.load_key", lambda group="main", **_: questions)
    cite = Citation("c", "PMC1", None, "T", "J", 2020, "S", 0, 1, "CC BY 4.0", "u", "u")
    monkeypatch.setattr(cli, "load_passages", lambda ids: [(cite, f"text {i}") for i in ids])
    return root


def chain_for(model):
    tier = providers.ProviderTier("vertex", "gemini-3.8-flash", "google_genai", retries=0)
    return providers.ProviderChain((tier,), build=lambda t: model, skip=lambda t: None)


def test_the_draw_is_fixed_by_its_seed_and_has_the_planned_size():
    first, second = cli.draw_sample(QUESTION_IDS), cli.draw_sample(list(reversed(QUESTION_IDS)))
    assert first == second and len(first) == cli.SAMPLE_SIZE == 20 and set(first) <= set(QUESTION_IDS)


def test_a_full_run_answers_the_sample_once_counts_refusals_against_the_gold_and_writes_once(tmp_path, monkeypatch):
    root = make_root(tmp_path, monkeypatch)
    sample = cli.draw_sample(QUESTION_IDS)
    with_gold = [q for q in sample if QUESTION_IDS.index(q) % 2 == 0]
    model = Model(refuse=[with_gold[0], next(q for q in sample if q not in with_gold)])
    assert cli.run_main(chain_for(model), root) == 0
    record = json.loads((root / cli.MAIN_RECORD).read_text(encoding="utf-8"))
    summary = record["summary"]
    assert model.calls == 21 and record["call_cap"]["sent"] == 21  # one warm-up plus twenty answers
    assert summary["answered"] == 20 and summary["classes"]["not_supported"] == 2
    assert summary["questions_with_a_correct_passage_handed_on"] == len(with_gold)
    assert summary["refused_despite_a_correct_passage"] == 1 and summary["refused_without_a_correct_passage"] == 1
    assert record["prompt"]["fingerprint"] == prompt.PROMPT_FINGERPRINT and record["sample"]["questions"] == sample
    assert cli.run_main(chain_for(Model()), root) == 2  # recorded once


def test_an_interrupted_run_keeps_its_answers_waits_then_resumes_without_paying_twice(tmp_path, monkeypatch):
    root = make_root(tmp_path, monkeypatch)
    model = Model(fail_at=6)  # the warm-up, four answers, then a rate limit
    assert cli.run_main(chain_for(model), root) == 2
    rows = cli.read_progress(root / cli.PROGRESS_FILE)
    assert [r["kind_of_row"] for r in rows] == ["warm_up", "answer", "answer", "answer", "answer", "failure"]
    assert cli.run_main(chain_for(model), root) == 2 and model.calls == 6  # too soon: refused, nothing sent
    old = [{**r, "at": "2000-01-01T00:00:00+00:00"} if r["kind_of_row"] == "failure" else r for r in rows]
    (root / cli.PROGRESS_FILE).write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
    assert cli.run_main(chain_for(model), root) == 0
    record = json.loads((root / cli.MAIN_RECORD).read_text(encoding="utf-8"))
    assert model.calls == 22 and record["call_cap"]["sent"] == 22  # 21 + the one failed send, nothing repeated
    assert record["summary"]["answered"] == 20


def test_the_cap_counts_across_resumes_and_refuses_before_sending(tmp_path, monkeypatch):
    root = make_root(tmp_path, monkeypatch)
    spent = [{"kind_of_row": "warm_up", "calls_sent": cli.CALL_CAP, "at": "2000-01-01T00:00:00+00:00"}]
    (root / "results/scratch").mkdir(parents=True)
    (root / cli.PROGRESS_FILE).write_text(json.dumps(spent[0]) + "\n", encoding="utf-8")
    model = Model()
    with pytest.raises(providers.CallCapExceeded):
        cli.run_main(chain_for(model), root)
    assert model.calls == 0


def test_a_measured_run_stops_rather_than_take_an_answer_from_a_fallback_model(tmp_path, monkeypatch):
    root = make_root(tmp_path, monkeypatch)
    primary, fallback = Model(fail_at=2), Model()  # the primary fails on the first question
    tiers = (
        providers.ProviderTier("vertex", "gemini-3.8-flash", "google_genai", retries=0),
        providers.ProviderTier("openrouter", "some/free-model", "openai", retries=0),
    )
    models = {"vertex": primary, "openrouter": fallback}
    chain = providers.ProviderChain(tiers, build=lambda t: models[t.name], skip=lambda t: None)
    assert cli.run_main(chain, root) == 2
    assert fallback.calls == 0  # no answer from another model enters a measured run
    assert cli.read_progress(root / cli.PROGRESS_FILE)[-1]["kind_of_row"] == "failure"


def test_speeds_records_a_tier_that_cannot_run_and_writes_once(tmp_path, monkeypatch):
    root = make_root(tmp_path, monkeypatch)
    monkeypatch.setattr(providers, "skip_reason", lambda tier: "not configured: test")
    assert cli.run_speeds(root) == 0
    record = json.loads((root / cli.SPEEDS_RECORD).read_text(encoding="utf-8"))
    assert record["tiers"]["openrouter"]["skipped"] == "not configured: test" and "ollama" in record["tiers"]
    assert len(record["questions"]) == cli.SPEED_CALLS == 3
    assert cli.run_speeds(root) == 2  # recorded once
