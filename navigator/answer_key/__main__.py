"""Command line for the answer key (offline; the tokenizer files must already be downloaded).

    uv run python -m navigator.answer_key sample [--overwrite] [--out DIR]   draw the sample and reserve order
    uv run python -m navigator.answer_key show ITEM [ITEM ...]              print each item's current passage
    uv run python -m navigator.answer_key check FILE                        check drafts, log every attempt
    uv run python -m navigator.answer_key skip ITEM REASON EVIDENCE         content skip: move to the next chunk
    uv run python -m navigator.answer_key drafts [--plants]                 counts, open items, duplicate check
    uv run python -m navigator.answer_key seal [--out DIR]                  seal all drafts (written once)
    uv run python -m navigator.answer_key split [--out DIR]                 main / held-out / extension (once)
    uv run python -m navigator.answer_key candidates [--out DIR]            whole-corpus candidates (once)
    uv run python -m navigator.answer_key runs [--out DIR]                  pack reviewer runs, hash the prompt
    uv run python -m navigator.answer_key prompt RUN                        print one run's reviewer prompt
    uv run python -m navigator.answer_key validate RUN                      check one run's output (counts only)
    uv run python -m navigator.answer_key batches [--out DIR]               checker batch messages + seal (once)
    uv run python -m navigator.answer_key batch-check N REPLY_FILE          check one saved checker reply
    uv run python -m navigator.answer_key reveal                            publish the salt, the catch rates
    uv run python -m navigator.answer_key replace-plan N [--out DIR]        where round N's replacements come from
    uv run python -m navigator.answer_key replace-seal N [--previous F]     seal round N's drafts (written once)
    uv run python -m navigator.answer_key drafts --round N                  round N counts and duplicate check
    uv run python -m navigator.answer_key candidates --round N [--out DIR]  round N's whole-corpus candidates
    uv run python -m navigator.answer_key classes-in --round N              round N's blind number-class input
    uv run python -m navigator.answer_key filter|runs2 --round N [--out D]  round N's filter, run plan
    uv run python -m navigator.answer_key prompt2|validate2 RUN --round N   one round run's prompt, its check
    uv run python -m navigator.answer_key confirm-sheet|confirm-check --round N   round N's confirm sheet
    uv run python -m navigator.answer_key confirm-seal [--out DIR]          seal every key decision (once)
    uv run python -m navigator.answer_key freeze [--out DIR]                the three key files (once)
    uv run python -m navigator.answer_key report [--out DIR]                key_report.json (once)

Replacements (step 7): ITEM `s127r1` is round 1's replacement for s127; `show`, `check` and `skip` take
these ids too, with each round's own log in data/key/replacements/. The step 5 commands (candidates to
confirm-check) take `--round N` to check round N's sealed drafts as step 5 ran, with the round's own files
(stages.py); without it they are step 5's commands, unchanged.

Records under results/ hold ids and counts, never article text. `sample` refuses to replace its record without
--overwrite; every other command writes once and never replaces (records.write_once). `sample --out DIR` writes the record and the private plant pool into DIR instead: the re-run
that must match the written files byte for byte. A failed stop prints `STOP: ...`, exits 2 and writes nothing.

Drafting: ITEM is `s000` to `s149` (real) or `p0` to `p9` (plants, logged apart). `show` prints only the
passage the item is on now (header and body), never a search result. FILE for `check` is a JSON list of
{"item", "question", "kept_terms", "span", "core"}, span and core as the passage's exact words. Every attempt
goes to the git-ignored drafting log in data/key/drafts/ (it holds passage words), append-only.
"""

# argparse: the sub-commands and their flags
import argparse

# hashlib: the SHA-256 of each filtered reviewer file
import hashlib

# json: the drafts file given to `check`, and the printed results
import json

# os: set offline mode before the Hugging Face libraries are imported, so no run can reach the network
import os

# sys: the exit code of a stop, and UTF-8 output for passages with Greek letters and accents
import sys

# time.time: when a passage was shown and an attempt checked (drafting minutes)
import time

# pathlib.Path: the --out folder and the drafts file
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

# imported after offline mode is set above, so the Hugging Face libraries never reach the network
from navigator.answer_key import (
    KEY_DIR,
    batches,
    canary,
    candidates,
    checks,
    confirm,
    confirm_seal,
    drafts,
    freeze,
    numfilter,
    replacements,
    report,
    reveal,
    reviewer,
    seal,
)
from navigator.answer_key.sample import PLANT_FILE, SAMPLE_FILE, SampleError, load_chunks, load_salt, run
from navigator.answer_key.stages import STEP5, Stage, replacement_round, stage_for
from navigator.chunks.run import load_context
from navigator.records import RecordError, serialise, write_once, write_record

COMMANDS = [
    "sample",
    "show",
    "check",
    "skip",
    "drafts",
    "seal",
    "split",
    "candidates",
    "runs",
    "prompt",
    "validate",
    "filter",
    "runs2",
    "prompt2",
    "validate2",
    "confirm-sheet",
    "confirm-check",
    "batches",
    "batch-check",
    "reveal",
    "replace-plan",
    "replace-seal",
    "classes-in",
    "confirm-seal",
    "freeze",
    "report",
]
RUNS_FILE = seal.RESULTS_DIR / "key_review_runs.json"
RUN_OUTPUT_DIR = candidates.CANDIDATES_DIR.parent / "review_runs"


def run_sample(overwrite: bool, out: Path | None) -> None:
    context = load_context()
    binding = [check.key for check in context.checks if check.binds]
    result = run(context.measure, binding, load_salt())
    sample_file = out / SAMPLE_FILE.name if out else SAMPLE_FILE
    plant_file = out / PLANT_FILE.name if out else PLANT_FILE
    write_record(result.record, sample_file, overwrite, SampleError)
    write_record(result.plants, plant_file, overwrite, SampleError)
    record = result.record
    print(
        f"eligible {record['eligibility']['eligible']} of {record['eligibility']['chunks']} chunks "
        f"({record['eligibility']['under_floor']} under {record['min_body_tokens']} tokens)"
    )
    print(f"drawn {sum(record['drawn_per_stratum'].values())}: {record['drawn_per_stratum']}")
    print(
        f"plant pool {record['plant_pool']['size']} articles, salted hash {record['plant_pool']['salted_sha256'][:16]}"
    )
    print(f"section mix {record['section_mix']}")
    where = f" to {out.name}/" if out else ""
    print(f"written {sample_file.name} and {plant_file.name} (git-ignored){where}")


def item_set(plants: bool, round_number: int = 0) -> tuple[list[dict], Path]:
    """The real items and their log, the plant items and theirs, or one replacement round's items and its log."""
    if round_number:
        path = replacements.items_file(round_number)
        if not path.exists():
            raise drafts.DraftError(f"round {round_number} has no items yet: run replace-plan {round_number} first")
        return json.loads(path.read_text(encoding="utf-8")), replacements.log_file(round_number)
    if plants:
        return drafts.plant_items(json.loads(PLANT_FILE.read_text(encoding="utf-8"))), drafts.PLANT_LOG
    return drafts.sample_items(json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))), drafts.REAL_LOG


def kind_of(item_id: str) -> str:
    """'p' (plant), 'r1', 'r2' (a replacement round) or 's' (a sampled real item)."""
    if replacements.is_replacement(item_id):
        return f"r{replacements.round_of(item_id)}"
    return item_id[:1]


def lookup(ids: list[str]) -> tuple[dict[str, dict], Path]:
    """The named items (all real, all plants, or all from one replacement round, never mixed) and their log."""
    kinds = {kind_of(item_id) for item_id in ids}
    if len(kinds) != 1 or not (kinds <= {"s", "p"} or next(iter(kinds)).startswith("r")):
        raise drafts.DraftError(
            "name real items (s000), plant items (p0) or one round's replacements (s000r1), not mixed"
        )
    kind = next(iter(kinds))
    items, log_file = item_set(kind == "p", int(kind[1:]) if kind.startswith("r") else 0)
    by_id = {item["item"]: item for item in items}
    unknown = [item_id for item_id in ids if item_id not in by_id]
    if unknown:
        raise drafts.DraftError(f"unknown items: {', '.join(unknown)}")
    return {item_id: by_id[item_id] for item_id in ids}, log_file


def run_show(ids: list[str]) -> None:
    items, log_file = lookup(ids)
    chunks = {chunk["id"]: chunk for chunk in load_chunks()}
    log = drafts.read_log(log_file)
    for item_id, item in items.items():
        position, chunk_id = drafts.current_chunk(item, log)
        chunk = chunks[chunk_id]
        drafts.append_log({"event": "show", "item": item_id, "chunk_id_position": position, "t": time.time()}, log_file)
        print(f"=== {item_id}  chunk {position + 1} of {len(item['chunks'])}")
        print(f"HEADER: {chunk['header']}")
        print("BODY:")
        print(chunk["body"])
        print()


def run_check(path: Path) -> None:
    raw_drafts = json.loads(path.read_text(encoding="utf-8"))
    items, log_file = lookup([raw["item"] for raw in raw_drafts])
    chunks = {chunk["id"]: chunk for chunk in load_chunks()}
    counters = checks.query_counters()
    for raw in raw_drafts:
        item = items[raw["item"]]
        log = drafts.read_log(log_file)
        position, chunk_id = drafts.current_chunk(item, log)
        body = chunks[chunk_id]["body"]
        try:
            draft = drafts.make_draft(raw["item"], chunk_id, raw, body)
        except drafts.DraftError as error:
            # a quoting slip by the drafter is not a check result: nothing is logged, the draft is resent
            print(f"{raw['item']}: NOT LOGGED, {error}")
            continue
        result = checks.check_draft(draft, body, counters, header=chunks[chunk_id]["header"])
        attempt = len(drafts.attempts_on(raw["item"], position, log)) + 1
        entry = {
            "event": "attempt",
            "item": raw["item"],
            "chunk_id_position": position,
            "attempt": attempt,
            "t": time.time(),
            "draft": draft,
            "result": result,
        }
        drafts.append_log(entry, log_file)
        verdict = "PASS" if not result["rejects"] else "REJECT " + json.dumps(result["rejects"], ensure_ascii=False)
        flags = (" FLAGS " + json.dumps(result["flags"], ensure_ascii=False)) if result["flags"] else ""
        measures = result["measures"]
        print(
            f"{raw['item']} attempt {attempt}: {verdict}{flags} "
            f"(tokens {max(measures['tokens'].values())}, copied run {measures['longest_copied_run']})"
        )


def run_skip(item_id: str, reason: str, evidence: str) -> None:
    items, log_file = lookup([item_id])
    log = drafts.read_log(log_file)
    position, _ = drafts.current_chunk(items[item_id], log)
    entry = {"event": "skip", "item": item_id, "chunk_id_position": position, "reason": reason, "evidence": evidence}
    drafts.append_log({**entry, "t": time.time()}, log_file)
    print(f"{item_id}: content skip recorded on chunk {position + 1}")


def sealed_before(round_number: int) -> list[dict]:
    """Every sealed draft that came before a round: the 150 real, the 10 plants, and each earlier round."""
    pool = json.loads(seal.SEALED_DRAFTS_FILE.read_text(encoding="utf-8"))
    pool += json.loads(seal.SEALED_PLANTS_FILE.read_text(encoding="utf-8"))
    for earlier in range(1, round_number):
        pool += replacements.check_sealed(earlier)
    return pool


def run_round_drafts(round_number: int) -> None:
    """Counts for one replacement round, and its near-duplicate check against every sealed draft before it."""
    items, log_file = item_set(False, round_number)
    log = drafts.read_log(log_file)
    print(json.dumps(drafts.status(items, log), indent=1))
    finals = drafts.final_drafts(items, log)
    result = checks.check_duplicates(
        sealed_before(round_number) + [finals[i["item"]] for i in items if i["item"] in finals]
    )
    mine = set(finals)
    result = {
        "rejected": {k: v for k, v in result["rejected"].items() if k in mine},
        "to_read": [pair for pair in result["to_read"] if mine & set(pair["ids"])],
        "spread": result["spread"],
    }
    print(json.dumps(result, indent=1, ensure_ascii=False))


def run_drafts(plants: bool) -> None:
    real_items, real_log = item_set(False)
    real_finals = drafts.final_drafts(real_items, drafts.read_log(real_log))
    items, log_file = item_set(plants)
    log = drafts.read_log(log_file)
    print(json.dumps(drafts.status(items, log), indent=1))
    # duplicates across every draft in sample order (real items first, then plants), as the plan requires
    pool = [real_finals[i["item"]] for i in real_items if i["item"] in real_finals]
    if plants:
        plant_finals = drafts.final_drafts(items, log)
        pool += [plant_finals[i["item"]] for i in items if i["item"] in plant_finals]
    result = checks.check_duplicates(pool)
    if plants:
        # only the pairs that involve a plant are this command's business
        result = {
            "rejected": {k: v for k, v in result["rejected"].items() if k.startswith("p")},
            # each pair is {"ids": [earlier, later], "jaccard": score}; the ids decide, not the dict's keys
            "to_read": [pair for pair in result["to_read"] if any(i.startswith("p") for i in pair["ids"])],
            "spread": result["spread"],
        }
    print(json.dumps(result, indent=1, ensure_ascii=False))


def run_seal(out: Path | None) -> None:
    """Write the drafts seal (committed) and the exact drafts it covers (private), each once."""
    sealed = seal.run_seal()
    seal_file = out / seal.DRAFTS_SEAL_FILE.name if out else seal.DRAFTS_SEAL_FILE
    real_file = out / seal.SEALED_DRAFTS_FILE.name if out else seal.SEALED_DRAFTS_FILE
    plant_file = out / seal.SEALED_PLANTS_FILE.name if out else seal.SEALED_PLANTS_FILE
    write_once(sealed.real, real_file, seal.SealError)
    write_once(sealed.plants, plant_file, seal.SealError)
    write_once(sealed.record, seal_file, seal.SealError)
    real = sealed.record["real"]
    print(
        f"sealed {real['count']} drafts, sha256 {real['drafts_sha256'][:16]}; plants {sealed.record['plants']['count']}"
    )
    print(f"drafting {real['drafting']['attempts_histogram']}; duplicate max {real['duplicate_spread']['max']}")
    print(f"first words {real['first_words']}")
    print(f"written {seal_file.name} (committed) and the sealed drafts (git-ignored)")


def run_split(out: Path | None) -> None:
    record = seal.run_split()
    split_file = out / seal.SPLIT_FILE.name if out else seal.SPLIT_FILE
    write_once(record, split_file, seal.SealError)
    print(f"seed {record['seed']}; topic with 43 main: {record['topic_with_43_main']}; totals {record['totals']}")
    for key, counts in sorted(record["per_stratum"].items()):
        print(f"  {key}: {counts}")
    print(f"written {split_file.name}")


def sealed_round(round_number: int) -> list[dict]:
    """The round's sealed replacement drafts, verified against their committed seal before any use."""
    return replacements.check_sealed(round_number)


def ids_in_use(round_number: int) -> frozenset[str]:
    """Every opaque id handed out before this round's candidates: step 5's reviewer files, the checker batches,
    the batch instructions' example id, and each earlier round's reviewer files. A round's ids avoid them all."""
    taken = set(json.loads(STEP5.map_file.read_text(encoding="utf-8")))
    taken |= set(json.loads(batches.PRIVATE_FILE.read_text(encoding="utf-8"))["items"])
    taken.add("k7q2mz")
    for earlier in range(1, round_number):
        taken |= set(json.loads(replacement_round(earlier).map_file.read_text(encoding="utf-8")))
    return frozenset(taken)


def run_candidates(out: Path | None, round_number: int = 0) -> None:
    """Write one reviewer file per checked item, the private map and the committed summary, each once.

    Step 5 (`--round 0`) built them for the 105 checked questions and the 10 plants; `--round N` builds them for
    round N's sealed replacements with the same code, its own id series and its own files (stages.py).
    """
    stage = stage_for(round_number)
    if round_number == 0:
        review, private, record = candidates.run(
            load_chunks, seal.SEALED_DRAFTS_FILE, seal.SEALED_PLANTS_FILE, seal.SPLIT_FILE, load_salt()
        )
    else:
        chunk_list = load_chunks()
        chunks = {chunk["id"]: chunk for chunk in chunk_list}
        by_article: dict[str, list[str]] = {}
        for chunk in chunk_list:
            by_article.setdefault(chunk["pmcid"], []).append(chunk["id"])
        entries = [{"item": d["id"], "draft": d} for d in sealed_round(round_number)]
        review, private = candidates.build(
            entries,
            chunks,
            by_article,
            candidates.chunk_index(chunk_list).search,
            load_salt(),
            namespace=f"replacements-{round_number}",
            taken=ids_in_use(round_number),
        )
        # chained to the round's seal: the candidates were built from exactly the drafts it covers
        record = candidates.summary(review, private, seal.sha256_file(replacements.seal_file(round_number)))
    review_dir = out / "review" if out else stage.review_dir
    map_file = out / stage.map_file.name if out else stage.map_file
    summary_file = out / stage.candidates_record.name if out else stage.candidates_record
    for entry in review:
        write_once(entry, review_dir / f"{entry['id']}.json", seal.SealError)
    write_once(private, map_file, seal.SealError)
    write_once(record, summary_file, seal.SealError)
    print(f"{record['items']} items, {record['candidates_total']} candidates {record['candidates_per_item']}")
    print(f"route hits {record['route_hits']}")
    print(f"written {len(review)} reviewer files and the private map (git-ignored), {summary_file.name}")


def sealed_by_item(round_number: int) -> dict[str, dict]:
    """The sealed draft of every item a stage checks, by item id (real and plants; or one round)."""
    if round_number:
        return {d["id"]: d for d in sealed_round(round_number)}
    sealed = {d["id"]: d for d in json.loads(seal.SEALED_DRAFTS_FILE.read_text(encoding="utf-8"))}
    return sealed | {d["id"]: d for d in json.loads(seal.SEALED_PLANTS_FILE.read_text(encoding="utf-8"))}


def run_classes_in(round_number: int) -> None:
    """Write a round's input for the blind number classification, once: opaque id, question and answer core of
    every item whose answer holds a number (no item id, no group). Step 5 wrote its own at step 5."""
    if round_number == 0:
        raise seal.SealError("step 5's classification input was written at step 5 and is never rebuilt")
    stage = stage_for(round_number)
    mapping = json.loads(stage.map_file.read_text(encoding="utf-8"))
    sealed = sealed_by_item(round_number)
    rows = []
    for opaque in sorted(mapping):
        draft = sealed[mapping[opaque]["item"]]
        if checks.standalone_numbers(draft["core"]["text"]):
            rows.append({"id": opaque, "question": draft["question"], "answer": draft["core"]["text"]})
    write_once(rows, stage.classes_in, seal.SealError)
    print(
        f"{stage.name}: {len(rows)} of {len(mapping)} items hold a number; written {stage.classes_in.name} (git-ignored)"
    )


def run_filter(out: Path | None, round_number: int = 0) -> None:
    """Apply the lenient number filter with the blind classes; write the new records once, chained."""
    stage = stage_for(round_number)
    # a round whose answers hold no number has nothing to classify, so no classifier runs and no output exists
    nothing_to_classify = bool(round_number) and not json.loads(stage.classes_in.read_text(encoding="utf-8"))
    classes_out = [] if nothing_to_classify else json.loads(stage.classes_out.read_text(encoding="utf-8"))["items"]
    classes = {row["id"]: row["class"] for row in classes_out}
    if round_number:
        # a round's output must classify exactly its input's ids (step 5's was checked by hand at step 5)
        rows_in = json.loads(stage.classes_in.read_text(encoding="utf-8"))
        if sorted(classes) != sorted(row["id"] for row in rows_in):
            raise seal.SealError("the classification output does not hold exactly the ids of its input")
        if set(classes.values()) - {"ANSWER", "INCIDENTAL"}:
            raise seal.SealError("a classification is neither ANSWER nor INCIDENTAL")
    classes_record = {
        "previous_sha256": seal.sha256_file(stage.candidates_record),
        "input_sha256": seal.sha256_file(stage.classes_in),
        "output_sha256": None if nothing_to_classify else seal.sha256_file(stage.classes_out),
        "rule": "ANSWER = the number is what the question asks; INCIDENTAL = a full answer can omit it; unsure -> INCIDENTAL",
        "classes": classes,
    }
    mapping = json.loads(stage.map_file.read_text(encoding="utf-8"))
    sealed = sealed_by_item(round_number)
    reviews = review_items(stage)
    filtered, removed = {}, {}
    for item_id, review in reviews.items():
        numbers = checks.standalone_numbers(sealed[mapping[item_id]["item"]]["core"]["text"])
        filtered[item_id], removed[item_id] = numfilter.filter_item(review, numbers, classes.get(item_id))
    classes_file = out / stage.classes_record.name if out else stage.classes_record
    filtered_dir = out / "review_filtered" if out else stage.filtered_dir
    summary_file = out / stage.filtered_record.name if out else stage.filtered_record
    write_once(classes_record, classes_file, seal.SealError)
    for item_id, review in filtered.items():
        write_once(review, filtered_dir / f"{item_id}.json", seal.SealError)
    kept = sorted(len(r["candidates"]) for r in filtered.values())
    summary = {
        "previous_sha256": seal.sha256_file(classes_file),
        "items": len(filtered),
        "candidates_before": sum(len(r["candidates"]) for r in reviews.values()),
        "candidates_after": sum(kept),
        "items_filtered": sum(1 for v in removed.values() if v),
        "items_left_empty": sum(1 for r in filtered.values() if not r["candidates"]),
        "removed_per_item": removed,
        "review_file_sha256": {
            i: hashlib.sha256(serialise(r).encode("utf-8")).hexdigest() for i, r in filtered.items()
        },
    }
    write_once(summary, summary_file, seal.SealError)
    print(
        f"classes: {sum(c == 'ANSWER' for c in classes.values())} ANSWER, {sum(c == 'INCIDENTAL' for c in classes.values())} INCIDENTAL"
    )
    print(
        f"candidates {summary['candidates_before']} -> {summary['candidates_after']}; items filtered {summary['items_filtered']}, left empty {summary['items_left_empty']}"
    )
    print(f"written {classes_file.name}, {summary_file.name} and {len(filtered)} filtered reviewer files (git-ignored)")


def filtered_items(stage: Stage = STEP5) -> dict[str, dict]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(stage.filtered_dir.glob("*.json"))
    }


def run_runs2(out: Path | None, budget: int | None, round_number: int = 0) -> None:
    """Pack the filtered files into runs, add each run's check-item, record the plan (written once).

    A round runs at step 5's chosen run size (read from step 5's plan), so it is checked AS RUN; a different
    `--budget` for a round is refused. The round's record also carries step 5's prompt hash, which must match.
    """
    stage = stage_for(round_number)
    if round_number:
        step5_plan = json.loads(STEP5.runs_record.read_text(encoding="utf-8"))
        if budget not in (None, step5_plan["run_token_budget"]):
            raise seal.SealError(f"a replacement round runs at step 5's run size ({step5_plan['run_token_budget']})")
        if step5_plan["prompt_sha256"] != reviewer.prompt_sha256():
            raise seal.SealError("the reviewer prompt is not step 5's: a round must use the same prompt")
        budget = step5_plan["run_token_budget"]
    elif budget is None:
        budget = reviewer.RUN_TOKEN_BUDGET
    items = filtered_items(stage)
    sizes = [(item_id, reviewer.estimate_tokens(serialise(items[item_id]))) for item_id in sorted(items)]
    runs = {f"{stage.run_prefix}{n:02d}": ids for n, ids in enumerate(reviewer.pack(sizes, budget), start=1)}
    base = out if out else stage.runs_dir
    salt = load_salt()
    run_map, estimated = {}, {}
    for run_id, ids in runs.items():
        files, labels = canary.build_run(run_id, [(i, items[i]) for i in ids], salt)
        run_map[run_id] = labels
        for item_id, review in files.items():
            write_once(review, base / "inputs" / run_id / f"{item_id}.json", seal.SealError)
        estimated[run_id] = sum(reviewer.estimate_tokens(serialise(r)) for r in files.values())
    write_once(run_map, base / "run_map.json", seal.SealError)
    record = {
        "previous_sha256": seal.sha256_file(stage.filtered_record),
        "prompt_sha256": reviewer.prompt_sha256(),
        "run_token_budget": budget,
        "chars_per_token": reviewer.CHARS_PER_TOKEN,
        "check_item": "one per run: the last item's source passage, sentences reordered, in its second half",
        "runs": runs,
        "estimated_tokens": estimated,
    }
    target = out / stage.runs_record.name if out else stage.runs_record
    write_once(record, target, seal.SealError)
    per_run = [len(ids) for ids in runs.values()]
    print(f"{len(runs)} runs for {len(items)} items; items per run {min(per_run)} to {max(per_run)}; budget {budget}")
    print(f"estimated tokens per run max {max(estimated.values())}, total {sum(estimated.values())}")
    print(f"written {target.name}, the run inputs and the private run map")


def run_plan2(stage: Stage = STEP5) -> dict:
    plan = json.loads(stage.runs_record.read_text(encoding="utf-8"))
    if plan["prompt_sha256"] != reviewer.prompt_sha256():
        raise seal.SealError("the reviewer prompt changed since the run plan was written: a new plan is needed")
    return plan


def run_prompt2(run_id: str, stage: Stage = STEP5) -> None:
    ids = run_plan2(stage)["runs"][run_id]
    inputs = [str(stage.runs_dir / "inputs" / run_id / f"{item_id}.json") for item_id in ids]
    print(reviewer.render(inputs, str(stage.runs_dir / "out" / f"{run_id}.json")))


def run_validate2(run_id: str, stage: Stage = STEP5) -> None:
    """Check one v2 run: the output rules, then the check-item; a valid run is translated back (private)."""
    ids = run_plan2(stage)["runs"][run_id]
    runs_dir = stage.runs_dir
    files = {i: json.loads((runs_dir / "inputs" / run_id / f"{i}.json").read_text(encoding="utf-8")) for i in ids}
    labels = json.loads((runs_dir / "run_map.json").read_text(encoding="utf-8"))[run_id]
    output = reviewer.load_output(runs_dir / "out" / f"{run_id}.json")
    result = reviewer.validate(output, files)
    check_item, check_label = canary.canary_label(labels)
    found = False
    if not result["problems"]:
        entry = next(e for e in output["items"] if e["id"] == check_item)
        found = any(mark["label"] == check_label for mark in entry.get("also_answers") or [])
        if not found:
            result["problems"].append("check-item not marked: the reviewer did not read the whole run")
    status = "VALID" if not result["problems"] else f"INVALID ({len(result['problems'])} problems)"
    real_marks = result["also_answers"] - (1 if found else 0)
    print(
        f"{run_id}: {status}; {len(ids)} items, check-item found: {found}; {real_marks} also-answers, {result['flagged']} flagged"
    )
    for problem in result["problems"]:
        print(f"  {problem}")
    if not result["problems"]:
        write_once(canary.translate(output, labels), runs_dir / "translated" / f"{run_id}.json", seal.SealError)


def translated_entries(stage: Stage) -> list[dict]:
    """Every item of every validated, translated run output, in file order."""
    return [
        entry
        for path in sorted((stage.runs_dir / "translated").glob("*.json"))
        for entry in json.loads(path.read_text(encoding="utf-8"))["items"]
    ]


def all_marks(stage: Stage = STEP5) -> list[dict]:
    """Every validated, translated mark, in opaque-id order then label order."""
    marks = [
        {"id": entry["id"], "label": mark["label"], "quote": mark["quote"]}
        for entry in translated_entries(stage)
        for mark in entry["also_answers"]
    ]
    return sorted(marks, key=lambda m: (m["id"], m["label"]))


def run_confirm_sheet(stage: Stage = STEP5) -> None:
    """Write the confirm sheet and the list of marks it must hold, once (the person then fills the sheet in).

    A replacement round's sheet lists every question with the reviewer's flag beside its marks (a flag can name
    another answering passage the reviewer did not mark);
    step 5's sheet (already written, never rebuilt) showed marks only.
    """
    plan = run_plan2(stage)
    done = sorted(p.stem for p in (stage.runs_dir / "translated").glob("*.json"))
    if done != sorted(plan["runs"]):
        raise seal.SealError("not every run has a validated output yet")
    marks = all_marks(stage)
    sheet, expected = stage.confirm_sheet, stage.confirm_expected
    if sheet.exists():
        raise seal.SealError(f"{sheet.name} already exists: it may hold decisions, so it is never rebuilt")
    flags = None if stage == STEP5 else {e["id"]: e.get("flag") for e in translated_entries(stage)}
    stage.confirm_dir.mkdir(parents=True, exist_ok=True)
    sheet.write_text(confirm.build_sheet(marks, filtered_items(stage), flags), encoding="utf-8", newline="\n")
    write_once([[m["id"], m["label"]] for m in marks], expected, seal.SealError)
    questions = sorted({m["id"] for m in marks})
    shown = f"; flags shown, {sum(1 for f in flags.values() if f)} of {len(flags)} questions flagged" if flags else ""
    print(f"{len(marks)} marks for {len(questions)} questions written to {sheet.name} (git-ignored){shown}")


def run_confirm_check(stage: Stage = STEP5) -> None:
    """Read the filled-in sheet back: counts and every problem; nothing is recorded while any problem remains."""
    expected = [tuple(pair) for pair in json.loads(stage.confirm_expected.read_text(encoding="utf-8"))]
    result = confirm.check(stage.confirm_sheet.read_text(encoding="utf-8"), expected)
    status = "COMPLETE" if not result["problems"] else f"NOT COMPLETE ({len(result['problems'])} problems)"
    print(
        f"{status}; {len(expected)} marks; CONFIRM {result['counts']['CONFIRM']}, REJECT {result['counts']['REJECT']}"
    )
    for problem in result["problems"][:20]:
        print(f"  {problem}")
    if len(result["problems"]) > 20:
        print(f"  ... and {len(result['problems']) - 20} more")


# the step 5 names the batches and reveal commands below still use
RUNS_V2_FILE = STEP5.runs_record
CONFIRM_SHEET = STEP5.confirm_sheet
V2_DIR = STEP5.runs_dir


def run_batches(out: Path | None) -> None:
    """Build the checker's batch messages, the private map and the sealed record, each written once.

    `--out DIR` writes everything into DIR instead: the rehearsal, and the re-run that must match byte for byte.
    Prints counts and hashes only, never an item.
    """
    salt = load_salt()
    split_record = json.loads(seal.SPLIT_FILE.read_text(encoding="utf-8"))
    checked = set(split_record["groups"]["main"] + split_record["groups"]["heldout"])
    real = [d for d in json.loads(seal.SEALED_DRAFTS_FILE.read_text(encoding="utf-8")) if d["id"] in checked]
    plants = json.loads(seal.SEALED_PLANTS_FILE.read_text(encoding="utf-8"))
    chunks = {chunk["id"]: chunk for chunk in load_chunks()}
    # every id the whole-corpus check used (its reviewer files and the confirm sheet), plus the instructions'
    # example id: a batch id may match none of them
    taken = set(json.loads(candidates.MAP_FILE.read_text(encoding="utf-8"))) | {"k7q2mz"}
    messages, private = batches.build(real, plants, chunks, salt, split_record["seed"], taken)
    record = batches.seal_record(
        messages, private, salt, seal.sha256_file(RUNS_V2_FILE), seal.sha256_file(CONFIRM_SHEET)
    )
    batch_dir = out / "batches" if out else batches.BATCH_DIR
    seal_file = out / batches.SEAL_FILE.name if out else batches.SEAL_FILE
    for path in [seal_file, batch_dir / batches.PRIVATE_FILE.name]:
        if path.exists():
            raise seal.SealError(f"{path.name} already exists: the batches are sealed once")
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / batches.INSTRUCTIONS_FILE.name).write_text(batches.INSTRUCTIONS, encoding="utf-8", newline="\n")
    for number, text in enumerate(messages, start=1):
        (batch_dir / f"batch_{number:02d}.txt").write_text(text, encoding="utf-8", newline="\n")
    write_once(private, batch_dir / batches.PRIVATE_FILE.name, seal.SealError)
    write_once(record, seal_file, seal.SealError)
    print(f"{record['items']} items {record['items_by_kind']}; {len(messages)} batches")
    print(f"items per batch {[b['items'] for b in record['batches']]}; order attempts {record['order_attempts']}")
    print(f"instructions {record['instructions_sha256'][:16]}; written {seal_file.name} and {len(messages)} messages")


def run_batch_check(number: str, reply_file: str) -> None:
    """Check one saved reply against its batch: every problem, then verdict counts; never which items are which."""
    private = json.loads(batches.PRIVATE_FILE.read_text(encoding="utf-8"))
    expected = private["batches"][int(number) - 1]
    result = batches.validate_reply(Path(reply_file).read_text(encoding="utf-8"), expected)
    status = "VALID" if not result["problems"] else f"INVALID ({len(result['problems'])} problems)"
    print(f"batch {int(number)}: {status}; {result['rows']} rows for {len(expected)} items; {result['counts']}")
    if not result["in_order"]:
        print("  note: rows are not in the order given (allowed, reported)")
    for problem in result["problems"]:
        print(f"  {problem}")


REVEAL_FILE = seal.RESULTS_DIR / "key_seal_reveal.json"
# the reply file that counts for each batch, per checker (batch 1's first outside-checker reply was set aside
# when the route changed to a logged-in chat, so its second reply counts)
CHECKER_REPLIES = {
    "chatgpt": [
        batches.REPLY_DIR / ("batch_01_try2.txt" if n == 1 else f"batch_{n:02d}_try1.txt") for n in range(1, 10)
    ],
    "deepseek": [batches.REPLY_DIR / f"dpsk_batch_{n:02d}_try1.txt" for n in range(1, 10)],
}
CHECKER_ROUTES = {
    "chatgpt": "chatgpt.com, logged in, temporary chat, unpersonalized; model self-reported GPT-6 (unverified)",
    "deepseek": "DeepSeek web chat, DeepThink mode, a new chat per batch",
}
DISCLOSURES = [
    "the plant pool's per-stratum counts were shown at the sample stop, so items from a stratum with no plant were knowably real",
    "at the whole-corpus check, 35 items (plants among them) were discussed in depth with the assistant, who knew the plants; ChatGPT saw 15 of them in temporary chats",
    "a question seen twice in the batches was knowably real (re-checks are drawn from real questions only)",
    "each checker's FAIL counts were visible before the reveal, which bounded its catch count",
    "the plants were revealed before the human review, so no human catch rate exists",
]


def run_reveal() -> None:
    """Verify the sealed hashes with the salt, compute every catch rate, write the reveal record once."""
    private = json.loads(batches.PRIVATE_FILE.read_text(encoding="utf-8"))
    checkers = {}
    for name, files in CHECKER_REPLIES.items():
        verdicts = {}
        for number, path in enumerate(files, start=1):
            text = path.read_text(encoding="utf-8")
            if batches.validate_reply(text, private["batches"][number - 1])["problems"]:
                raise seal.SealError(f"{name} reply {path.name} is not valid")
            verdicts.update({row["id"]: row["verdict"] for row in batches.parse_reply(text)})
        replies = {path.name: seal.sha256_file(path) for path in files}
        checkers[name] = {"verdicts": verdicts, "route": CHECKER_ROUTES[name], "replies": replies}
    mapping = json.loads(candidates.MAP_FILE.read_text(encoding="utf-8"))
    step5_id_of = {entry["item"]: opaque for opaque, entry in mapping.items()}
    flagged = set()
    for path in sorted((V2_DIR / "translated").glob("*.json")):
        for entry in json.loads(path.read_text(encoding="utf-8"))["items"]:
            if entry["flag"]:
                flagged.add(mapping[entry["id"]]["item"])
    record = reveal.build(
        private,
        checkers,
        flagged,
        step5_id_of,
        json.loads((drafts.REAL_LOG.parent / "plant_codes.json").read_text(encoding="utf-8")),
        json.loads(seal.SEALED_PLANTS_FILE.read_text(encoding="utf-8")),
        load_salt(),
        json.loads(seal.DRAFTS_SEAL_FILE.read_text(encoding="utf-8")),
        json.loads(batches.SEAL_FILE.read_text(encoding="utf-8")),
        seal.sha256_file(batches.SEAL_FILE),
        DISCLOSURES,
    )
    write_once(record, REVEAL_FILE, seal.SealError)
    for name, rate in record["catch_rates"].items():
        print(f"{name}: caught {rate['plants_caught']} of 10; missed {rate.get('missed', '-')}")
    print(f"written {REVEAL_FILE.name}")


def review_items(stage: Stage = STEP5) -> dict[str, dict]:
    """Every reviewer file of a stage, by opaque id."""
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(stage.review_dir.glob("*.json"))}


def run_runs(out: Path | None) -> None:
    """Pack the reviewer files into runs and record the plan with the prompt's hash, once."""
    items = review_items()
    # sorted opaque ids: an order with no link to item, group or plant, since the ids themselves are random
    sizes = [(item_id, reviewer.estimate_tokens(serialise(items[item_id]))) for item_id in sorted(items)]
    runs = reviewer.pack(sizes)
    size_of = dict(sizes)
    record = {
        "previous_sha256": seal.sha256_file(candidates.SUMMARY_FILE),
        "prompt_sha256": reviewer.prompt_sha256(),
        "run_token_budget": reviewer.RUN_TOKEN_BUDGET,
        "chars_per_token": reviewer.CHARS_PER_TOKEN,
        "runs": {f"r{n:02d}": ids for n, ids in enumerate(runs, start=1)},
        "estimated_tokens": {f"r{n:02d}": sum(size_of[i] for i in ids) for n, ids in enumerate(runs, start=1)},
    }
    target = out / RUNS_FILE.name if out else RUNS_FILE
    write_once(record, target, seal.SealError)
    per_run = [len(ids) for ids in runs]
    print(f"{len(runs)} runs for {len(items)} items; items per run {min(per_run)} to {max(per_run)}")
    print(
        f"estimated tokens per run max {max(record['estimated_tokens'].values())}; prompt {record['prompt_sha256'][:16]}"
    )
    print(f"written {target.name}")


def run_plan() -> dict:
    plan = json.loads(RUNS_FILE.read_text(encoding="utf-8"))
    if plan["prompt_sha256"] != reviewer.prompt_sha256():
        raise seal.SealError("the reviewer prompt changed since the run plan was written: a new plan is needed")
    return plan


def run_prompt(run_id: str) -> None:
    """Print one run's prompt (paths only, no passage text)."""
    ids = run_plan()["runs"][run_id]
    inputs = [str(candidates.REVIEW_DIR / f"{item_id}.json") for item_id in ids]
    print(reviewer.render(inputs, str(RUN_OUTPUT_DIR / f"{run_id}.json")))


def run_validate(run_id: str) -> None:
    """Check one run's output; counts and problem types only."""
    ids = run_plan()["runs"][run_id]
    items = review_items()
    result = reviewer.validate(reviewer.load_output(RUN_OUTPUT_DIR / f"{run_id}.json"), {i: items[i] for i in ids})
    status = "VALID" if not result["problems"] else f"INVALID ({len(result['problems'])} problems)"
    print(f"{run_id}: {status}; {len(ids)} items, {result['also_answers']} also-answers, {result['flagged']} flagged")
    for problem in result["problems"]:
        print(f"  {problem}")


def round_decisions(round_number: int) -> Path:
    """The verdicts that decide which drafts a round replaces: the step 6 joint reading for round 1, the
    reading of round N-1's replacements for round N."""
    if round_number == 1:
        return replacements.DECISIONS_FILE
    return replacements.REPLACEMENTS_DIR / f"round_{round_number - 1}_decisions.jsonl"


def earlier_items(round_number: int) -> list[dict]:
    return [
        i for n in range(1, round_number) for i in json.loads(replacements.items_file(n).read_text(encoding="utf-8"))
    ]


def run_replace_plan(round_number: int, out: Path | None) -> None:
    """Choose where each replacement of a round is drafted from (rule 9 order), every STOP checked; written once."""
    decisions_path = round_decisions(round_number)
    failed_ids = replacements.failed_in_review(replacements.read_decisions(decisions_path))
    if round_number == 1:
        sources = {i["item"]: i for i in item_set(False)[0]}
        sealed = {d["id"]: d for d in json.loads(seal.SEALED_DRAFTS_FILE.read_text(encoding="utf-8"))}
    else:
        sources = {i["item"]: i for i in item_set(False, round_number - 1)[0]}
        sealed = {d["id"]: d for d in replacements.check_sealed(round_number - 1)}
    unknown = [i for i in failed_ids if i not in sources or i not in sealed]
    if unknown:
        raise replacements.ReplacementError(f"failed items with no sealed draft in this round: {', '.join(unknown)}")
    failed = [{**sources[i], "chunk_id": sealed[i]["chunk_id"]} for i in failed_ids]
    record = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    reserves = {key: stratum["reserve"] for key, stratum in record["strata"].items()}
    plant_pool = json.loads(PLANT_FILE.read_text(encoding="utf-8"))["plants"]
    plant_pmcids = {article["pmcid"] for articles in plant_pool.values() for article in articles}
    before = earlier_items(round_number)
    used = {i["pmcid"] for i in before if i["from_reserve"]}

    def reserve_chunks(pmcid: str) -> list[str]:
        # only an article out of chunks reaches the reserve: the tokenizer is loaded for that case alone
        from navigator.answer_key.sample import chunk_order, eligible_chunks

        eligible, _ = eligible_chunks(load_chunks(), load_context().measure)
        return chunk_order(pmcid, eligible.get(pmcid, []))

    groups = json.loads(seal.SPLIT_FILE.read_text(encoding="utf-8"))["groups"]
    items = replacements.plan_round(
        round_number, failed, groups, reserves, plant_pmcids, used, len(before), reserve_chunks
    )
    target = out / replacements.items_file(round_number).name if out else replacements.items_file(round_number)
    write_once(items, target, replacements.ReplacementError)
    print(
        f"round {round_number}: {len(items)} replacements (all rounds {len(before) + len(items)} of {replacements.REPLACEMENT_LIMIT})"
    )
    for item in items:
        where = "reserve article" if item["from_reserve"] else "same article"
        print(
            f"  {item['item']} replaces {item['replaces']} ({item['group']}, {item['stratum']}; {where}, {len(item['chunks'])} chunks in order)"
        )
    print(f"written {target.name} (git-ignored); next: show {' '.join(i['item'] for i in items)}")


def run_replace_seal(round_number: int, previous: Path | None, out: Path | None) -> None:
    """Seal one round's replacement drafts BEFORE any check reads them: the committed record and the drafts."""
    if previous is None:
        if round_number != 1:
            raise replacements.ReplacementError("round 2 onward: name the record this seal follows with --previous")
        previous = REVEAL_FILE
    items, log_file = item_set(False, round_number)
    chunks = {chunk["id"]: chunk for chunk in load_chunks()}
    counters = checks.query_counters()

    def recheck(draft: dict) -> dict:
        chunk = chunks[draft["chunk_id"]]
        return checks.check_draft(draft, chunk["body"], counters, header=chunk["header"])

    inputs = {"items": replacements.items_file(round_number), "decisions": round_decisions(round_number)}
    record, sealed = replacements.build_seal(
        round_number,
        items,
        drafts.read_log(log_file),
        sealed_before(round_number),
        seal.sha256_file(previous),
        replacements.inputs_hashes(inputs),
        len(earlier_items(round_number)),
        recheck,
    )
    sealed_target = out / replacements.sealed_file(round_number).name if out else replacements.sealed_file(round_number)
    seal_target = out / replacements.seal_file(round_number).name if out else replacements.seal_file(round_number)
    write_once(sealed, sealed_target, replacements.ReplacementError)
    write_once(record, seal_target, replacements.ReplacementError)
    print(f"sealed round {round_number}: {record['count']} drafts, sha256 {record['drafts_sha256'][:16]}")
    print(f"replacements {record['replacements']}; previous {previous.name}")
    print(f"written {seal_target.name} (committed) and the sealed drafts (git-ignored)")


CONFIRM_SEAL_FILE = seal.RESULTS_DIR / "key_seal_confirm.json"
FLAG_READINGS_FILE = KEY_DIR / "review" / "flag_readings.jsonl"
READING_SET_FILE = KEY_DIR / "review" / "reading_set.json"


def complete_sheet(stage: Stage) -> list[dict]:
    """The decisions of one confirm sheet, refused unless every expected mark is decided."""
    expected = [tuple(pair) for pair in json.loads(stage.confirm_expected.read_text(encoding="utf-8"))]
    result = confirm.check(stage.confirm_sheet.read_text(encoding="utf-8"), expected)
    if result["problems"]:
        raise seal.SealError(f"{stage.name} confirm sheet is not complete: run confirm-check")
    return result["decisions"]


def run_confirm_seal(out: Path | None) -> None:
    """Seal every decision the key rests on (confirm sheets, readings, additions, flag readings), once."""
    rounds = [n for n in range(1, replacements.MAX_ROUNDS + 1) if replacements.sealed_file(n).exists()]
    if rounds != [1]:
        # only round 1 ran; a round 2 would need its sheet and reading wired in here first
        raise seal.SealError(f"the confirm seal is wired for replacement round 1 only, found rounds {rounds}")
    if not round_decisions(2).exists():
        raise seal.SealError("round 1 has no reading yet")
    failed = replacements.failed_in_review(replacements.read_decisions(round_decisions(2)))
    if failed:
        raise seal.SealError(f"round 1 replacements failed ({', '.join(failed)}): replace them before the freeze")
    stage = replacement_round(1)
    sheets = [
        ("step5_sheet", complete_sheet(STEP5), json.loads(STEP5.map_file.read_text(encoding="utf-8"))),
        ("round1_sheet", complete_sheet(stage), json.loads(stage.map_file.read_text(encoding="utf-8"))),
    ]
    review_file, round_file = replacements.DECISIONS_FILE, round_decisions(2)
    inputs = {
        "step5_confirm_sheet": STEP5.confirm_sheet,
        "round1_confirm_sheet": stage.confirm_sheet,
        "step6_decisions": review_file,
        "round1_decisions": round_file,
        "flag_readings": FLAG_READINGS_FILE,
    }
    round_items = [i["item"] for i in json.loads(replacements.items_file(1).read_text(encoding="utf-8"))]
    record = confirm_seal.build(
        seal.sha256_file(stage.runs_record),
        {name: seal.sha256_file(path) for name, path in inputs.items()},
        sheets,
        replacements.read_decisions(review_file),
        json.loads(READING_SET_FILE.read_text(encoding="utf-8"))["order"],
        replacements.read_decisions(round_file),
        round_items,
        sheets[1][2],
        replacements.read_decisions(FLAG_READINGS_FILE),
    )
    target = out / CONFIRM_SEAL_FILE.name if out else CONFIRM_SEAL_FILE
    write_once(record, target, seal.SealError)
    print(f"counts {record['counts']}; gold sets with additions {len(record['gold'])}")
    print(
        f"over the limit of {record['gold_limit']}: {record['gold_sizes_over_limit']}; exception {record['gold_exception']}"
    )
    differ = {
        group: sorted(i for i, v in rows.items() if "first_reading" in v) for group, rows in record["verdicts"].items()
    }
    print(f"first verdict differs from final: {differ}; flag readings {record['flag_readings']}")
    print(f"written {target.name} (previous {stage.runs_record.name})")


def logged_results(items: list[dict], log: list[dict]) -> dict[str, dict]:
    """Per item, the check result the drafting log recorded for its sealed (last passing) attempt."""
    results = {}
    for item in items:
        position = drafts.chunk_position(item["item"], log)
        passing = [e for e in drafts.attempts_on(item["item"], position, log) if not e["result"]["rejects"]]
        if passing:
            results[item["item"]] = passing[-1]["result"]
    return results


def run_freeze(out: Path | None) -> None:
    """Freeze the answer key into three fingerprinted files, each written once (every rule checked first)."""
    confirm_record = json.loads(CONFIRM_SEAL_FILE.read_text(encoding="utf-8"))
    for name, path in {
        "step5_confirm_sheet": STEP5.confirm_sheet,
        "round1_confirm_sheet": replacement_round(1).confirm_sheet,
        "step6_decisions": replacements.DECISIONS_FILE,
        "round1_decisions": round_decisions(2),
        "flag_readings": FLAG_READINGS_FILE,
    }.items():
        if seal.sha256_file(path) != confirm_record["inputs_sha256"][name]:
            raise freeze.FreezeError(f"{path.name} changed after the confirm seal")
    sample_list, real_log = item_set(False)
    round_list, round_log = item_set(False, 1)
    logged = logged_results(sample_list, drafts.read_log(real_log))
    logged |= logged_results(round_list, drafts.read_log(round_log))
    chunks = {chunk["id"]: chunk for chunk in load_chunks()}
    counters = checks.query_counters()

    def recheck(draft: dict) -> dict:
        chunk = chunks[draft["chunk_id"]]
        return checks.check_draft(draft, chunk["body"], counters, header=chunk["header"])

    plants = json.loads(seal.SEALED_PLANTS_FILE.read_text(encoding="utf-8"))
    plant_pool = json.loads(PLANT_FILE.read_text(encoding="utf-8"))["plants"]
    files = freeze.build(
        json.loads(seal.SPLIT_FILE.read_text(encoding="utf-8"))["groups"],
        {d["id"]: d for d in json.loads(seal.SEALED_DRAFTS_FILE.read_text(encoding="utf-8"))},
        {d["id"]: d for d in replacements.check_sealed(1)},
        {i["item"]: i for i in sample_list},
        {i["item"]: i for i in round_list},
        chunks,
        confirm_record,
        seal.sha256_file(CONFIRM_SEAL_FILE),
        {p["id"] for p in plants},
        {a["pmcid"] for articles in plant_pool.values() for a in articles},
        recheck,
        logged,
    )
    targets = {group: (out or seal.RESULTS_DIR) / name for group, name in freeze.FILE_NAMES.items()}
    for path in targets.values():
        if path.exists():
            raise seal.SealError(f"{path.name} already exists: the key is frozen once")
    for group, record in files.items():
        write_once(record, targets[group], seal.SealError)
        sources = {}
        for question in record["questions"]:
            sources[question["verdict"]["source"]] = sources.get(question["verdict"]["source"], 0) + 1
        sizes = {}
        for question in record["questions"]:
            sizes[question["gold_size"]] = sizes.get(question["gold_size"], 0) + 1
        print(f"{group}: {record['count']} ({record['status']}), fingerprint {record['fingerprint'][:16]}")
        print(f"  verdict sources {dict(sorted(sources.items()))}; gold sizes {dict(sorted(sizes.items()))}")
    print(f"written {', '.join(p.name for p in targets.values())}")


REPORT_FILE = seal.RESULTS_DIR / "key_report.json"
REPORT_SOURCES = [
    "key_seal_confirm.json",
    "key_seal_reveal.json",
    "key_seal_batches.json",
    "key_seal_drafts.json",
    "key_seal_replacements_1.json",
    "key_candidates.json",
    "key_candidates_filtered.json",
    "key_review_runs_v2.json",
    "key_candidates_replacements_1.json",
    "key_candidates_filtered_replacements_1.json",
    "key_review_runs_replacements_1.json",
]


def run_report(out: Path | None) -> None:
    """Write key_report.json once: counts computed from the frozen key, others copied with their source hashes."""
    files = {g: json.loads((seal.RESULTS_DIR / n).read_text(encoding="utf-8")) for g, n in freeze.FILE_NAMES.items()}
    for group, record in files.items():
        if freeze.fingerprint(record["questions"]) != record["fingerprint"]:
            raise seal.SealError(f"{freeze.FILE_NAMES[group]}: its fingerprint does not match its questions")
    paths = {name: seal.RESULTS_DIR / name for name in REPORT_SOURCES + list(freeze.FILE_NAMES.values())}
    hashes = {name: seal.sha256_file(path) for name, path in paths.items()}
    hashes["reading_set.json (private)"] = seal.sha256_file(READING_SET_FILE)
    sources = {name: json.loads(paths[name].read_text(encoding="utf-8")) for name in REPORT_SOURCES}
    reading_set = json.loads(READING_SET_FILE.read_text(encoding="utf-8"))
    record = report.build(files, sources, hashes, reading_set)
    target = out / REPORT_FILE.name if out else REPORT_FILE
    write_once(record, target, seal.SealError)
    computed = record["computed_from_key"]
    print(f"code checks {json.dumps(computed['code_checks'], ensure_ascii=False)[:400]}")
    print(f"gold sets {computed['gold_sets_checked_questions']}")
    print(f"sampled-PASS misses {record['sampled_pass_misses']}; replacements {record['replacements']['counts']}")
    print(f"written {target.name}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m navigator.answer_key")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs="*", help="items for show; a drafts file for check; item reason evidence")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing record")
    parser.add_argument("--out", type=Path, help="write into this folder instead (the re-run comparison)")
    parser.add_argument("--plants", action="store_true", help="drafts: report the plant items")
    parser.add_argument(
        "--budget", type=int, help="runs2: tokens per run (step 5 default 60000; a round uses step 5's)"
    )
    parser.add_argument("--round", type=int, default=0, help="drafts and the step 5 commands: one replacement round")
    parser.add_argument("--previous", type=Path, help="replace-seal, round 2 on: the record this seal follows")
    args = parser.parse_args()
    try:
        if args.command == "sample":
            run_sample(args.overwrite, args.out)
        elif args.command == "show":
            run_show(args.args)
        elif args.command == "check":
            run_check(Path(args.args[0]))
        elif args.command == "skip":
            run_skip(*args.args)
        elif args.command == "drafts":
            if args.round:
                run_round_drafts(args.round)
            else:
                run_drafts(args.plants)
        elif args.command == "seal":
            run_seal(args.out)
        elif args.command == "split":
            run_split(args.out)
        elif args.command == "candidates":
            run_candidates(args.out, args.round)
        elif args.command == "report":
            run_report(args.out)
        elif args.command == "freeze":
            run_freeze(args.out)
        elif args.command == "confirm-seal":
            run_confirm_seal(args.out)
        elif args.command == "classes-in":
            run_classes_in(args.round)
        elif args.command == "runs":
            run_runs(args.out)
        elif args.command == "prompt":
            run_prompt(args.args[0])
        elif args.command == "validate":
            run_validate(args.args[0])
        elif args.command == "filter":
            run_filter(args.out, args.round)
        elif args.command == "runs2":
            run_runs2(args.out, args.budget, args.round)
        elif args.command == "prompt2":
            run_prompt2(args.args[0], stage_for(args.round))
        elif args.command == "validate2":
            run_validate2(args.args[0], stage_for(args.round))
        elif args.command == "confirm-sheet":
            run_confirm_sheet(stage_for(args.round))
        elif args.command == "confirm-check":
            run_confirm_check(stage_for(args.round))
        elif args.command == "batches":
            run_batches(args.out)
        elif args.command == "batch-check":
            run_batch_check(*args.args)
        elif args.command == "reveal":
            run_reveal()
        elif args.command == "replace-plan":
            run_replace_plan(int(args.args[0]), args.out)
        elif args.command == "replace-seal":
            run_replace_seal(int(args.args[0]), args.previous, args.out)
    except (
        SampleError,
        RecordError,
        drafts.DraftError,
        seal.SealError,
        replacements.ReplacementError,
        confirm_seal.ConfirmSealError,
        freeze.FreezeError,
    ) as error:
        print(f"STOP: {error}")
        sys.exit(2)


if __name__ == "__main__":
    main()
