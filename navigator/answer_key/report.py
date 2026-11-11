"""The key report (step 8(d)): every count the M2b Done-when names, in one committed file, results/key_report.json.

Two kinds of number, kept apart so a reader can trace each one:

- COMPUTED here from the three frozen key files (sizes, gold sets, routes, measures, flags, verdict sources);
- COPIED from an earlier committed record (catch rates, re-check agreement, candidate counts, drafting counts,
  replacement counts). Each copied block names its source file, and the report lists the SHA-256 of every
  source, so a number can always be checked against the record it came from.

The report also writes out, in full, the rules the evaluation must follow with the key: the held-out discipline and the
trigger rule (with its formula) that decides whether the 45 extension questions are ever checked.
A measurement that was planned but never taken is reported as "not measured", never estimated.
"""

from navigator.answer_key.freeze import GROUPS

HELD_OUT_RULES = [
    "The 20 held-out questions open only by name (key_loader.load_key('heldout', reason=...)); each opening writes a numbered opening record.",
    "Held-out results may not inform the evaluation's metric or k, the keyword (BM25) settings, or any prompt: those are fixed on the 85 main questions first.",
    "Held-out is scored once, after every choice above is fixed, and its result is reported beside main, never used to change a choice.",
]
TRIGGER_RULE = {
    "rule": "After the evaluation's first run on the 85 main questions, the 45 extension questions are checked only if the half-width of the paired difference between the two compared searches is over 0.09.",
    "formula": "half-width = 1.96 x sqrt(((b + c) / n - ((b - c) / n) squared) / n), with n = 85 and b, c the two discordant counts (questions one search finds and the other misses)",
    "threshold": 0.09,
    "n": 85,
    "reported_intervals": "the exact McNemar method; the formula above only decides whether to check more",
    "if_checked": "the same instructions, fresh plants, the blind rule, the whole-corpus check as run (number filter, blind classification, check-item, the confirm protocol), the step 6 reading; failures DROPPED, never replaced (no drafting after results exist); the final extension n and per-stratum losses reported",
}


def spread(values: list[float]) -> dict:
    """Minimum, median and maximum of a list (median of the sorted list, the upper one for an even count)."""
    ordered = sorted(values)
    return {"min": ordered[0], "median": ordered[len(ordered) // 2], "max": ordered[-1]}


def tally(values) -> dict:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: str(kv[0])))


def key_counts(files: dict[str, dict]) -> dict:
    """Everything computed from the frozen key files themselves."""
    per_group = {}
    for group in GROUPS:
        questions = files[group]["questions"]
        measures = [q["measures"] for q in questions]
        per_group[group] = {
            "questions": len(questions),
            "status": files[group]["status"],
            "fingerprint": files[group]["fingerprint"],
            "per_stratum": tally(q["stratum"] for q in questions),
            "verdict_sources": tally(q["verdict"]["source"] for q in questions),
            "gold_sizes": tally(q["gold_size"] for q in questions),
            "replacements": sorted(q["id"] for q in questions if "replaces" in q),
            "overlap_with_kept_terms": spread([m["overlap_with_terms"] for m in measures]),
            "overlap_without_kept_terms": spread([m["overlap_without_terms"] for m in measures]),
            "longest_copied_run": spread([m["longest_copied_run"] for m in measures]),
            "kept_term_share": spread([m["kept_share"] for m in measures]),
        }
    every = [q for group in GROUPS for q in files[group]["questions"]]
    checked = [q for q in every if q["status"] == "CHECKED"]
    also = [m for q in checked for m in q["gold_also"]]
    kept_term_words = [len(term.split()) for q in every for term in q["kept_terms"]]
    return {
        "per_group": per_group,
        "code_checks": {
            "questions_rechecked_at_freeze": len(every),
            "rejects": "0: the freeze stops on any reject, so every key question passes every code check",
            "copied_runs_of_4_or_more_words_outside_kept_terms": sum(
                q["measures"]["longest_copied_run"] >= 4 for q in every
            ),
            "kept_terms_over_4_words": sum(n > 4 for n in kept_term_words),
            "kept_terms_longest_words": max(kept_term_words) if kept_term_words else 0,
            "flags": [{"id": q["id"], "group": q["group"], **flag} for q in every for flag in q["flags"]],
        },
        "gold_sets_checked_questions": {
            "questions": len(checked),
            "with_other_chunks": sum(q["gold_size"] > 1 for q in checked),
            "other_chunks": len(also),
            "sizes": tally(q["gold_size"] for q in checked),
            "other_chunks_by_route": tally(route for m in also for route in m["routes"]),
            "other_chunks_found_only_by_article_route": sum(m["routes"] == ["article"] for m in also),
            "other_chunks_by_decision": tally(m["decided"] for m in also),
            "over_the_limit_kept": sorted(q["id"] for q in checked if "gold_exception" in q),
        },
        "plant_ids_in_key": sum(q["id"].startswith("p") for q in every),
    }


def sampled_pass_misses(reading_set: dict, joint: dict) -> dict:
    """The miss count on the sampled PASSes: sampled questions (read although no checker flagged them) that the
    joint reading FAILED. Reported, never a trigger: the plant bar already covers a weak checker."""
    sampled = reading_set["sample"]
    failed = sorted(item for item in sampled if joint[item]["final"] == "FAIL")
    return {"sampled": len(sampled), "failed_at_reading": len(failed), "items": failed}


def build(files: dict[str, dict], sources: dict[str, dict], source_sha256: dict[str, str], reading_set: dict) -> dict:
    """The report. `sources`: the earlier committed records by file name; `source_sha256`: their hashes."""
    confirm = sources["key_seal_confirm.json"]
    reveal = sources["key_seal_reveal.json"]
    rounds = sources["key_seal_replacements_1.json"]
    joint = confirm["verdicts"]["step6_joint_reading"]
    checkers = {
        name: {
            key: reveal["catch_rates"][name][key]
            for key in ("plants_caught", "real_entries_failed", "recheck_agreement", "route")
            if key in reveal["catch_rates"][name]
        }
        for name in reveal["catch_rates"]
    }
    return {
        "key_files": {
            group: {"count": files[group]["count"], "fingerprint": files[group]["fingerprint"]} for group in GROUPS
        },
        "source_sha256": dict(sorted(source_sha256.items())),
        "computed_from_key": key_counts(files),
        "drafting": {
            "source": "key_seal_drafts.json, key_seal_replacements_1.json",
            "sampled_150": sources["key_seal_drafts.json"]["real"]["drafting"],
            "replacement_round_1": rounds["drafting"],
        },
        "replacements": {
            "source": "key_seal_replacements_1.json, key_seal_confirm.json",
            "rounds": 1,
            "round_cap": 2,
            "replaced": rounds["replaces"],
            "counts": rounds["replacements"],
            "from_reserve": rounds["from_reserve"],
            "round_1_failures": sorted(
                i for i, v in confirm["verdicts"]["round1_reading"].items() if v["final"] == "FAIL"
            ),
            "stop_fired": None,
        },
        "whole_corpus_check": {
            "source": "key_candidates*.json, key_candidates_filtered*.json, key_review_runs_v2.json, key_review_runs_replacements_1.json, key_seal_confirm.json",
            "step5": {
                "items": sources["key_candidates.json"]["items"],
                "candidates_total": sources["key_candidates.json"]["candidates_total"],
                "candidates_per_item": sources["key_candidates.json"]["candidates_per_item"],
                "route_hits": sources["key_candidates.json"]["route_hits"],
                "after_number_filter": sources["key_candidates_filtered.json"]["candidates_after"],
                "runs": len(sources["key_review_runs_v2.json"]["runs"]),
            },
            "replacement_round_1": {
                "items": sources["key_candidates_replacements_1.json"]["items"],
                "candidates_total": sources["key_candidates_replacements_1.json"]["candidates_total"],
                "after_number_filter": sources["key_candidates_filtered_replacements_1.json"]["candidates_after"],
                "runs": len(sources["key_review_runs_replacements_1.json"]["runs"]),
            },
            "reviewer_prompt_sha256": sources["key_review_runs_v2.json"]["prompt_sha256"],
            "every_run_valid": "each run passed validate2 (every id once, every label real, every quote an exact substring of its candidate, the check-item marked) before its marks were used",
            "decisions": confirm["counts"],
            "gold_sets_over_limit": confirm["gold_sizes_over_limit"],
            "gold_exception": confirm["gold_exception"],
            "generic_replaced": 0,
        },
        "checkers": {
            "source": "key_seal_reveal.json, key_seal_batches.json",
            "trust_bar": reveal["trust_bar"],
            "catch_rates": checkers,
            "human_catch_rate": reveal["human_catch_rate"],
            "batches": len(sources["key_seal_batches.json"]["batches"]),
            "items_by_kind": sources["key_seal_batches.json"]["items_by_kind"],
            "instructions_sha256": sources["key_seal_batches.json"]["instructions_sha256"],
            "trust_rule_applied": "neither outside checker reached the bar (ChatGPT 5, DeepSeek 5, either 6 of 10); after the plants were revealed, the reading followed the checker that met it, the whole-corpus reviewer (8 of 10): every flagged real question plus the first 20 percent of the rest",
            "disclosures": reveal["disclosures"],
        },
        "sampled_pass_misses": sampled_pass_misses(reading_set, joint),
        "readings_that_differed": {item: v for item, v in sorted(joint.items()) if "first_reading" in v},
        "timing": {
            "drafting_pilot": "median 0.25, max 0.41 minutes per draft (10 drafts, the drafter's wall-clock incl. tool calls)",
            "checker_pilot": "not timed: the review was to be timed once, over the full reading set, instead",
            "review": "not measured: one timing over the full reading set was planned, and none was taken",
        },
        "held_out_rules": HELD_OUT_RULES,
        "trigger_rule": TRIGGER_RULE,
    }
