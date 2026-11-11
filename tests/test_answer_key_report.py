"""Tests for the key report: counts computed from the key files, copied counts carried with their sources, the
sampled-PASS miss count, and the rules the evaluation must follow written out. All offline.
"""

from navigator.answer_key.report import TRIGGER_RULE, build, key_counts, sampled_pass_misses, spread

MEASURES = {"overlap_with_terms": 0.5, "overlap_without_terms": 0.4, "longest_copied_run": 2, "kept_share": 0.1}


def question(item_id, group, size=1, **extra):
    also = [
        {"chunk_id": f"x{n}", "routes": ["article"] if n else ["span", "article"], "decided": "step5_sheet"}
        for n in range(size - 1)
    ]
    record = {
        "id": item_id,
        "group": group,
        "stratum": "t|a",
        "status": "UNCHECKED" if group == "extension" else "CHECKED",
        "gold_size": size,
        "gold_also": also,
        "kept_terms": ["NAFLD", "UK Biobank"],
        "measures": MEASURES,
        "flags": [],
        "verdict": {"source": "unchecked" if group == "extension" else "checkers_pass"},
    }
    return record | extra


def files():
    groups = {
        "main": [question("s000", "main", 3), question("s001r1", "main", replaces="s001")],
        "heldout": [question("s002", "heldout", 5, gold_exception="gold-set size only")],
        "extension": [
            question("s003", "extension", flags=[{"code": "repeats_span_number", "detail": "2", "reading": "fine"}])
        ],
    }
    return {
        g: {"questions": q, "status": q[0]["status"], "count": len(q), "fingerprint": g * 4} for g, q in groups.items()
    }


def test_counts_come_from_the_key_files():
    counts = key_counts(files())
    gold = counts["gold_sets_checked_questions"]
    assert gold["questions"] == 3 and gold["with_other_chunks"] == 2 and gold["other_chunks"] == 6
    assert gold["sizes"] == {1: 1, 3: 1, 5: 1} and gold["over_the_limit_kept"] == ["s002"]
    assert gold["other_chunks_found_only_by_article_route"] == 4
    assert counts["per_group"]["main"]["replacements"] == ["s001r1"]
    assert (
        counts["code_checks"]["kept_terms_longest_words"] == 2 and counts["code_checks"]["kept_terms_over_4_words"] == 0
    )
    assert counts["code_checks"]["flags"] == [
        {"id": "s003", "group": "extension", "code": "repeats_span_number", "detail": "2", "reading": "fine"}
    ]
    assert counts["plant_ids_in_key"] == 0
    planted = files()
    planted["main"]["questions"].append(question("p3", "main"))
    assert key_counts(planted)["plant_ids_in_key"] == 1


def test_a_sampled_question_failed_at_the_reading_is_a_miss_and_a_flagged_one_is_not():
    reading_set = {"sample": ["s005", "s006"], "flagged": ["s007"], "order": ["s005", "s006", "s007"]}
    joint = {"s005": {"final": "PASS"}, "s006": {"final": "FAIL"}, "s007": {"final": "FAIL"}}
    assert sampled_pass_misses(reading_set, joint) == {"sampled": 2, "failed_at_reading": 1, "items": ["s006"]}


def test_the_spread_is_min_median_max():
    assert spread([3, 1, 2]) == {"min": 1, "median": 2, "max": 3}


def test_the_report_carries_its_sources_and_the_rules_for_m3():
    catch = {"plants_caught": 5, "real_entries_failed": 2, "recheck_agreement": {"pairs": 11, "same_verdict": 11}}
    sources = {
        "key_seal_confirm.json": {
            "verdicts": {
                "step6_joint_reading": {"s005": {"final": "PASS", "first_reading": "UNSURE"}},
                "round1_reading": {},
            },
            "counts": {"step5_sheet": {"CONFIRM": 57, "REJECT": 3}},
            "gold_sizes_over_limit": {"s002": 5},
            "gold_exception": {"item": "s002"},
        },
        "key_seal_reveal.json": {
            "catch_rates": {"chatgpt": catch},
            "trust_bar": "8 of 10",
            "human_catch_rate": "x",
            "disclosures": [],
        },
        "key_seal_replacements_1.json": {
            "drafting": {},
            "replaces": {},
            "replacements": {"all_rounds": 3},
            "from_reserve": [],
        },
        "key_seal_drafts.json": {"real": {"drafting": {"passed": 150}}},
        "key_seal_batches.json": {"batches": [1, 2], "items_by_kind": {}, "instructions_sha256": "i"},
        "key_candidates.json": {"items": 115, "candidates_total": 5251, "candidates_per_item": {}, "route_hits": {}},
        "key_candidates_filtered.json": {"candidates_after": 3823},
        "key_review_runs_v2.json": {"runs": {"r01": []}, "prompt_sha256": "p"},
        "key_candidates_replacements_1.json": {"items": 3, "candidates_total": 146},
        "key_candidates_filtered_replacements_1.json": {"candidates_after": 112},
        "key_review_runs_replacements_1.json": {"runs": {"x1r01": []}},
    }
    record = build(
        files(), sources, {"key_seal_confirm.json": "h"}, {"sample": ["s005"], "flagged": [], "order": ["s005"]}
    )
    assert record["source_sha256"] == {"key_seal_confirm.json": "h"}
    assert record["checkers"]["catch_rates"]["chatgpt"]["recheck_agreement"]["same_verdict"] == 11
    assert record["whole_corpus_check"]["step5"]["after_number_filter"] == 3823
    assert record["readings_that_differed"] == {"s005": {"final": "PASS", "first_reading": "UNSURE"}}
    assert "not measured" in record["timing"]["review"]
    assert (
        record["trigger_rule"] == TRIGGER_RULE
        and TRIGGER_RULE["threshold"] == 0.09
        and "1.96" in TRIGGER_RULE["formula"]
    )
    assert any("may not inform" in rule for rule in record["held_out_rules"])
