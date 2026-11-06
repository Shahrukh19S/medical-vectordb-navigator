"""Tokenizer probe: count the 10 seeded audit articles with all five tokenizers, BEFORE any chunk exists.

What it answers (each a number the chunker's settings depend on):
- which tokenizers are really different (vocabulary hash, and whether their counts ever differ);
- which binding tokenizer counts HIGHEST, block by block and section by section: the counting rule takes the
  highest per chunk, so the one that is usually highest is the one the budget is really cut against;
- tokens per word under the counting rule (feeds the pre-registered stop window on the total chunk count);
- how long counting takes, MEASURED per article, and the full-run time estimated from it.

Why these 10 articles: they are the seeded part of the committed audit set (one per topic x article-type
bucket, 10 publishers), fixed before any chunk existed, so the probe cannot be steered toward easy text.

Run (offline, after `python -m navigator.chunks.fetch`):  uv run python -m navigator.chunks.probe
Writes `results/chunk_probe.json` (counts only, never article text); refuses to overwrite without --overwrite.
"""

# argparse: the --overwrite flag
import argparse

# json: read the audit set and the clean text, write the report
import json

# sys: UTF-8 console output (tokenizer pieces such as the SentencePiece marker are not in cp1252)
import sys

# time.perf_counter: measured counting time per article
import time

# collections.Counter: tallies of which tokenizer counted highest
from collections import Counter

# collections.abc.Callable: a counter is any function text -> token count (real tokenizer or test fake)
from collections.abc import Callable

# importlib.metadata.version: library versions recorded with the result
from importlib.metadata import version

# pathlib.Path: report and input locations
from pathlib import Path

# navigator.records: the shared record writer (leak scan, no overwrite without the flag, LF line ends)
from navigator import records
from navigator.chunks import BODY_TOKENS, RESULTS_DIR, SECTION_SEPARATOR
from navigator.chunks.fetch import snapshot_path
from navigator.chunks.models import CANDIDATES, binds, read_limit
from navigator.chunks.tokens import count, load_all, special_tokens, vocab_hash
from navigator.text import ARTICLES_FILE, AUDIT_SET_FILE

PROBE_FILE = RESULTS_DIR / "chunk_probe.json"


def probe_pmcids(audit_set: dict) -> list[str]:
    """The seeded entries of the audit set (one per topic x bucket), in their committed order."""
    return [a["pmcid"] for a in audit_set["articles"] if a["why"].startswith("seeded")]


def highest(counts: dict[str, int], keys: list[str]) -> list[str]:
    """Every key among `keys` whose count is the maximum (ties all listed)."""
    top = max(counts[k] for k in keys)
    return [k for k in keys if counts[k] == top]


def probe_article(article: dict, counters: dict[str, Callable[[str], int]], binding: list[str]) -> dict:
    """Counts for one article: per model, under the counting rule, and who counted highest.

    Blocks are counted one by one (no special tokens). A top-level section's count is the sum of its blocks:
    exact enough to rank tokenizers and to see how many sections exceed the body budget (joined-text counts
    are the chunker's job). `binding` lists the models whose limit binds the budget.
    """
    words = 0
    totals = Counter()
    rule_tokens = 0  # sum over blocks of the highest binding count (the counting rule, block by block)
    block_top = Counter()
    sections: dict[str, Counter] = {}
    longest_block = 0
    for block in article["blocks"]:
        counts = {key: counter(block["text"]) for key, counter in counters.items()}
        words += len(block["text"].split())
        totals.update(counts)
        rule = max(counts[k] for k in binding)
        rule_tokens += rule
        longest_block = max(longest_block, rule)
        block_top.update(highest(counts, binding))
        sections.setdefault(block["path"].split(SECTION_SEPARATOR)[0], Counter()).update(counts)
    section_top = Counter()
    over_budget = 0
    for section_counts in sections.values():
        section_top.update(highest(section_counts, binding))
        over_budget += max(section_counts[k] for k in binding) > BODY_TOKENS
    return {
        "pmcid": article["pmcid"],
        "blocks": len(article["blocks"]),
        "sections": len(sections),
        "words": words,
        "tokens": dict(totals),
        "rule_tokens": rule_tokens,
        "longest_block_rule_tokens": longest_block,
        "sections_over_body_budget": over_budget,
        "block_highest": dict(block_top),
        "section_highest": dict(section_top),
    }


def summarise(per_article: list[dict], keys: list[str]) -> dict:
    """Pool the per-article results: tokens per word per model and under the rule, and the highest tallies."""
    words = sum(a["words"] for a in per_article)
    block_top, section_top = Counter(), Counter()
    for a in per_article:
        block_top.update(a["block_highest"])
        section_top.update(a["section_highest"])
    return {
        "words": words,
        "blocks": sum(a["blocks"] for a in per_article),
        "sections": sum(a["sections"] for a in per_article),
        "tokens_per_word": {k: round(sum(a["tokens"][k] for a in per_article) / words, 4) for k in keys},
        "rule_tokens": sum(a["rule_tokens"] for a in per_article),
        "rule_tokens_per_word": round(sum(a["rule_tokens"] for a in per_article) / words, 4),
        "block_highest": dict(block_top),
        "section_highest": dict(section_top),
        "sections_over_body_budget": sum(a["sections_over_body_budget"] for a in per_article),
        "longest_block_rule_tokens": max(a["longest_block_rule_tokens"] for a in per_article),
    }


def run(articles_file: Path = ARTICLES_FILE, audit_file: Path = AUDIT_SET_FILE) -> dict:
    """Load the five tokenizers offline, probe the 10 seeded articles, and return the report."""
    pmcids = probe_pmcids(json.loads(audit_file.read_text(encoding="utf-8")))
    wanted = set(pmcids)
    by_id = {}
    with articles_file.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["pmcid"] in wanted:
                by_id[record["pmcid"]] = record
    tokenizers = load_all()
    models = {}
    for spec in CANDIDATES:
        limit = read_limit(snapshot_path(spec), spec)
        tok = tokenizers[spec.key]
        models[spec.key] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "role": spec.role,
            "input_form": spec.input_form,
            "limit": limit.limit,
            "limit_source": limit.source,
            "binds": binds(limit.limit),
            "vocab_size": tok.get_vocab_size(),
            "vocab_hash": vocab_hash(tok),
            "special_tokens": special_tokens(tok),
        }
    binding = [k for k, m in models.items() if m["binds"]]
    keys = list(models)

    per_article, seconds = [], Counter()
    for pmcid in pmcids:
        article = by_id[pmcid]
        # timed separately per tokenizer: each counts every block once, the unit of work the chunker repeats
        for key, tok in tokenizers.items():
            start = time.perf_counter()
            for block in article["blocks"]:
                count(tok, block["text"])
            seconds[key] += time.perf_counter() - start
        counters = {key: (lambda text, t=tok: count(t, text)) for key, tok in tokenizers.items()}
        per_article.append(probe_article(article, counters, binding))

    summary = summarise(per_article, keys)
    # distinct tokenizers: same vocabulary hash AND identical counts on every probed block
    groups: dict[str, list[str]] = {}
    for key, m in models.items():
        groups.setdefault(m["vocab_hash"], []).append(key)
    identical_counts = {
        h: all(a["tokens"][ks[0]] == a["tokens"][k] for a in per_article for k in ks) for h, ks in groups.items()
    }
    one_pass = sum(seconds.values())
    corpus_words = json.loads((RESULTS_DIR / "text_report.json").read_text(encoding="utf-8"))["kept_words"]
    return {
        "probe_set": {"source": audit_file.name, "pmcids": pmcids},
        "versions": {"tokenizers": version("tokenizers"), "transformers": version("transformers")},
        "body_tokens": BODY_TOKENS,
        "models": models,
        "binding": binding,
        "vocabulary_groups": [
            {"models": ks, "vocab_hash": h, "identical_counts": identical_counts[h]} for h, ks in groups.items()
        ],
        "summary": summary,
        "timing": {
            "seconds_per_model": {k: round(v, 3) for k, v in seconds.items()},
            "seconds_one_pass_all_models": round(one_pass, 3),
            "corpus_words": corpus_words,
            # scaled by words (articles vary in length); the chunker counts each block once and re-counts
            # every finished chunk, so about two passes
            "estimated_full_run_seconds_two_passes": round(2 * one_pass * corpus_words / summary["words"], 1),
        },
        "per_article": per_article,
    }


def write_report(report: dict, path: Path = PROBE_FILE, overwrite: bool = False) -> None:
    """Write the probe record through the shared writer, like every other record: it leak-scans the text,
    refuses to replace an existing file without `overwrite`, and writes LF line ends on every platform. The JSON
    layout (2-space indent, keys in insertion order) is the one the committed record already uses."""
    records.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", path, overwrite)


def main(argv: list[str] | None = None) -> int:
    """Run the probe, write the report (no overwrite without the flag), print the headline numbers."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m navigator.chunks.probe", description=__doc__.split("\n")[0])
    parser.add_argument("--overwrite", action="store_true", help="replace an existing results/chunk_probe.json")
    args = parser.parse_args(argv)
    if PROBE_FILE.exists() and not args.overwrite:
        print(f"{PROBE_FILE.name} exists; pass --overwrite to replace it")
        return 1
    report = run()
    write_report(report, PROBE_FILE, args.overwrite)
    s, t = report["summary"], report["timing"]
    print(f"probe: {len(report['per_article'])} articles, {s['words']} words, {s['blocks']} blocks")
    for key, m in report["models"].items():
        print(
            f"  {key:15s} limit {m['limit']:5d} binds={m['binds']!s:5s} vocab {m['vocab_size']:6d} "
            f"hash {m['vocab_hash']} specials {m['special_tokens']} tokens/word {s['tokens_per_word'][key]}"
        )
    print(f"  groups: {[(g['models'], g['identical_counts']) for g in report['vocabulary_groups']]}")
    print(f"  rule tokens/word {s['rule_tokens_per_word']}; highest by block {s['block_highest']}")
    print(f"  highest by section {s['section_highest']}; sections over {BODY_TOKENS}: {s['sections_over_body_budget']}")
    print(
        f"  timing {t['seconds_per_model']}; full run (2 passes) about {t['estimated_full_run_seconds_two_passes']} s"
    )
    print(f"wrote {PROBE_FILE.relative_to(PROBE_FILE.parents[1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
