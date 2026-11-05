"""Command line for clean text: `uv run python -m navigator.text <command>`.

Commands are added step by step; each one is described in `navigator/text/__init__.py`.
"""

# argparse: the command-line interface
import argparse

# json: read the built clean-text file back for `show`
import json

# sys: exit codes and the error stream
import sys

# pathlib.Path: the --out folder
from pathlib import Path

# the shared record writer (leak scan + no silent overwrite) and this package's pieces
from navigator import records
from navigator.text import ARTICLES_FILE, AUDIT_SET_FILE, INVENTORY_FILE, REPORT_FILE
from navigator.text.audit import AUDIT_SEED, audit_set
from navigator.text.build import (
    TooShortError,
    articles_jsonl,
    build_report,
    checked,
    extract_all,
    fingerprint,
    load_known_titles,
)
from navigator.text.checks import QualityError
from navigator.text.extract import ExtractError
from navigator.text.inventory import build_inventory
from navigator.text.source import RawFileError, load_articles


def run_inventory(overwrite: bool) -> int:
    """Inventory all manifest articles and write `results/text_inventory.json`."""
    try:
        report = build_inventory(load_articles())
    except RawFileError as error:
        print(f"inventory stopped: {error}", file=sys.stderr)
        return 1
    records.write_record(report, INVENTORY_FILE, overwrite)
    print(
        f"inventory: {report['articles']} articles, {report['distinct_section_titles']} distinct section titles, "
        f"{len(report['sec_types'])} sec-types, {len(report['boxes'])} boxes; written {INVENTORY_FILE.name}"
    )
    return 0


def run_build(overwrite: bool, out: Path | None = None) -> int:
    """Extract all manifest articles; write the clean text (git-ignored) and the report (committed).

    `out` writes both files into another folder instead, for the freeze's re-run: a second build into a
    temporary folder must match the frozen files byte for byte.
    """
    articles_file = out / ARTICLES_FILE.name if out else ARTICLES_FILE
    report_file = out / REPORT_FILE.name if out else REPORT_FILE
    try:
        extracted = extract_all(load_articles())
        checks = checked(extracted)
    except (RawFileError, ExtractError, TooShortError, QualityError) as error:
        print(f"build stopped, nothing written: {error}", file=sys.stderr)
        return 1
    jsonl = articles_jsonl(extracted)
    frozen = fingerprint(jsonl)
    report = build_report(extracted, load_known_titles(INVENTORY_FILE), checks, frozen)
    # Both files are checked before either is written, so a refusal never leaves one without the other.
    for path in (articles_file, report_file):
        if path.exists() and not overwrite:
            raise records.RecordError(f"{path.name} already exists; pass --overwrite to replace it")
    records.write_text(jsonl, articles_file, overwrite)
    records.write_record(report, report_file, overwrite)
    print(f"build: {report['articles']} articles, {report['kept_words']} kept words, {report['blocks']} blocks")
    print(
        f"fingerprint {frozen['fingerprint'][:16]} (text {frozen['articles_jsonl_sha256'][:12]}, "
        f"rules {frozen['rule_settings_sha256'][:12]})"
    )
    print(
        f"written {articles_file.name} and {report_file.name}" + (f" to {out}" if out else " (clean text git-ignored)")
    )
    return 0


def run_report() -> int:
    """Print the main figures of the committed report."""
    report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    print(f"{report['articles']} articles, {report['kept_words']} kept words, {report['blocks']} blocks")
    print("dropped words per reason:")
    for reason, count in sorted(report["dropped_words"].items(), key=lambda kv: -kv[1]):
        print(f"  {count:>8}  {reason}")
    print("counts:")
    for name, count in report["counts"].items():
        print(f"  {count:>8}  {name}")
    kept = sorted(report["per_article"].items(), key=lambda kv: kv[1]["kept_words"])
    print("fewest kept words: " + ", ".join(f"{p} ({e['kept_words']})" for p, e in kept[:5]))
    print(f"unreviewed kept titles: {len(report['unreviewed_titles'])}")
    checks = report["checks"]
    print("quality checks (must be zero): " + json.dumps(checks["stops"], sort_keys=True))
    print("debris as written in the source (kept): " + json.dumps(checks["debris_as_written"], sort_keys=True))
    print("residual untagged citations: " + json.dumps(checks["residual_untagged_citations"], sort_keys=True))
    print(f"repeats listed: {len(checks['repeats'])}; blocks under 10 words: {len(checks['short_blocks'])}")
    print("other scripts: " + ", ".join(checks["other_scripts"]))
    low = checks["lowest_kept_share"]
    print("lowest kept share: " + ", ".join(f"{e['pmcid']} ({e['kept_share']:.0%})" for e in low))
    return 0


def run_show(pmcids: list[str]) -> int:
    """Print articles' clean text with their section paths, for reading against the article's PMC page."""
    wanted = set(pmcids)
    with ARTICLES_FILE.open(encoding="utf-8") as handle:
        found = [a for a in map(json.loads, handle) if a["pmcid"] in wanted]
    for article in found:
        print(f"=== {article['pmcid']}: {article['title']}")
        path = None
        for block in article["blocks"]:
            if block["path"] != path:
                path = block["path"]
                print(f"\n## {path}")
            marker = "" if block["kind"] == "paragraph" else f"[{block['kind']}] "
            print(f"{marker}{block['text']}\n")
    missing = wanted - {a["pmcid"] for a in found}
    if missing:
        print(f"not in {ARTICLES_FILE.name}: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    return 0


def run_audit_set(seed: int, overwrite: bool) -> int:
    """Choose the audit articles from the seed and the report, print them and record them."""
    report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    picked = audit_set(load_articles(), report, seed)
    records.write_record({"seed": seed, "articles": picked}, AUDIT_SET_FILE, overwrite)
    for number, entry in enumerate(picked, 1):
        print(f"{number:>2}. {entry['pmcid']}  {entry['why']}  [{entry['journal']}, {entry['publisher_prefix']}]")
        print(f"    {entry['pmc_url']}  ({entry['kept_words']} kept words)")
    print(f"written {AUDIT_SET_FILE.name} (seed {seed})")
    return 0


def main(argv: list[str] | None = None) -> int:
    # The console may not be UTF-8 (Windows cp1252); clean text holds Greek letters, dashes and accents.
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m navigator.text", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("inventory", help="count what the manifest articles' XML contains")
    inventory.add_argument("--overwrite", action="store_true", help="replace an existing inventory report")
    build = commands.add_parser("build", help="extract clean text for every manifest article")
    build.add_argument("--overwrite", action="store_true", help="replace the existing clean text and report")
    build.add_argument("--out", type=Path, help="write both files into this folder instead (the freeze re-run)")
    commands.add_parser("report", help="print the main figures of the clean-text report")
    show = commands.add_parser("show", help="print articles' clean text with section paths")
    show.add_argument("pmcids", nargs="+", help="one or more PMC ids, for example PMC10009416")
    audit = commands.add_parser("audit-set", help="choose and record the articles for the text audit")
    audit.add_argument("--seed", type=int, default=AUDIT_SEED, help=f"shuffle seed (default {AUDIT_SEED})")
    audit.add_argument("--overwrite", action="store_true", help="replace an existing audit set")
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            return run_inventory(args.overwrite)
        if args.command == "build":
            return run_build(args.overwrite, args.out)
        if args.command == "report":
            return run_report()
        if args.command == "show":
            return run_show(args.pmcids)
        if args.command == "audit-set":
            return run_audit_set(args.seed, args.overwrite)
    except records.RecordError as error:
        print(error, file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
