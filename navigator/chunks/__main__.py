"""Command line for the chunk stage (offline; run `python -m navigator.chunks.fetch` once first).

    uv run python -m navigator.chunks edge-set   [--overwrite]   list the edge-case set (before any check)
    uv run python -m navigator.chunks edge-check [--overwrite]   chunk the listed articles with every check
    uv run python -m navigator.chunks window     [--overwrite]   record the stop window on the full total
    uv run python -m navigator.chunks build      [--overwrite] [--out DIR]   the full build and its report
    uv run python -m navigator.chunks report                     print the committed report's key numbers
    uv run python -m navigator.chunks show PMC...                print an article's chunks (header, body, tokens)
    uv run python -m navigator.chunks audit-set  [--overwrite]   the chunks read by hand (seed 2026 + flags)
    uv run python -m navigator.chunks show --audit               print every chunk of the audit set, with why

Records under results/ hold counts and article ids, never article text; every writer refuses to replace an
existing file without --overwrite. `build --out DIR` writes both files into DIR instead: the freeze re-run,
which must match the frozen files byte for byte. A failed stop prints `STOP: ...`, exits 2 and writes nothing.
"""

# argparse: the sub-commands and their flags
import argparse

# json: read the chunk file and the report
import json

# os: set offline mode before the Hugging Face libraries are imported, so no run can reach the network
import os

# sys: UTF-8 console output (tokenizer pieces and article text are not all in the Windows console's code page)
import sys

# pathlib.Path: the --out folder
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

# imported after offline mode is set above, so the Hugging Face libraries never reach the network
from navigator.chunks.audit import audit_set
from navigator.chunks.build import CHUNKS_FILE, REPORT_FILE, build, write
from navigator.chunks.fit import FitError
from navigator.chunks.run import RunError, edge_check, edge_set, load_context, window
from navigator.chunks.split import SplitError
from navigator.records import write_record

COMMANDS = ["edge-set", "edge-check", "window", "build", "report", "show", "audit-set"]
AUDIT_SET_FILE = REPORT_FILE.parent / "chunk_audit_set.json"
SEED = 2026  # fixed in the plan before any chunk existed


def run_build(overwrite: bool, out: Path | None) -> None:
    jsonl, report = build(load_context())
    chunks_file, report_file = write(jsonl, report, overwrite, out)
    frozen = report["frozen"]
    print(f"build: {report['articles']} articles, {report['chunks']} chunks (window {report['window']['allowed']})")
    print(
        f"fingerprint {frozen['fingerprint'][:16]} "
        f"(chunks {frozen['chunks_jsonl_sha256'][:12]}, settings {frozen['settings_sha256'][:12]})"
    )
    print(f"written {chunks_file.name} and {report_file.name}" + (f" to {out}" if out else " (chunks git-ignored)"))


def run_report() -> None:
    report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    print(f"{report['chunks']} chunks from {report['articles']} articles; window {report['window']['allowed']}")
    for key in (
        "chunks_per_article",
        "body_tokens_counting_rule",
        "header_tokens_counting_rule",
        "chunks_with_token_window_piece",
        "short_chunks",
        "headers",
        "join_adds_tokens_per_tokenizer",
        "highest_body_count_by_tokenizer",
        "smallest_headroom_per_model",
    ):
        print(f"  {key}: {report[key]}")


def read_chunks() -> list[dict]:
    with open(CHUNKS_FILE, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def run_audit_set(overwrite: bool) -> None:
    report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    entries = audit_set(read_chunks(), report["flags"], SEED)
    record = {"seed": SEED, "rule": "see navigator/chunks/audit.py", "entries": entries}
    write_record(record, AUDIT_SET_FILE, overwrite, RunError)
    for entry in entries:
        print(f"{entry['why']:40s} {entry['pmcid']} #{entry['order']}")
    print(f"wrote {AUDIT_SET_FILE.name}: {len(entries)} chunks")


def run_show(pmcids: list[str], audit: bool = False) -> None:
    why = {}
    if audit:
        why = {e["id"]: e["why"] for e in json.loads(AUDIT_SET_FILE.read_text(encoding="utf-8"))["entries"]}
    wanted = set(pmcids)
    chunks = {c["id"]: c for c in read_chunks()}
    order = list(why) if audit else [i for i, c in chunks.items() if c["pmcid"] in wanted]
    for chunk_id in order:
        chunk = chunks[chunk_id]
        reason = f"  [{why[chunk_id]}]" if audit else ""
        print(f"=== {chunk['pmcid']} #{chunk['order']}  id {chunk['id']}  tokens {chunk['tokens']}{reason}")
        print(chunk["header"])
        print("---")
        print(chunk["body"])
        print()


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m navigator.chunks")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("pmcids", nargs="*", help="for show: the articles to print")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing record")
    parser.add_argument("--audit", action="store_true", help="for show: print the audit set")
    parser.add_argument("--out", type=Path, help="for build: write both files into this folder instead")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            run_build(args.overwrite, args.out)
        elif args.command == "report":
            run_report()
        elif args.command == "show":
            run_show(args.pmcids, args.audit)
        elif args.command == "audit-set":
            run_audit_set(args.overwrite)
        elif args.command == "edge-set":
            for entry in edge_set(load_context(), args.overwrite)["entries"]:
                value = "" if entry["value"] is None else f"  {entry['value']} {entry['unit']}"
                print(f"{entry['criterion']:45s} {entry['pmcid']}{value}")
        elif args.command == "edge-check":
            record = edge_check(load_context(), args.overwrite)
            print(f"edge check: {record['articles']} articles, {record['chunks']} chunks, all checks passed")
            print(f"  cut paths reached: {record['cut paths reached']}")
            print(f"  never reached: {record['cut paths never reached'] or 'none'}")
            print(f"  smallest headroom under each limit: {record['smallest headroom under each limit']}")
        else:
            record = window(load_context(), args.overwrite)
            print(
                f"window: {record['probe_chunks']} chunks from {record['probe_kept_words']} words on the probe; "
                f"expected {record['expected_total']} for {record['corpus_kept_words']} words; "
                f"window {record['window'][0]} to {record['window'][1]}"
            )
    except (RunError, FitError, SplitError) as error:
        print(f"STOP: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
