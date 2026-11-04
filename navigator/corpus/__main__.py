"""Command line for the corpus pipeline: `uv run python -m navigator.corpus <command>`.

Commands are added stage by stage; each one is described in `navigator/corpus/__init__.py`.
"""

# argparse: the command-line interface
import argparse

# hashlib, json: read the frozen pool and fingerprint it
import hashlib
import json

# sys: exit codes
import sys

# time: how long the gate took (a run fact for the report, never written into the manifest)
import time

# datetime: the run date in the private run record
from datetime import UTC, datetime

# pathlib: the --out folder
from pathlib import Path

# the stages
import navigator
from navigator import records
from navigator.corpus import MANIFEST_DIR, RAW_DIR, RUNS_DIR, gate, next_run_path, outputs, pool, probe

RESULTS_FILE = navigator.PROJECT_ROOT / "results" / "corpus_gate.json"


def load_pool() -> tuple[dict, str]:
    """The frozen pool and the SHA-256 of its exact bytes."""
    data = pool.POOL_FILE.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def run_gate_command(offline: bool, out: str | None, overwrite: bool) -> int:
    """Gate the sample; write the outputs (unless a bucket fell short) and a private run record."""
    pool_data, sha256 = load_pool()
    out_dir = Path(out) if out else MANIFEST_DIR
    fetcher = probe.default_fetcher(offline)
    started = time.monotonic()
    result = gate.run_gate(
        fetcher, pool_data["records"], RAW_DIR, progress=lambda line: print(line, file=sys.stderr, flush=True)
    )
    facts = {
        "run_date_utc": datetime.now(UTC).strftime("%Y-%m-%d"),
        "default_out": out is None,
        "pool_sha256": sha256,
        "seconds": round(time.monotonic() - started, 1),
        "counters": result.counters,
        "shortfalls": result.shortfalls,
        "network_calls_per_host": fetcher.network_calls,
        "request_timing_per_host": fetcher.timing_summary(),
        "included": len(result.included),
        "excluded": len(result.excluded),
    }
    if result.shortfalls:
        # A bucket ran out of reserve: no manifest (a shortfall stops the run); the run record keeps every decision.
        facts["exclusions"] = result.excluded
    else:
        outputs.write_outputs(result, {**pool_data, "sha256": sha256}, out_dir, overwrite)
        if out is None:
            # The raw folder must hold exactly the corpus: remove XML of articles a rule has since excluded.
            facts["raw_files_removed"] = gate.prune_raw(RAW_DIR, result.included)
    run_path = next_run_path("gate")
    records.write_record(facts, run_path, overwrite=False)
    print(f"gate: {facts['included']} included, {facts['excluded']} excluded; shortfalls {result.shortfalls}")
    print(
        f"network calls {facts['network_calls_per_host']}; {facts['seconds']} s; run record: data/runs/{run_path.name}"
    )
    if not result.shortfalls:
        print(f"outputs written to {'manifest/' if out is None else 'the --out folder'}")
    return 1 if result.shortfalls else 0


def latest_default_gate_run() -> dict:
    """The newest gate run record that wrote to manifest/ (a reproducibility run into --out is not it)."""
    runs = sorted(RUNS_DIR.glob("gate_run*.json"), key=lambda p: int(p.stem.removeprefix("gate_run")))
    for path in reversed(runs):
        facts = json.loads(path.read_text(encoding="utf-8"))
        if facts.get("default_out") and not facts.get("shortfalls"):
            return facts
    raise SystemExit("no complete gate run into manifest/ found; run the gate first")


def run_report_command(overwrite: bool) -> int:
    """Compute the report from manifest/ and the gate's run facts; write results/corpus_gate.json."""
    manifest = json.loads((MANIFEST_DIR / "manifest.json").read_text(encoding="utf-8"))
    exclusions = outputs.read_exclusions(MANIFEST_DIR / "exclusions.csv")
    report = outputs.compute_report(manifest, exclusions, latest_default_gate_run())
    records.write_record(report, RESULTS_FILE, overwrite)
    print(outputs.print_report(report))
    print("report: results/corpus_gate.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m navigator.corpus", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe_cmd = commands.add_parser("probe", help="a few articles end to end; private run record")
    probe_cmd.add_argument("--fixtures", action="store_true", help="also write trimmed test fixtures")
    probe_cmd.add_argument("--offline", action="store_true", help="cache only; a cache miss is an error")
    pool_cmd = commands.add_parser("pool", help="snapshot every candidate to data/pool/; private run record")
    pool_cmd.add_argument("--offline", action="store_true", help="cache only; a cache miss is an error")
    pool_cmd.add_argument("--overwrite", action="store_true", help="replace an existing data/pool/pool.json")
    gate_cmd = commands.add_parser("gate", help="check the sample; write manifest/ (or --out); private run record")
    gate_cmd.add_argument("--offline", action="store_true", help="cache only; a cache miss is an error")
    gate_cmd.add_argument("--out", help="write the three output files to this folder instead of manifest/")
    gate_cmd.add_argument("--overwrite", action="store_true", help="replace existing output files")
    report_cmd = commands.add_parser("report", help="compute results/corpus_gate.json from manifest/")
    report_cmd.add_argument("--overwrite", action="store_true", help="replace an existing report")
    args = parser.parse_args(argv)

    if args.command == "gate":
        return run_gate_command(args.offline, args.out, args.overwrite)
    if args.command == "report":
        return run_report_command(args.overwrite)

    if args.command == "pool":
        record, path = pool.run_pool(probe.default_fetcher(args.offline), overwrite=args.overwrite)
        print(pool.print_summary(record))
        print(f"run record: data/runs/{path.name}")
        return 0
    if args.command == "probe":
        record, path = probe.run_probe(probe.default_fetcher(args.offline), with_fixtures=args.fixtures)
        print(probe.summarise(record))
        print(f"run record: data/runs/{path.name}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
