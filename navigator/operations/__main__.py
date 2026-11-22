"""The operations commands: `python -m navigator.operations measure [--record]`.

`measure` runs the cost-and-speed measurement over the 85 main questions and writes a preview you can read.
`measure --record` promotes that preview, unchanged, to the permanent write-once record. The throwaway-index check lives here too (`throwaway-check`).

"""

from __future__ import annotations

# argparse: the command-line options; sys: the exit status
import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m navigator.operations", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    measure = sub.add_parser(
        "measure", help="the cost-and-speed measurement (needs the GPU, the models and the search key)"
    )
    measure.add_argument(
        "--record", action="store_true", help="promote the preview, unchanged, to the permanent record"
    )
    check = sub.add_parser(
        "throwaway-check",
        help="practise every index maintenance job on a throwaway copy (--preview first; the live run writes to Pinecone)",
    )
    check.add_argument("--preview", action="store_true", help="print the plan and the numbers; no Pinecone call")
    check.add_argument("--go", action="store_true", help="run it for real: creates and deletes a throwaway index")
    check.add_argument(
        "--record", action="store_true", help="promote the last result, unchanged, to the permanent record"
    )
    args = parser.parse_args(argv)
    if args.command == "throwaway-check":
        return run_throwaway(args)
    from navigator.operations import measure as run  # imported here so --help works without the models' libraries

    if args.command == "measure":
        if args.record:
            print(f"written once: {run.promote().relative_to(run.ROOT).as_posix()}")
            return 0
        print(
            "Loading the models and the index handle (about 15 s), then 1 warm-up and 85 measured searches (about 10 minutes) ..."
        )
        record, path = run.run_live()
        show(record["summary"])
        print(f"preview written: {path.relative_to(run.ROOT).as_posix()} (read it, then run `measure --record`)")
    return 0


def show(summary: dict) -> None:
    """The numbers that matter, in a few lines (the preview file holds the rest)."""
    whole, wall = summary["whole_search_seconds"], summary["wall_seconds"]
    per = summary["per_search"]
    print(
        f"whole search over {whole['n']} questions: median {whole['p50']:.2f} s, 95th percentile {whole['p95']:.2f} s, slowest {whole['slowest']:.2f} s"
    )
    print(f"  (outer wall time: median {wall['p50']:.2f} s, slowest {wall['slowest']:.2f} s)")
    for name, stats in summary["stage_seconds"].items():
        print(f"  {name:22} median {stats['p50']:.3f} s   95th {stats['p95']:.3f} s")
    print(
        f"per search: {per['read_units_counted_mean']:.2f} read units counted ({per['read_units_official_mean']:.2f} by the official rule), "
        f"{per['returned_bytes_mean'] / 1000:.1f} KB returned, Pinecone's own time {per['pinecone_server_ms_mean']:.0f} ms"
    )
    line = summary["lines"]["pinecone_counted"]
    print(f"free plan: {line['searches_per_month']} searches a month fit; {line['binding_limit']} binds first")
    if per["unmetered_calls"] or per["unsized_calls"]:
        print(
            f"WARNING: {per['unmetered_calls']} calls reported no usage and {per['unsized_calls']} had no size: the counted figures are a floor"
        )


def run_throwaway(args: argparse.Namespace) -> int:
    """The `throwaway-check` command: preview (no call), live (needs --go), or promote the last result."""
    import datetime
    import json

    from navigator.operations import throwaway_index_check as check

    if args.record:
        print(f"written once: {check.promote().relative_to(check.ROOT).as_posix()}")
        return 0
    if args.preview or not args.go:
        plan = check.preview()
        print(json.dumps({k: v for k, v in plan.items() if k != "sample"}, indent=1))
        print("sample:", json.dumps(plan["sample"]["topics"]), f"({plan['sample']['chunks']} chunks)")
        print("roles:", json.dumps(plan["sample"]["roles"]))
        if not args.preview:
            print("nothing was run: add --go to run it for real (it creates and deletes a throwaway Pinecone index)")
        return 0
    from navigator import retrieval as cfg
    from navigator.retrieval.__main__ import connect

    prepared = check.prepare()
    plan = check.preview()
    pc = connect()
    run = check.run_live(pc, pc.index(name=cfg.INDEX_NAME), prepared)
    result = check.build_result(run, plan, datetime.date.today().isoformat())
    path = check.write_result(result)
    for entry in result["steps"]:
        print(("PASS " if entry["ok"] else "FAIL ") + entry["step"])
    print(f"passed: {result['passed']}; result written: {path.relative_to(check.ROOT).as_posix()}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
