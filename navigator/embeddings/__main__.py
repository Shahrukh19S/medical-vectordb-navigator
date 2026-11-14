"""Command line for the embedding stage (offline; run `python -m navigator.embeddings.weights` once first).

    uv run python -m navigator.embeddings pilot [--overwrite]   time the 3 chunk encoders on 1,000 seeded chunks
    uv run python -m navigator.embeddings build [--model KEY]   embed every frozen chunk (all 3 encoders, or one)

    uv run python -m navigator.embeddings seal [--preview]      fix the scoring rules, inputs and code (once)
    uv run python -m navigator.embeddings score                 score every search on the main questions (once)

`seal` writes `results/key_judged_ids.json` and `results/embedding_seal.json`, each once; `--preview` writes
both to the git-ignored `results/scratch/` instead, to read before the permanent write. `score` refuses
without the seal or if any file it pins changed, then writes `results/embedding_scores_main.json` once. The
timing record goes to the git-ignored
`results/scratch/embedding_timing.json` and is replaced only with --overwrite. `build` writes each encoder's
vectors to the git-ignored `data/embeddings/<key>.npy` and its committed record to
`results/embedding_run_<key>.json`, both once: a second build of the same encoder stops before any work.
A failed stop prints `STOP: ...`, exits 2 and leaves no new file for that encoder.
"""

# argparse: the sub-commands and their flags
import argparse

# os: set offline mode before the Hugging Face libraries are imported, so no run can reach the network
import os

# sys: exit code 2 on a stop
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

# imported after offline mode is set above, so the Hugging Face libraries never reach the network
from navigator.answer_key.key_loader import load_key
from navigator.answer_key.sample import load_chunks
from navigator.embeddings.build import (
    CHUNK_ENCODERS,
    TIMING_FILE,
    RunError,
    full_run,
    refuse_existing,
    timing_record,
    write_timing,
)
from navigator.embeddings.seal import SealError, write_seal


def run_seal(preview: bool) -> None:
    """Write the judged ids and the seal (or their previews), then print what was fixed."""
    chunks = load_chunks()
    summary = write_seal(load_key("main"), {chunk["id"] for chunk in chunks}, preview=preview)
    counts = summary["counts"]
    print(
        f"judged ids: {counts['questions']} questions, {counts['judged_ids_total']} ids "
        f"(per question {counts['per_question_min']} to {counts['per_question_max']}, median "
        f"{counts['per_question_median']}); labels resolving to no frozen chunk: "
        f"{counts['labels_resolving_to_no_frozen_chunk']}"
    )
    print(f"written {summary['judged'].name} and {summary['seal'].name} (body sha256 {summary['body_sha256'][:12]}...)")
    if preview:
        print("preview only: results/scratch/ (git-ignored); the real seal is written without --preview")


def run_score_command() -> None:
    """Score every search under the seal and print the summary lines and the winner."""
    # imported here: loading the scoring code is only needed by this command
    from navigator.embeddings.score import run_score

    record = run_score(load_key("main"), load_chunks())
    for name, s in record["summaries"].items():
        print(
            f"{name:15s} hit counts {s['hit_counts']}  Wilson {s['primary_wilson_95']}  MRR {s['mrr_value']}  "
            f"unjudged {s['mean_unjudged_share']}  article hits {s['article_hit_count']}"
        )
    c = record["comparisons"]
    print(f"difference ({c['primary_difference']['order']}): {c['primary_difference']}")
    print(f"McNemar p {c['primary_mcnemar_p']}; trigger {c['trigger']}")
    print(f"winner: {record['winner']['winner']}  ({'; '.join(record['winner']['steps'])})")


def run_pilot(overwrite: bool) -> None:
    """Time each chunk encoder, write the record, print one line per encoder."""
    if TIMING_FILE.exists() and not overwrite:
        raise SystemExit(f"STOP: {TIMING_FILE.name} already exists; pass --overwrite to re-measure")
    record = timing_record(load_chunks())
    write_timing(record, overwrite)
    machine = record["machine"]
    print(
        f"machine: {machine['device']}, compute capability {machine.get('compute_capability')}, "
        f"{machine.get('gpu_memory_gib')} GiB, torch {machine['torch']}"
    )
    for key, s in record["encoders"].items():
        print(
            f"{key:15s} {s['dtype']}  {s['chunks_per_second']:7.2f} chunks/s  {s['tokens_per_second']:9.1f} tokens/s  "
            f"median batch {s['median_batch_seconds']:.3f} s  peak {s.get('peak_gpu_memory_gib')} GiB  "
            f"load {s['load_seconds']} s  -> full run about {s['projected_full_run_minutes']} min (INFERRED)"
        )
    print(f"written {TIMING_FILE.name} (git-ignored scratch)")


def run_build(keys: tuple[str, ...]) -> None:
    """Embed every chunk with each encoder in `keys`, one after another, printing one line per finished run.

    Every encoder is checked for existing output BEFORE the first one starts, so a run of all three never stops
    an hour in on the third.
    """
    for key in keys:
        refuse_existing(key)
    chunks = load_chunks()
    for key in keys:
        record = full_run(key, chunks)
        run, vectors = record["run"], record["vectors"]
        print(
            f"{key:15s} {vectors['shape']} {vectors['dtype']}  {run['embedding_seconds'] / 60:6.1f} min  "
            f"{run['chunks_per_second']:6.2f} chunks/s  peak {run['peak_gpu_memory_gib']} GiB  "
            f"spot check {record['spot_check']['min_cosine_alone_vs_saved']}  sha256 {vectors['sha256'][:12]}..."
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m navigator.embeddings")
    commands = parser.add_subparsers(dest="command", required=True)
    pilot = commands.add_parser("pilot", help="time the chunk encoders on 1,000 seeded chunks")
    pilot.add_argument("--overwrite", action="store_true", help="replace an earlier timing record")
    build = commands.add_parser("build", help="embed every frozen chunk, once per encoder")
    build.add_argument("--model", choices=CHUNK_ENCODERS, help="one encoder only (default: all three)")
    seal = commands.add_parser("seal", help="fix the scoring rules, inputs and code before any score")
    seal.add_argument("--preview", action="store_true", help="write to results/scratch/ instead (replaceable)")
    commands.add_parser("score", help="score every search on the main questions, under the seal")
    args = parser.parse_args()
    try:
        if args.command == "pilot":
            run_pilot(args.overwrite)
        elif args.command == "build":
            run_build((args.model,) if args.model else CHUNK_ENCODERS)
        elif args.command == "seal":
            run_seal(args.preview)
        elif args.command == "score":
            run_score_command()
    except (RunError, SealError) as stop:
        print(f"STOP: {stop}")
        sys.exit(2)


if __name__ == "__main__":
    main()
