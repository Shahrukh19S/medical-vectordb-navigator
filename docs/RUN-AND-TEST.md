# Run and test

Every command a cloner can run, in pipeline order: what each one needs, how long it took on the original build, and
what it should print. Run every command from the repository folder. The README's Quickstart is the short version;
maintenance jobs on a live index are in [RUNBOOK.md](RUNBOOK.md).

What a command needs is marked as: **no key** (offline, or public downloads only), **Pinecone key**, **model keys**
(for written answers), or **paid** (each call is charged to your own account).

## Before you start

- Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/).
- An NVIDIA GPU. An older generation is enough: this project was built and measured on one several generations old,
  with 4 GB of memory. Without a GPU the same commands run on the CPU, much more slowly (not measured here).
- Copy `.env.example` to `.env` and fill in what you will use:
  - `PINECONE_API_KEY` for anything that touches the index (Pinecone's free Starter plan is enough).
  - For written answers, any one of: Google Cloud (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`, and a local
    sign-in with `gcloud auth application-default login`), an `OPENROUTER_API_KEY`, or a local Ollama model
    (`OLLAMA_API_BASE`). Missing ones are skipped by name.

## Install and test (no key)

```
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

`uv sync` installs PyTorch built for CUDA 12.8, a download of several GB the first time. Expected: `All checks
passed!`, every file already formatted, and no failed test. In a fresh clone (measured when this guide was written):
1,277 passed and 44 skipped. Each skip says what it needs: the article text or passages, the model weights or tokenizer
files, the keyword word list (all of which the rebuild below produces), or private files that are never published.

## Read the results without re-running anything (no key)

Every measured result is a JSON record in `results/`, written once. These commands only read.

- The answer evaluation's summary, computed from the committed records:
  `uv run python -m navigator.evaluation report`
- The fingerprint check on the 46 code files behind the held-out numbers (prints the pin id, `eb524d7931c0`, or names
  any file that changed):
  `uv run python -c "from navigator.evaluation import heldout_answers as h; h.check_pin(); print(h.pin_id())"`
- The search pipeline's seal (prints `seal OK`, or names the changed file):
  `uv run python -c "from navigator.retrieval.retrieval_seal import verify_seal; verify_seal(); print('seal OK')"`
- Which search setup won, and its hit counts:
  `uv run python -c "import json; r=json.load(open('results/retrieval_scores_main.json', encoding='utf-8')); print(r['winner']['winner']); print({s: v['primary_hit_count'] for s, v in r['summaries'].items()})"`
  Expected: `hybrid+medcpt-cross`, then the counts of 85 questions with a correct passage among the five handed on:
  dense 73, keyword 78, hybrid 79, hybrid+minilm-cross 82, hybrid+medcpt-cross 83.

## Run the local page: rebuild your own index

The article text is not redistributed, so a clone has no passages and no index. This route downloads the same 500
articles and builds the index in your own Pinecone account. It is the original build's command chain.

### 1. Put the candidate pool in place

Copy `manifest/pool.json` (the frozen list of 66,603 candidate articles the corpus was drawn from) to
`data/pool/pool.json`. The gate reads the pool only from that path and stops without it.

### Before a rebuild: records to move aside

Each of these commands writes its record once and refuses to replace it, so move these four committed records into a
folder outside `results/` first (for example `original-records/`):

- `results/embedding_run_bge-m3.json`
- `results/retrieval_index.json`
- `results/retrieval_terms_fallback.json`
- `results/retrieval_rankings_main.json`

Leave everything else in `results/` where it is: the index build reads the answer key and the embedding scores, and the
page reads `results/retrieval_scores_main.json`.

### 2. The command chain

1. **Download the articles** (no key; network; about 25 minutes on the original build's first run):
   `uv run python -m navigator.corpus gate --out <folder>`
   Expected: `gate: 500 included, 48 excluded; shortfalls []`. The article XML goes to the git-ignored `data/raw/`;
   `manifest.json`, `exclusions.csv` and `ATTRIBUTION.md` go to `<folder>` and should match the same three files in
   `manifest/` byte for byte. If an article has changed or been withdrawn at NCBI since 2026-11-04, the gate draws a
   replacement, the corpus differs, and the later steps will not match.
2. **Clean the text** (no key; offline; about 15 seconds):
   `uv run python -m navigator.text build --overwrite`
   Expected: `build: 500 articles, 2255452 kept words, 19227 blocks` and `fingerprint ad09e6fb83bfb615`.
3. **Download the tokenizer files** of the five models (no key; network; about 20 MB):
   `uv run python -m navigator.chunks.fetch`
   Expected: one line per model with its pinned commit and its files.
4. **Cut the passages** (no key; offline; about 4 to 5 minutes):
   `uv run python -m navigator.chunks build --overwrite`
   Expected: `build: 500 articles, 12364 chunks (window [9339, 15566])` and `fingerprint 8e6f4001160a48f8`.
5. **Download the model weights** of the four encoders (no key; network; about 3.3 GB into the git-ignored
   `.hf_cache/`):
   `uv run python -m navigator.embeddings.weights`
   Expected: four lines, each ending in `OK`. A damaged or changed file stops with an error naming it.
6. **Embed the passages** with the `bge-m3` model (no key; GPU; 60.5 minutes on the original build's GPU):
   `uv run python -m navigator.embeddings build --model bge-m3`
   Expected: one line, `bge-m3` with shape `[12364, 1024]`, `float32`, the minutes, `spot check 1.0` and the vector
   file's SHA-256. On other hardware that SHA-256 can differ from the original record's; that is expected.
7. **Create the index and upload a first batch** (Pinecone key):
   `uv run python -m navigator.retrieval index --pilot`
   Expected: 1,000 passages upserted, the canary rows found, then `Pilot done.` It refuses if an index named
   `navigator-bge-m3` already exists in your account.
8. **Upload the rest** (Pinecone key; about 85 seconds of upload on the original build):
   `uv run python -m navigator.retrieval index`
   Expected: the remaining 11,364 passages, 12,364 in all, then a parity check of Pinecone's search against an exact
   search (the original build: `hosted_hits` 83, `exact_hits` 83).
9. **Check the keyword weights locally** (no key; writes only to `results/scratch/`):
   `uv run python -m navigator.retrieval terms --fallback-preview`
   Expected: the fallback weights pass 18 of 20 test terms, and the choice is `fallback`.
10. **Fill the keyword weights into the index** (Pinecone key; about 2 minutes on the original build):
    `uv run python -m navigator.retrieval terms --fill`
    Expected: a word list of 54,409 words, 12,364 passages updated in 124 requests, and coverage 12,364 of 12,364.
11. **Download the reranker weights** (no key; network; about 529 MB):
    `uv run python -m navigator.retrieval.rerankers`
    Expected: two lines, `medcpt-cross` and `minilm-cross`, each ending in `OK`.
12. **Start the page** (Pinecone key; model keys for written answers): see [Use the page](#use-the-page-and-the-terminal).

All in all, about 170,000 Pinecone write units for the upload and the keyword weights together, under a tenth of the free
plan's 2,000,000 a month (read on the Pinecone console during the original build).

**Two errors you can ignore.** Steps 8 and 10 above re-encode the 85 test questions and compare them, bit for bit, with the
vectors recorded on the original machine; on other hardware they can end with a traceback whose last line is
`navigator.retrieval.index.BuildError: the re-encoded question vectors differ from the ones the embedding comparison scored`.
Step 10 can also end with `STOP: parity or the engine choice did not hold in Pinecone; no rankings frozen.` Both come
after your index and its keyword weights are complete: they only skip records that tie the original build to its
measured results, and the page reads neither of them. Go on to the next step.

### 3. Check your rebuild against the original (no key)

- After steps 2 and 4, `git status` should show no change to `results/text_report.json` or `results/chunk_report.json`:
  your clean text and passages then equal the original's byte for byte.
- After step 1, compare the gate's three files with `manifest/`, for example
  `git diff --no-index manifest/manifest.json <folder>/manifest.json`, which prints nothing when they match.

## Use the page and the terminal

- The local page (Pinecone key; model keys for written answers; the GPU):
  `uv run python -m navigator.ui`
  It loads the models (about 15 seconds) and prints a local address, usually http://127.0.0.1:7860. Expected: three
  tabs. **Search** has a question box, topic and publication type checkboxes, two year sliders, a journal box, an "Also
  write a cited answer" option and a Search button; a search shows the five best passages with their citations and a
  line of stage times. **Cost and speed** and **What we measured** show the measured results from `results/`.
  `--port` picks another port. Stop it with Ctrl+C.
- The hosted page's behaviour on your machine (Pinecone key):
  `uv run python -m navigator.ui --hosted`
  Expected: no tabs, no answer option, and a limit of 100 searches a day for all visitors together.
- One search in the terminal (Pinecone key):
  `uv run python -m navigator.retrieval ask "Does metformin reduce liver fat in people with non-alcoholic fatty liver disease?"`
  Expected: the setup line, five numbered passages, each with its title, ids, section, character range, licence and
  link, and the stage times. Add `--answer` for a cited answer (model keys; a Gemini answer cost about $0.002 on the
  original build), or `--setup hybrid` to compare without a reranker.

## Commands that ran once

These wrote the project's measured results. Each record is written once, so in a clone each command stops by design;
read the record instead. Several need data that is never published (the answer key's private files) or were paid
calls.

- The embedding comparison: `python -m navigator.embeddings seal` and `python -m navigator.embeddings score`
  (`results/embedding_seal.json`, `results/embedding_scores_main.json`).
- The search pipeline: `python -m navigator.retrieval seal`, `python -m navigator.retrieval score` and
  `python -m navigator.retrieval filters` (`results/retrieval_seal.json`, `results/retrieval_scores_main.json`,
  `results/retrieval_filters.json`).
- The answer model: `python -m navigator.generation checks` and `python -m navigator.generation main`
  (`results/generation_plant_checks.json`, `results/generation_main.json`).
- Cost, speed and maintenance: `python -m navigator.operations measure` then `python -m navigator.operations measure --record`,
  and `python -m navigator.operations throwaway-check --go` then `python -m navigator.operations throwaway-check --record`
  (`results/operations_cost_speed.json`,
  `results/operations_throwaway_check.json`; the second is described in [RUNBOOK.md](RUNBOOK.md)).
- The answer evaluation: `python -m navigator.evaluation select-judge`, `answer`, `grade`, `review` and
  `heldout-open` (`results/evaluation_*.json`; the rules are in
  [EVALUATION-PREREGISTRATION.md](EVALUATION-PREREGISTRATION.md)).

Every command lists its options with `--help`, for example `uv run python -m navigator.retrieval --help`.

## Troubleshooting

- `PINECONE_API_KEY is not set`: add the key to `.env`.
- `UnicodeEncodeError` in a Windows console: set `PYTHONIOENCODING=utf-8` before the command.
- `torch.cuda.is_available()` is False and the version ends in `+cpu`: PyTorch came from PyPI instead of the CUDA
  index; check `[tool.uv.sources]` in `pyproject.toml`, then run `uv sync` again.
- The page cannot reach an answer model: the "No answer" card lists each model and why it was skipped.
- The Pinecone console shows usage a few minutes late; read it again after a run.
