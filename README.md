# Medical VectorDB Navigator

Search 500 open-access research articles from [PubMed Central (PMC)](https://pmc.ncbi.nlm.nih.gov/), the free full-text archive run by NCBI at the US National Library of Medicine, on type 2 diabetes (250) and fatty liver disease (250). You get the passages that answer your question, each cited to its article, journal, year and licence, with a link to the article on PMC. Built on Pinecone: meaning and keyword search in one index, then a reranking model picks the best five.

Run locally with your own model keys, it can also write a short answer from those passages. Its answer prompt is built against made-up facts (hallucination) and instructions hidden in a passage (prompt injection): it may use only the passages, must cite every statement, ignores instructions inside a passage, and gives a fixed reply when the passages hold no answer. Four planted checks of these rules all passed on the answer model.

> **Not medical advice:** passages from research articles, for reading the evidence, not for diagnosis.

<table>
  <tr>
    <td width="50%"><img src="assets/local-search.gif" alt="The local search page: a question about insulin resistance, the five best passages with their citations and sources, and the time each search stage took"></td>
    <td width="50%"><img src="assets/pinecone-console.gif" alt="The Pinecone console: the index with its 12,364 records, a search using Pinecone's own built-in full-text search, the index schema, and the metrics graphs"></td>
  </tr>
  <tr>
    <td valign="top"><b>The local search page.</b> The demo question on the local page: the five best passages,
    each with its citation and a link to the article on PMC, and the time each search stage took.</td>
    <td valign="top"><b>The Pinecone console.</b> The index with its 12,364 records, a search using Pinecone's own
    built-in full-text search (not this project's hybrid search), the index schema and the metrics graphs.</td>
  </tr>
</table>

## What it does

It was built in nine steps, in this order. Each step freezes its output before the next one starts, so every later result traces back to fixed inputs, and no choice could be tuned toward the scores it was judged by:

1. **Collect.** 548 candidate articles went through a licence gate and 500 were kept, 250 per topic, drawn in set proportions by publication type. Each licence was checked against both Europe PMC and NCBI (all 542 compared agreed). [`manifest/`](manifest/) lists every article with its authors and licence.
2. **Clean.** Research articles do not arrive as clean text: the XML mixes the prose with tables, figures, formulas, citation markers and back matter (author roles, funding, ethics notes), and any of it left behind is indexed as if it were findings. Each article is reduced to readable prose with one abstract. 495,225 words were dropped, every one counted by its reason (tables 306,777, figures 81,681, citation markers 54,190), and 2,255,452 were kept. Automated debris checks ran over every article, and a seeded sample of 15 was compared with its PMC pages, by a person and by a separate AI reviewer; the two faults found were fixed and the checks widened before the text was frozen.
3. **Cut into passages.** The text becomes 12,364 passages, none crossing a main section of an article and each within the input limit of all five candidate models (the embedding models BGE-M3, MedCPT and bge-small, and the MedCPT and MiniLM rerankers), with a permanent id. The set is then frozen and fingerprinted.
4. **Write the answer key.** 150 questions were drafted from a seeded sample of passages and 105 were checked by a person, each naming the passages that answer it: 85 to choose the pipeline, and 20 sealed away for one final check.
5. **Compare embedding models.** BGE-M3, MedCPT and bge-small, plus a keyword-only control, were scored on the 85 questions under rules sealed before any score. BGE-M3 won.
6. **Index and search.** One Pinecone index holds every passage's meaning vector, keyword weights and text. A search runs both kinds of search, merges them, and a reranking model orders the result; MedCPT's reranker was chosen over MiniLM's, again under a seal.
7. **Show it.** A Gradio page with four filters (topic, publication type, year range, journal) shows the top five passages with citations, and locally it can also write a cited answer.
8. **Run it.** The cost and speed of a search were measured, and the maintenance jobs were rehearsed on a throwaway copy of the index ([`docs/RUNBOOK.md`](docs/RUNBOOK.md)).
9. **Evaluate.** The answers to the 85 questions were graded by a separate judge model (Claude Sonnet 5.5, chosen by an audition), a person reviewed a sample of the gradings, and the 20 sealed questions were opened once, at the end.

Why this order: the key points at passage ids, so the passages are frozen before any question is written; and because they are frozen before any model is chosen, they must fit all five candidate models.

Walkthrough video: three commands in the terminal (the search command's help, one search with its cited passages, starting the page), a question taken from a Google Search answer, the same question searched on the hosted search page, then on the local page with its three tabs and a written, cited answer.

https://github.com/user-attachments/assets/0dae5c36-4114-475c-8d39-575b36618cd7

## Features

**Search**
- Hybrid search in one Pinecone index: BGE-M3 meaning vectors (1,024 numbers per passage) and keyword weights computed by the project, searched separately and merged.
- The MedCPT cross-encoder reranks the merged list; the top five passages are shown.
- Four filters: topic, publication type, year range and journal.
- Every passage is cited with its article title, journal, year and licence, and links to the article on PMC; [`manifest/ATTRIBUTION.md`](manifest/ATTRIBUTION.md) credits the authors of all 500 articles.

**Answers (local, with your own keys)**
- One model writes each answer, tried in this order: Gemini 3.8 Flash on Google Cloud Vertex AI, then a free model on OpenRouter (which may be withdrawn), then Qwen 2.5 7B running locally in Ollama.
- If none can answer, the page lists each model and why it was not used.

**The local page** has three tabs: **Search**; **Cost and speed** (what a search costs on the free tiers, how long it takes and where the time goes); and **What we measured** (the evaluation results); the walkthrough video above shows both, from 1:33 and 1:47. A failed search shows a plain message by kind (busy service, used-up allowance, wrong key).

**Evaluation**: a frozen key of 105 checked questions (85 to choose, 20 held out), comparisons sealed before any score, a separate judge model with a person's review of its gradings, and one opening of the held-out questions. The 46 code files behind the held-out numbers are fingerprinted, and a test confirms they are unchanged in this repository.

**Tests**: a pytest suite of over 1,300 tests covers every step above (`uv run pytest`).

**Service tiers used**: Pinecone Starter (free); Hugging Face's free tier with ZeroGPU for the hosted page; Gemini and the Claude judge, paid per call; a free OpenRouter model; Ollama, local and free.

**Hardware**: everything local was built and measured on one older laptop GPU (NVIDIA Turing generation, compute capability 7.5, 4 GB of memory). It runs in full 32-bit precision, chosen by measurement: 16-bit was about three times slower on this card. Embedding all 12,364 passages with BGE-M3 took 60.5 minutes. Other machines will differ; without a GPU the same steps run on the CPU, much more slowly (not measured here).

## How it works

1. BGE-M3 turns the question into a meaning vector, on the local GPU.
2. Pinecone runs two searches in the same index, both with the chosen filters: a meaning search (top 30) and a keyword search with the project's own weights (top 25).
3. The passages from both lists are fetched with their text and citation fields, and reciprocal rank fusion merges the two lists by position (up to 50 passages).
4. The MedCPT cross-encoder reranks the merged list on the local GPU, and the top five are shown with their citations.
5. Locally, and only if asked, one answer model writes a cited answer from those five.

The code, one package per pipeline step, each run as `python -m navigator.<package>`:

```
navigator/
  corpus/        choose licence-checked articles, download their XML, write the manifest
  text/          turn each article's XML into clean, readable text
  chunks/        cut the clean text into frozen passages that fit every candidate model
  answer_key/    the frozen question key, written and checked before any model ran
  embeddings/    embed the passages and compare the three models under a seal
  retrieval/     the Pinecone index, keyword weights, merging, reranking, citations
  generation/    the answer prompt and the order the answer models are tried in
  evaluation/    the judge, the person's review, the held-out opening, the What we measured tab
  operations/    cost and speed measurement, the maintenance rehearsal, the Cost and speed tab
  ui/            the Gradio page (local and hosted) and the builder of the Space's folder
  records.py     writes each record once, and refuses one that holds a key or personal information (PII)
manifest/        the 500 articles: metadata, licences, exclusions, attribution, the candidate pool
results/         every measured result, one JSON record each, written once
docs/            RUN-AND-TEST.md, RUNBOOK.md, EVALUATION-PREREGISTRATION.md
tests/           the pytest suite
```

## Results

Every number here is taken from the committed records in [`results/`](results/) and was scored under rules fixed before any score was seen. The 85 main questions chose each part; the 20 held-out questions were opened once, at the end. The answer evaluation's rules, and every departure from them, are in [`docs/EVALUATION-PREREGISTRATION.md`](docs/EVALUATION-PREREGISTRATION.md).

**Embedding model.** How many of the 85 questions had a correct passage in each model's top 30, with MRR@10 beside each:
- BGE-M3: 83 (0.711)
- bge-small: 82 (0.672)
- MedCPT: 81 (0.655)
- keyword-only control (BM25): 85 (0.781)

The sealed rule takes the highest count among the embedding models: BGE-M3. It is not significantly better than MedCPT (+2.4 points, 95% interval -3.5 to +8.2, McNemar p 0.69). Every passage count in this section is a floor: a passage no reviewer saw counts as a miss even when it answers.

**Search pipeline.** How many of the 85 had a correct passage among the five handed to the answer model, with MRR@10 beside each:
- meaning search alone: 73 (0.711)
- keyword search alone: 78 (0.781)
- both merged: 79 (0.821)
- merged, then the MiniLM reranker: 82 (0.876)
- merged, then the MedCPT reranker: 83 (0.907), the one used

The sealed rule takes the highest count. The differences are not significant at 85 questions (MedCPT reranker against none: +4.7 points, 95% interval -1.2 to +11.8), and the MedCPT reranker takes about 4.0 s a question on the local GPU against MiniLM's 0.65 s.

**Answer quality.** 85 answers by Gemini 3.8 Flash, each graded three times by Claude Sonnet 5.5 (the median kept):
- correct: 83 of the 83 answered (95% interval 0.956 to 1.0)
- faithfulness (share of claims the passages support): mean 0.996 (0.988 to 1.0)
- relevant: 83 of 83 (0.956 to 1.0)
- "not supported" replies: 2, both right

The scores sit at the top of every scale, so a person's review of the judge is the trust check. A person reviewed 11 of its gradings (the 6 it flagged and 5 at random): on the 9 graded answers, the person agreed with the judge on 8 for correctness and 8 for faithfulness, and on both "not supported" replies.

**Held-out check (20 questions, opened once).** A correct passage among the five: meaning search 16, merged 19, merged then MedCPT 17. Answers: correct 18 of 19 (1 partly), faithfulness 1.0, relevant 19 of 19, the one "not supported" reply right. At 20 questions this is a sanity check, not a claim that the setups differ; the reranker's lead on the main 85 does not show here.

**Cost.** $6.08 for every paid call in the project, computed from the token counts in the records at the list prices of the time: the judge $5.84, the answers $0.24. Pinecone and Hugging Face ran on free tiers.

The local page's **Cost and speed** and **What we measured** tabs show these numbers and more, each built from the same records in [`results/`](results/) (see the walkthrough video at 1:33 and 1:47).

## Try it online (Hugging Face Space)

[Medical VectorDB Navigator on Hugging Face Spaces](https://huggingface.co/spaces/Abd-Ansari456/medical-vectordb-navigator): no install and no key needed.

- Search and citations only: the same search code, index, filters and citations as the local page, though for some questions its five passages differ from the local page's (seen on two questions, one of them in the walkthrough video above: the hosted page at 0:30, the local page at 0:59; cause not measured). Written answers need your own keys, so they run locally only.
- 100 searches a day in total, shared by all visitors, which keeps this Space inside Pinecone's free monthly allowance.
- It runs on ZeroGPU, a shared GPU with a daily allowance per visitor's account tier: 2 minutes signed out, 5 with a free account. A search used about 0.9 s of GPU time in a five-search trial.
- If nobody has used the Space for a while, Hugging Face pauses it; the next visitor then waits while it starts up again (that wait was not measured).
- The Space has its own README, which describes the files it runs.

## Quickstart

**No setup:** search on the [hosted Space](#try-it-online-hugging-face-space).

**Install and test** (Python 3.12 or newer and [uv](https://docs.astral.sh/uv/); `uv sync` downloads PyTorch with CUDA, several GB):

```
git clone https://github.com/Shahrukh19S/medical-vectordb-navigator
cd medical-vectordb-navigator
uv sync
uv run pytest
```

Tests that need the article text or the model weights skip in a fresh clone.

### Run the local page

The local page searches your own Pinecone index, built from the same 500 articles. The article text is not redistributed, so you download it yourself:

1. Sign up for Pinecone's free Starter plan, copy `.env.example` to `.env` and set `PINECONE_API_KEY`.
2. Copy [`manifest/pool.json`](manifest/pool.json), the frozen list of 66,603 candidate articles the corpus was drawn from, to `data/pool/pool.json`: the gate reads the pool only from that path and stops without it. Then move aside the committed records listed under [Before a rebuild: records to move aside](docs/RUN-AND-TEST.md#before-a-rebuild-records-to-move-aside) in `docs/RUN-AND-TEST.md`: each command writes its record once and refuses to replace it.
3. Run, in order:

```
uv run python -m navigator.corpus gate --out <folder>        # the same 500 articles, from NCBI
uv run python -m navigator.text build --overwrite
uv run python -m navigator.chunks.fetch
uv run python -m navigator.chunks build --overwrite
uv run python -m navigator.embeddings.weights
uv run python -m navigator.embeddings build --model bge-m3
uv run python -m navigator.retrieval index --pilot
uv run python -m navigator.retrieval index
uv run python -m navigator.retrieval terms --fallback-preview
uv run python -m navigator.retrieval terms --fill
uv run python -m navigator.retrieval.rerankers
uv run python -m navigator.ui
```

On hardware other than the original, `retrieval index` and `terms --fill` can end with an error after your index and its keyword weights are complete. It is harmless; see [the command chain](docs/RUN-AND-TEST.md#2-the-command-chain).

Expect about 25 minutes of downloading (measured on the original build's first run), about an hour of GPU embedding on a card like ours, and about 170,000 Pinecone write units for the upload and the keyword weights together, under a tenth of the free plan's 2,000,000 a month (read on the Pinecone console during the original build). Written answers also need Google Cloud settings in `.env` (or an OpenRouter key, or a local Ollama). The gate's output in `<folder>` should match `manifest.json`, `exclusions.csv` and `ATTRIBUTION.md` in `manifest/` byte for byte. If an article has changed or been withdrawn at NCBI since 2026-11-04, the gate draws a replacement, the corpus differs, and the index build stops at its check against the committed answer key. These are the commands of the original build, not re-run from a clone.

The Quickstart stays short on purpose. [`docs/RUN-AND-TEST.md`](docs/RUN-AND-TEST.md) is the full guide to the project's CLI commands: every command in pipeline order, what each one needs (no key, a Pinecone key, model keys, or paid calls), how long it takes, what it should print, and the records to move aside before a rebuild.

## Design decisions

**Used the project's own keyword weights, not Pinecone's built-in word search.** Medical terms are hard on a word search. A test fixed before it ran drew 20 terms from the articles (Greek letters, hyphenated words, mixed letters and digits, capital abbreviations) and required each to score at least 0.9. Pinecone's built-in search passed 17 and the project's own BM25 weights passed 18 (fixing THR-β). Both missed the strict bar, so the rule kept the one passing more. The margin is one term, and both found a correct passage for all 85 test questions. Neither handles slash-joined units such as μg/L; the meaning search covers those.

**One index, with a slot reserved for keyword weights.** A Pinecone index's layout cannot change after it is created, so the index was created with an empty keyword field. When the test above chose the project's own weights, they filled that field in place: no second index and no re-upload of the 12,364 passages.

**The answer key's AI checkers were tested before they were trusted.** Ten deliberately flawed questions were hidden among the real ones. Two outside chat models caught 5 each (6 together), too few to let their passes stand, so a person read every question; a reviewer that could search the whole corpus caught 8.

**Settings taken, never tuned.** The list depths (30 and 25, merged to 50), the merge constant and the five passages handed on come from the earlier project's pipeline, read before any score was seen. A setting chosen after seeing the scores partly chooses the winner.

**No retry layer of our own.** The Pinecone SDK already retries a failed search three times (busy service, rate limit, server errors, dropped connections), with waits capped at 60 s; a second layer would multiply the tries and lengthen a hang. The page instead picks its message by the kind of error.

**The hosted page has no answer code at all.** Handling visitors' model keys adds risk for little use, so the hosted page runs search and citations only. Its cap of 100 searches a day was sized from what one search returns, about 92 KB, against Pinecone's free-plan limit of 1 GB a month.

## Moving from Chroma to Pinecone

The earlier project, [adaptive-rag-docs](https://github.com/Shahrukh19S/adaptive-rag-docs), searched a local Chroma store; this one uses a hosted Pinecone index. Their scores are not compared: the corpus, its size and the answer key all differ. What changed in the code:

- **Local to hosted.** Chroma kept its index locally in a folder on the same machine as the app; Pinecone is a network service, so every search is a network call, and the free plan meters monthly read and write units and 1 GB of returned data, where Chroma was free and unmetered.
- **Distance to similarity.** Chroma returned a distance (lower is better); Pinecone's dot product returns a similarity (higher is better), so every score comparison flips direction.
- **Keyword search moved into the index.** The earlier project held its BM25 keyword search in memory; here the keyword weights are stored in the index beside the meaning vectors and searched there.
- **A layout fixed at creation.** A Pinecone index's fields are set when it is created, which is why the keyword field was reserved before the first upload.

## Limits and honest scope

- **Not a medical tool.** It returns passages from research articles for reading the evidence; it does not diagnose or advise.
- **A small, fixed corpus.** 500 English-language, open-access articles on two conditions, drawn from one snapshot of the literature taken on 2026-11-04. Results are passages, not whole articles.
- **A small key.** 85 questions chose the pipeline and 20 held-out questions checked it, so the intervals are wide and most differences between setups are not significant. The questions were drafted by an AI model from single passages drawn at random and checked by one person who is not a clinician.
- **One judge, one reviewer.** Answer quality was graded by one model, chosen by a judge audition, and spot-checked by the same non-clinician; the scores sit at the top of every scale.
- **Operations kept to what Pinecone's Starter plan allows.** It has no backups, so the local frozen files are the backup. The maintenance jobs were rehearsed on a throwaway index ([`docs/RUNBOOK.md`](docs/RUNBOOK.md)); switching the page over to a new index is described there, not practised.
- **Idle index.** Pinecone does not document whether an idle free index is paused. This one was never found paused during the build; the longest idle gap seen was about 19 days.

## Future improvements

On the local laptop's older-generation GPU a search takes 5.7 s at the median (7.4 s at the 95th percentile), and the MedCPT reranker is 4.4 s of it, about 78 percent. These ideas would cut that; none was built or tested here:

- **A smaller reranker.** In the pipeline comparison MiniLM reranked in about 0.65 s against MedCPT's 4.0 s, and found a correct passage for one fewer question (82 against 83, not a significant difference): a measured trade of a little accuracy for a much faster rerank.
- **Rerank fewer passages.** About 44 passages are reranked per search; the time should fall roughly in proportion (an estimate).
- **A faster GPU.** On the hosted page's shared datacenter GPU, a whole search used about 0.9 s of GPU time.
- **One GPU call instead of two on the hosted page.** Encoding and reranking each wait for the shared GPU; one call for both should save one wait (an estimate).
- **A hosted reranking service, possibly with a different model.** It would first be compared with the current reranker on the same 85-question key, since quality could go down as well as up.

## Credits

- **The articles.** The authors of all 500 articles, each credited in [`manifest/ATTRIBUTION.md`](manifest/ATTRIBUTION.md) (499 under CC BY, 1 under CC BY-SA). Article details and licences come from [Europe PMC](https://europepmc.org/) and NCBI's [PubMed Central](https://pmc.ncbi.nlm.nih.gov/), the full text from the PMC Cloud Service.
- **Models**, downloaded from Hugging Face at pinned versions and never redistributed here:
  - BGE-M3 and bge-small (BAAI, MIT).
  - The MedCPT article and query encoders and cross-encoder (NCBI, public domain). NCBI notes they are "not intended for direct diagnostic use or medical decision-making without review and oversight by a clinical professional".
  - The MiniLM cross-encoder (Apache-2.0), trained on [MS MARCO](https://microsoft.github.io/msmarco/), whose terms say "The MS MARCO datasets are intended for non-commercial research purposes only" and are made available "without extending any license or other intellectual property rights". No MS MARCO data is included here.
- **Answer and judge models:** Gemini 3.8 Flash on Google Cloud Vertex AI, a free model on OpenRouter, Qwen 2.5 7B through Ollama (Apache-2.0), and Claude Sonnet 5.5 on the Claude API as the judge.
- **Services and libraries:** Pinecone, Hugging Face Spaces with ZeroGPU, Gradio, LangChain, PyTorch, Transformers and uv.

## License

The code is released under the [MIT License](LICENSE). The articles keep their own licences, listed in [`manifest/ATTRIBUTION.md`](manifest/ATTRIBUTION.md), and the models keep theirs (see Credits).
