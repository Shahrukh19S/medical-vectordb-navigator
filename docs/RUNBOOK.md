# Runbook: maintaining the Pinecone index

This page says how to change the index the navigator searches, and what happened when each job was practised. Every job was run on a throwaway copy of the index, never on the real one, so a mistake costs nothing.

- The real index is `navigator-bge-m3`, namespace `articles`, 12,364 records, on Pinecone's free Starter plan. Each record is one chunk of an article: a dense meaning vector (bge-m3, 1,024 numbers, dot product), a sparse keyword vector, the passage text and the article's citation and filter fields.
- The local files are the source of truth and the only backup: the frozen chunks (`data/chunks/chunks.jsonl`), their vectors, and `manifest/manifest.json`. Starter has no scheduled backups. Anything in the index can be rebuilt from those files.
- The index has deletion protection on. Deleting it takes a deliberate settings change first.

## Rules that apply to every job

1. **Rehearse first.** `python -m navigator.operations throwaway-check --preview` prints the plan and calls nothing. `throwaway-check --go` builds a small copy of the index (12 whole articles, 218 chunks), runs every job below on it, checks each result by reading it back, and deletes the copy. It needs `PINECONE_API_KEY` and writes only to its own index, `navigator-throwaway-check`. It refuses the real index's name.
2. **Updates and deletes are asynchronous.** The call returns when the work is accepted, not when it is done. A filtered call's `matched_records` is the count at acceptance. After every change, poll (with a time limit) until the read-back shows the change. Do not read once and trust it.
3. **Check by counting.** The record count (`describe_index_stats`) must drop or stay by exactly what the job should change. For a delete, the number of chunks an article has is known from the chunks file.
4. **A changed index is a different index.** The saved retrieval scores and rankings describe the index as it was built. After any change to the real index, write down what changed and re-run the test suite.
5. **Mind the allowances.** Starter allows 2,000,000 write units, 1,000,000 read units and 1 GB of returned data a month, and 5 indexes. The whole rehearsal is estimated at about 7,685 write units (0.38 percent of the month; an estimate from Pinecone's published rules, not a measurement) and reads about 27 units on the real index. The "Cost and speed" tab shows the per-search numbers.

## Jobs, with what was measured

All figures come from the rehearsal recorded in `results/operations_throwaway_check.json` (2026-11-22). Times are the wait until the read-back showed the change.

### 1. Build or re-ingest records

- **Do:** make each chunk's document with `navigator.retrieval.index.documents` (the same function the real build used), upload with `index.upload` (packs requests under the size limits), then fill the keyword vectors with `documents.update`. The build is two stages because the real index was built that way: upsert, then the keyword weights. The weights are computed over the whole corpus (a word's weight depends on every chunk), then cut down to the ids being written.
- **Check:** the count equals the number of documents; every document carries its keyword word numbers.
- **Measured:** 218 documents went in with 4 upsert requests and 3 keyword-fill requests. A second ingest of the same documents left every field identical. Every record also equalled the real index's record for the same id (text, metadata and word numbers exactly; dense and sparse values with a largest difference of 0.0). So the ingest procedure reproduces the real records.

### 2. Correct a field on one article (for example a licence)

- **Do:** `documents.update(namespace="articles", filter={"pmcid": {"$eq": "<id>"}}, set_fields={"licence_family": "<value>"})`.
- **Check:** a filtered fetch for that article shows the new value on all of its chunks; every other field of those chunks and every other article are unchanged.
- **Measured:** 19 chunks of one article changed in 8.2 s. Text and vectors were unchanged and no other article was touched.

### 3. Remove a withdrawn paper

- **Do:** `documents.delete(namespace="articles", filter={"pmcid": {"$eq": "<id>"}})`.
- **Check:** a filtered fetch for the article comes back empty, and the count fell by exactly the article's chunk count.
- **Measured:** an article of 18 chunks: the count went from 218 to 200 and the article was gone after 2.9 s.
- **Also:** the frozen local files carry saved checksums. If the article must stay out of any rebuild, record that decision and edit those files only deliberately.

### 4. Delete one chunk

- **Do:** `documents.delete(namespace="articles", ids=["<chunk id>"])`.
- **Check:** a fetch by that id returns nothing; the count fell by one.
- **Measured:** gone after 0.5 s (count 200 to 199).

### 5. Look at a namespace and clear it

- **Do:** `index.describe_namespace(name="articles")` shows its record count; `index.delete_namespace(name="articles")` removes the namespace and all of its records (it uses 5 write units).
- **Measured:** the description reported 199 records, and the namespace was empty about 0.3 s after the delete.
- **Caution:** on the real index this removes everything. Rebuild from the local files afterwards.

### 6. Create and delete an index

- **Create:** `pc.indexes.create(name=..., schema=index.schema(), deployment=cfg.DEPLOYMENT, deletion_protection=...)`. The layout (dense dimension and metric, the sparse field, the text field settings) cannot be changed after creation: a new layout needs a new index. Wait until `pc.indexes.describe(name).status.ready` is true. Measured: ready in 10.6 s.
- **Delete:** `pc.indexes.delete(name)`, then confirm `pc.indexes.exists(name)` is false. Measured: gone in 0.2 s. An index with deletion protection refuses until the protection is switched off.

### 7. Rebuild into a new index

This is the safe way to change the layout, replace the embedding model, or recover from a bad edit.

1. Create a new index under a new name (job 6) and ingest every chunk (job 1).
2. Compare it with the old index on the saved questions before pointing anything at it.
3. Change the index name in one place, `INDEX_NAME` in `navigator/retrieval/__init__.py`, and re-run the test suite.
4. Keep the old index until the new one has been used for a while, then delete it (job 6). Starter holds 5 indexes.

Only the pieces of this have been practised: creation, ingestion and comparison against another index (jobs 1 and 6, and the field-by-field comparison in the rehearsal). The full switch-over has not been run.

## Described only (not practised)

- **Re-embedding with a new model.** New vectors mean a new index (the dimension is fixed at creation), so it is job 7 with a different encoder, plus a fresh evaluation: the old scores say nothing about the new vectors.
- **Backups.** Starter has none. The local frozen files are the backup. Scheduled backups are a paid-plan feature: check the current plan's page before relying on them.
- **Index fullness and failed backups** are not reported on Starter (fullness is reported for dedicated read nodes only).

## Watching the index

The console's Metrics tab shows read units, write units, requests per second, request latency, storage size and record count. The navigator's "Cost and speed" tab explains how to read each one against the plan's limits and shows the measured per-search figures.
