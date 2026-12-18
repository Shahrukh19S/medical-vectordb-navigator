"""Cost and speed tooling: what a search costs, how fast it is, and proof that the maintenance steps work.

- `usage_meter.py`: a thin wrapper around the index handle that counts each Pinecone call's read units, bytes
  returned and seconds, without changing the code that makes the calls.
- `plan_limits.py`: the allowances of the plans we run on (read units, returned data, GPU minutes), the official
  read-unit rules, and the arithmetic that turns a measured cost per search into "how many searches fit".
- `measure.py`: the measured run over the main questions (a replaceable preview, then a write-once record).
- `dashboard.py`: the local page's "Cost and speed" tab, read from that record.
- `throwaway_index_check.py`: the maintenance jobs practised on a throwaway copy of the index.
- `__main__.py`: the `measure` and `throwaway-check` commands.

Nothing here changes how a search runs. The hosted page never imports this package (the Space bundle excludes the
whole package by name).
"""
