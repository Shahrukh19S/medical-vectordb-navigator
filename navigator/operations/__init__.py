"""Cost and speed tooling: what a search costs, how fast it is, and proof that the maintenance steps work.

- `usage_meter.py`: a thin wrapper around the index handle that counts each Pinecone call's read units, bytes
  returned and seconds, without changing the code that makes the calls.
- `plan_limits.py`: the allowances of the plans we run on (read units, returned data, GPU minutes), the official
  read-unit rules, and the arithmetic that turns a measured cost per search into "how many searches fit".

Nothing here changes how a search runs. The measurement run, the dashboard tables and the throwaway-index check
are added to this package by later steps; the hosted page never imports it (the Space bundle excludes the whole
package by name).
"""
