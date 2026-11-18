"""Generation: writing a cited answer from the passages retrieval hands on.

Modules:
- `prompt.py`: the answer prompt (versioned and fingerprinted), the passages' layout, and reading a reply
  back into one of six classes by code.
- `providers.py`: the ordered fallback chain of answer models (hosted first, a free hosted model, then a
  local one), a call cap checked before every send, and the cost of each call.
- `pricing.py`: the price table alone, so anything that reports a cost can price answers without importing
  a model client.
"""
