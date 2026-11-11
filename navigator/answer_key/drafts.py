"""The drafting log: which chunk each question is written from, every attempt, and its check result.

A question is drafted from one chunk and nothing else (no search of any kind). The drafter writes plain text,
the question, the kept terms, the answer span and the answer core, and code turns the span and core into offsets
into the chunk body, so an offset can never be typed wrong.

Items, in SAMPLE ORDER (the order the duplicate check uses for "the later question"):
- real items `s000` to `s149`: strata in sorted order, and inside each stratum the drawn articles in their seeded
  order; each article's chunks come in the seeded order the sampler wrote;
- plant items `p0` to `p9`: the plant pool, in the same order, kept apart (their own ids, their own log) because
  the people checking the key must not know which items are plants.

Which chunk an item is on: its first chunk, moved one place along for every SKIP of that item. A skip is either
a content skip (no clear standalone fact; reason and evidence recorded) or a code-check skip (MAX_ATTEMPTS
attempts on that chunk, all rejected, logged automatically). An article with no chunk left is a stop: its
replacement comes from the reserve, which is decided outside this module.

The log is append-only JSON lines in the git-ignored data/key/drafts/ folder (attempts carry passage words). The
final drafts are read from it: per item, the LAST passing attempt on its current chunk.
"""

# json: the sample record, the private plant pool and the log lines
import json

# pathlib.Path: the log and input files
from pathlib import Path

from navigator.answer_key import KEY_DIR, MAX_ATTEMPTS

DRAFTS_DIR = KEY_DIR / "drafts"
REAL_LOG = DRAFTS_DIR / "log.jsonl"
PLANT_LOG = DRAFTS_DIR / "plants_log.jsonl"


class DraftError(Exception):
    """A draft cannot be recorded as given (text not found, an unknown item, an article out of chunks)."""


def sample_items(record: dict) -> list[dict]:
    """The real items in sample order, from the committed sample record."""
    items = []
    for key in sorted(record["strata"]):
        for article in record["strata"][key]["drawn"]:
            items.append({"stratum": key, "pmcid": article["pmcid"], "chunks": list(article["chunks"])})
    return [{"item": f"s{n:03d}", **item} for n, item in enumerate(items)]


def plant_items(private: dict) -> list[dict]:
    """The plant items, from the private plant pool, in the same stratum order."""
    items = []
    for key in sorted(private["plants"]):
        for article in private["plants"][key]:
            items.append({"stratum": key, "pmcid": article["pmcid"], "chunks": list(article["chunks"])})
    return [{"item": f"p{n}", **item} for n, item in enumerate(items)]


def locate(body: str, text: str, start: int = 0, end: int | None = None) -> dict:
    """The offsets of `text` inside body[start:end]; it must occur exactly once there."""
    end = len(body) if end is None else end
    first = body.find(text, start, end)
    if not text or first < 0:
        raise DraftError(f"text not found in the passage: {text!r}")
    if body.find(text, first + 1, end) >= 0:
        raise DraftError(f"text occurs more than once, quote more of it: {text!r}")
    return {"start": first, "end": first + len(text), "text": text}


def make_draft(item_id: str, chunk_id: str, raw: dict, body: str) -> dict:
    """A checkable draft from the drafter's plain text: span located in the body, core located inside the span."""
    span = locate(body, raw["span"])
    core = locate(body, raw["core"], span["start"], span["end"])
    return {
        "id": item_id,
        "chunk_id": chunk_id,
        "question": raw["question"],
        "kept_terms": list(raw.get("kept_terms", [])),
        "span": span,
        "core": core,
    }


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_log(entry: dict, path: Path) -> None:
    """Add one line; nothing in the log is ever rewritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + chr(10))


def chunk_position(item_id: str, log: list[dict]) -> int:
    """How many chunks this item has moved past: one per content skip, one per run of MAX_ATTEMPTS rejects."""
    position, rejected = 0, 0
    for entry in log:
        if entry.get("item") != item_id:
            continue
        if entry["event"] == "skip":
            position, rejected = position + 1, 0
        elif entry["event"] == "attempt" and entry["chunk_id_position"] == position:
            if entry["result"]["rejects"]:
                rejected += 1
                if rejected == MAX_ATTEMPTS:
                    position, rejected = position + 1, 0
            else:
                rejected = 0
    return position


def current_chunk(item: dict, log: list[dict]) -> tuple[int, str]:
    """The chunk the item is drafted from now; an article with no chunk left is a stop."""
    position = chunk_position(item["item"], log)
    if position >= len(item["chunks"]):
        raise DraftError(f"{item['item']}: no usable chunk left in its article (a reserve article is needed)")
    return position, item["chunks"][position]


def attempts_on(item_id: str, position: int, log: list[dict]) -> list[dict]:
    return [e for e in log if e["event"] == "attempt" and e["item"] == item_id and e["chunk_id_position"] == position]


def final_drafts(items: list[dict], log: list[dict]) -> dict[str, dict]:
    """Per item, the last passing attempt on its current chunk (an item still open is absent)."""
    finals = {}
    for item in items:
        position = chunk_position(item["item"], log)
        passing = [e for e in attempts_on(item["item"], position, log) if not e["result"]["rejects"]]
        if passing:
            finals[item["item"]] = passing[-1]["draft"]
    return finals


def status(items: list[dict], log: list[dict]) -> dict:
    """Counts for the STOP report: passed, still open, skips by kind, attempts per passing item."""
    finals = final_drafts(items, log)
    ids = {item["item"] for item in items}
    skips = [e for e in log if e["event"] == "skip" and e["item"] in ids]
    # every chunk an item moved past is a skip: the logged ones are content skips, the rest were code-check skips
    moved = sum(chunk_position(item["item"], log) for item in items)
    automatic = moved - len(skips)
    tries = {}
    for item_id in finals:
        position = chunk_position(item_id, log)
        on_chunk = attempts_on(item_id, position, log)
        last_pass = max(i for i, e in enumerate(on_chunk) if not e["result"]["rejects"])
        tries[item_id] = last_pass + 1
    return {
        "items": len(items),
        "passed": len(finals),
        "open": [item["item"] for item in items if item["item"] not in finals],
        "content_skips": len(skips),
        "code_check_skips": automatic,
        "first_try": sum(1 for n in tries.values() if n == 1),
        "attempts_histogram": {str(n): sum(1 for v in tries.values() if v == n) for n in sorted(set(tries.values()))},
    }
