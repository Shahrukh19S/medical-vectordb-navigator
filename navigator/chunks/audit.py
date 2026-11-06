"""The chunk audit: automatic flags on every chunk, and the fixed set of chunks read by hand.

Flags are not stops. They mark the chunks most likely to read badly, so the audit reads those first, and the
report counts each one. A flag that turns out to mark a real fault becomes a rule plus a test, and the build re-runs.
- "under 32 tokens": a body this short may be a fragment (a lone heading-like line, a tail);
- "digit or symbol heavy": more than 35 percent of the non-space characters are digits or symbols, the
  shape of a table or a list of statistics that slipped through as prose;
- "starts mid-sentence": the body opens with a lower-case letter;
- "has a whole-word cut": a sentence was too long and was cut at the longest run of whole words that fits;
- "starts inside a paragraph": the body begins part-way through a block (expected: a paragraph longer than one
  chunk is cut at a sentence end; read anyway to confirm such chunks stand on their own);
- three label shapes, each expected when a label outgrows its room (read anyway): "+N more", no section line,
  a cut title.

The audit set: 20 chunks from 20 different articles, drawn with the project seed (fixed in the plan before any
chunk existed), then the first example of each flag in build order (the first 3 for "starts inside a
paragraph"), skipping a chunk already in the set. It is written as ids and reasons only.
"""

# random.Random: the seeded draw (its own generator, so nothing else shifts the sequence)
import random

# re: the "+N more" label shape
import re

from navigator.chunks.header import MORE

SHORT_FLAG_TOKENS = 32
SYMBOL_SHARE = 0.35
AUDIT_DRAW = 20
FIRST_EXAMPLES = {"starts inside a paragraph": 3}  # every other flag: its first example only

FLAGS = (
    "under 32 tokens",
    "digit or symbol heavy",
    "starts mid-sentence",
    "has a whole-word cut",
    "starts inside a paragraph",
    "label: +N more",
    "label: no section line",
    "label: cut title",
)
MORE_PATTERN = re.compile(re.escape(MORE.split("{n}")[0]) + "[0-9]+" + re.escape(MORE.split("{n}")[1]) + "$")


def digit_symbol_share(text: str) -> float:
    """Share of the non-space characters that are digits or symbols (neither letters nor spaces)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if not c.isalpha()) / len(chars)


def chunk_flags(chunk, body_tokens: int, block_starts: set[int], title: str) -> list[str]:
    """Every flag one chunk carries, in FLAGS order."""
    first_line = chunk.header.split("\n", 1)[0]
    raised = {
        "under 32 tokens": body_tokens < SHORT_FLAG_TOKENS,
        "digit or symbol heavy": digit_symbol_share(chunk.body) > SYMBOL_SHARE,
        "starts mid-sentence": chunk.body[:1].islower(),
        "has a whole-word cut": any(piece.kind == "window" for piece in chunk.pieces),
        "starts inside a paragraph": chunk.start not in block_starts,
        "label: +N more": bool(MORE_PATTERN.search(chunk.header)),
        "label: no section line": "\n" not in chunk.header and first_line == title,
        "label: cut title": first_line != title,
    }
    return [name for name in FLAGS if raised[name]]


def flag_summary(chunks: list, body_tokens: list[int], articles: list[dict]) -> tuple[dict, list[list[str]]]:
    """Per flag: how many chunks carry it and the first ids in build order; and every chunk's flags."""
    by_id = {a["pmcid"]: a for a in articles}
    starts = {pmcid: {block["start"] for block in a["blocks"]} for pmcid, a in by_id.items()}
    per_chunk, summary = [], {name: {"count": 0, "first": []} for name in FLAGS}
    for chunk, tokens in zip(chunks, body_tokens, strict=True):
        flags = chunk_flags(chunk, tokens, starts[chunk.pmcid], by_id[chunk.pmcid]["title"])
        per_chunk.append(flags)
        for name in flags:
            summary[name]["count"] += 1
            if len(summary[name]["first"]) < 5:  # a few spares, so the audit set can skip repeats
                summary[name]["first"].append(chunk.id)
    return summary, per_chunk


def audit_set(records: list[dict], flags: dict, seed: int) -> list[dict]:
    """The chunks read by hand: the seeded 20 (one per article), then the first examples of each flag."""
    by_article: dict[str, list[dict]] = {}
    for record in records:
        by_article.setdefault(record["pmcid"], []).append(record)
    rng = random.Random(seed)
    entries, taken = [], set()
    for pmcid in rng.sample(sorted(by_article), AUDIT_DRAW):
        record = rng.choice(by_article[pmcid])
        taken.add(record["id"])
        entries.append({"id": record["id"], "pmcid": pmcid, "order": record["order"], "why": f"seeded ({seed})"})
    by_id = {record["id"]: record for record in records}
    for name in FLAGS:
        wanted = FIRST_EXAMPLES.get(name, 1)
        for chunk_id in [i for i in flags[name]["first"] if i not in taken][:wanted]:
            taken.add(chunk_id)
            record = by_id[chunk_id]
            entries.append({"id": chunk_id, "pmcid": record["pmcid"], "order": record["order"], "why": f"flag: {name}"})
    return entries
