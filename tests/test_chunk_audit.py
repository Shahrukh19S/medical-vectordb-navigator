"""Offline tests for the chunk audit: each flag fires on the shape it names and not on ordinary text, and the
audit set is drawn the same way every time (20 chunks from 20 different articles, then each flag's examples).
"""

# types.SimpleNamespace: stand-in chunks and pieces with only the fields the flags read
from types import SimpleNamespace

from navigator.chunks.audit import AUDIT_DRAW, FLAGS, audit_set, chunk_flags, digit_symbol_share, flag_summary

TITLE = "A study of liver fat"


def chunk(body: str, header: str = TITLE + "\nResults", start: int = 0, kinds: tuple = ("block",), cid: str = "c"):
    pieces = tuple(SimpleNamespace(kind=k) for k in kinds)
    return SimpleNamespace(id=cid, pmcid="PMC1", body=body, header=header, start=start, pieces=pieces)


def flags(c, tokens: int = 200, starts: frozenset = frozenset({0})) -> list[str]:
    return chunk_flags(c, tokens, set(starts), TITLE)


def test_ordinary_prose_raises_no_flag():
    assert flags(chunk("Insulin resistance rose in the treated group over twelve weeks.")) == []


def test_each_flag_fires_on_its_own_shape():
    assert flags(chunk("Short."), tokens=12) == ["under 32 tokens"]
    assert "digit or symbol heavy" in flags(chunk("12.4 (3.1) 15.2 (2.9) 0.03 1.8-2.2 | 44 % 7.1"))
    assert flags(chunk("and then the levels fell.")) == ["starts mid-sentence"]
    assert flags(chunk("Long text.", kinds=("sentence", "window"))) == ["has a whole-word cut"]
    assert flags(chunk("The rest of it.", start=40)) == ["starts inside a paragraph"]
    assert flags(chunk("Text.", header=TITLE + "\nMethods > Design; +2 more")) == ["label: +N more"]
    assert flags(chunk("Text.", header=TITLE)) == ["label: no section line"]
    assert flags(chunk("Text.", header="A study of")) == ["label: cut title"]


def test_digit_symbol_share_ignores_spaces_and_handles_empty_text():
    assert digit_symbol_share("ab 12") == 0.5
    assert digit_symbol_share("   ") == 0.0


def test_flag_summary_counts_and_keeps_the_first_ids_in_build_order():
    article = {"pmcid": "PMC1", "title": TITLE, "blocks": [{"start": 0}]}
    chunks = [chunk("x.", cid="a"), chunk("Fine prose here.", cid="b"), chunk("y.", cid="c")]
    summary, per_chunk = flag_summary(chunks, [5, 200, 6], [article])
    assert summary["under 32 tokens"] == {"count": 2, "first": ["a", "c"]}
    assert per_chunk[1] == [] and set(summary) == set(FLAGS)


def _records(articles: int, per_article: int) -> list[dict]:
    return [
        {"id": f"P{a}-{o}", "pmcid": f"PMC{a:03d}", "order": o} for a in range(articles) for o in range(per_article)
    ]


def test_the_seeded_draw_is_stable_one_chunk_per_article_and_flag_examples_skip_repeats():
    records = _records(30, 3)
    seeded_first = audit_set(records, {name: {"count": 0, "first": []} for name in FLAGS}, 2026)
    taken = seeded_first[0]["id"]
    flags_ = {name: {"count": 0, "first": []} for name in FLAGS}
    flags_["under 32 tokens"]["first"] = [taken, "P29-2"]  # the first example is already in the seeded draw
    flags_["starts inside a paragraph"]["first"] = ["P1-1", "P2-1", "P3-1", "P4-1"]
    entries = audit_set(records, flags_, 2026)
    assert entries[:AUDIT_DRAW] == seeded_first[:AUDIT_DRAW] == audit_set(records, flags_, 2026)[:AUDIT_DRAW]
    assert len({e["pmcid"] for e in entries[:AUDIT_DRAW]}) == AUDIT_DRAW
    rest = [(e["why"], e["id"]) for e in entries[AUDIT_DRAW:]]
    assert ("flag: under 32 tokens", "P29-2") in rest  # the repeat was skipped, the next example taken
    assert sum(why == "flag: starts inside a paragraph" for why, _ in rest) == 3
