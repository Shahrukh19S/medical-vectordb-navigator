"""Choose the articles a reviewer reads in the clean-text audit (the manual check), reproducibly from a seed.

Two parts:
- 10 SEEDED articles, one per cell of topic (2) x article bucket (5), so every kind of article is read once
  per topic. The manifest is shuffled with a fixed seed and each cell takes the first article whose publisher
  is not already in the set; a cell that cannot get a new publisher takes its first article. The manifest has no
  publisher field, so the DOI prefix (the registrant, for example 10.3390) stands in for the publisher.
- the 5 articles with the LOWEST kept share (from the clean-text report), where cleaning removed the most;
  one already among the seeded ten is skipped and the next lowest taken.

The seed is fixed in code before any article is seen, so the sample is never chosen to look good.
"""

# random.Random: a seeded, private shuffle (never the global random state)
import random

AUDIT_SEED = 2026
LOWEST_SHARE_COUNT = 5


def publisher(article: dict) -> str:
    """The DOI prefix ("10.3390"), or "(no doi)"."""
    doi = article.get("doi") or ""
    return doi.split("/", 1)[0] if "/" in doi else "(no doi)"


def audit_set(articles: list[dict], report: dict, seed: int = AUDIT_SEED) -> list[dict]:
    """The audit list: the 10 seeded articles (cell order) then the 5 lowest kept share."""
    order = sorted(articles, key=lambda a: a["pmcid"])
    random.Random(seed).shuffle(order)
    cells = sorted({(a["topic"], a["bucket"]) for a in articles})
    chosen, used = {}, set()
    for strict in (True, False):  # first pass: a new publisher per cell; second pass: fill what is left
        for article in order:
            cell = (article["topic"], article["bucket"])
            if cell in chosen or (strict and publisher(article) in used):
                continue
            chosen[cell] = article
            used.add(publisher(article))
    picked = [dict(entry(chosen[cell], report), why=f"seeded: {cell[0]} / {cell[1]}") for cell in cells]
    by_pmcid = {a["pmcid"]: a for a in articles}
    taken = {p["pmcid"] for p in picked}
    lowest = [e for e in report["checks"]["lowest_kept_share"] if e["pmcid"] not in taken]
    for low in lowest[:LOWEST_SHARE_COUNT]:
        picked.append(dict(entry(by_pmcid[low["pmcid"]], report), why=f"lowest kept share ({low['kept_share']:.0%})"))
    return picked


def entry(article: dict, report: dict) -> dict:
    """What the reader needs to find and compare the article (no article text beyond the manifest's title)."""
    return {
        "pmcid": article["pmcid"],
        "topic": article["topic"],
        "bucket": article["bucket"],
        "journal": article["journal"],
        "publisher_prefix": publisher(article),
        "pmc_url": article["pmc_url"],
        "kept_words": report["per_article"][article["pmcid"]]["kept_words"],
    }
