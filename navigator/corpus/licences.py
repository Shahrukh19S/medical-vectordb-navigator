"""Licence normalisation: three sources spell licences three ways; this module maps them to one family.

- Europe PMC search gives a lowercased family with no version: "cc by", "cc by-sa", "cc0".
- NCBI's PMC Cloud record gives `license_code`: "CC BY", "CC BY-SA", "CC0", or "TDM" (author manuscripts
  released for text mining, which is NOT a Creative Commons licence).
- The article's own XML gives a URL: https://creativecommons.org/licenses/by/4.0/ (family AND version).

Families are written in one canonical form ("cc-by", "cc-by-sa", "cc0", "cc-by-nc", ...), so comparing two
sources is a plain string comparison. Only ALLOWED_FAMILIES may enter the corpus.
"""

# re: pull the family and version out of a Creative Commons URL
import re

ALLOWED_FAMILIES = frozenset({"cc-by", "cc-by-sa", "cc0"})

# https://creativecommons.org/licenses/<terms>/<version>/  or  .../publicdomain/zero/<version>/
_CC_URL = re.compile(
    r"creativecommons\.org/(?:licenses/(?P<terms>[a-z-]+)|publicdomain/(?P<pd>zero))/(?P<version>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def family_from_code(code: str | None) -> str | None:
    """Canonical family from a Europe PMC or NCBI code ("cc by", "CC BY-SA", "CC0"); None if absent or not CC.

    "TDM" and any other non-Creative-Commons code return None, so they can never match an allowed family.
    """
    if not code:
        return None
    text = code.strip().lower().replace("_", "-")
    if text in {"cc0", "cc 0", "cc-0", "cc zero"}:
        return "cc0"
    if not text.startswith("cc"):
        return None  # TDM, "other", custom licences
    # "cc by-nc-sa" / "cc-by-nc-sa" / "cc by nc sa" -> "cc-by-nc-sa"
    parts = re.split(r"[\s-]+", text)
    return "-".join(parts)


def family_and_version_from_url(url: str | None) -> tuple[str | None, str | None]:
    """Family and version from a Creative Commons URL; (None, None) if it is not one we can read."""
    if not url:
        return None, None
    match = _CC_URL.search(url)
    if not match:
        return None, None
    if match.group("pd"):
        return "cc0", match.group("version")
    return "cc-" + match.group("terms").lower(), match.group("version")
