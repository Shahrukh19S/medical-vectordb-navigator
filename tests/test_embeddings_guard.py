"""Enforced: no code in `navigator/embeddings/` opens the held-out or extension key.

The held-out key opens once, after the later retrieval choices (keyword fusion, reranking) are fixed too;
the extension key opens only if the pre-registered trigger fires, by a reviewed step. The key loader already writes a permanent record for every
opening, so an early opening could not hide, but this test stops it before it can happen at all. It scans
the package's source, so it covers every module added at later steps without being edited.
"""

# re: find a load_key call naming a gated group
import re

# pathlib.Path: the package's source files
from pathlib import Path

import navigator

PACKAGE = Path(navigator.PROJECT_ROOT) / "navigator" / "embeddings"
GATED = re.compile(r"load_key\s*\([^)]*['\"](heldout|extension)['\"]")


def gated_calls(source: str) -> list[str]:
    """Every load_key call in `source` that names the held-out or extension group."""
    return [match.group(0) for match in GATED.finditer(source)]


def test_the_scan_finds_a_gated_call_when_one_exists():
    # Sabotage built in: the pattern must catch both quoting styles and a keyword argument.
    assert gated_calls('load_key("heldout", reason="x y z")')
    assert gated_calls("load_key(group='extension', reason='a b c')")
    assert not gated_calls("load_key()")


def test_no_embeddings_module_opens_a_gated_key():
    files = sorted(PACKAGE.glob("*.py"))
    assert files, "the package folder was not found"
    found = {f.name: gated_calls(f.read_text(encoding="utf-8")) for f in files}
    assert {name: calls for name, calls in found.items() if calls} == {}
