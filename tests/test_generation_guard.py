"""Enforced: no code in `navigator/generation/` opens the held-out or extension key groups.

Answers are written for the main questions only; the held-out set opens once, in its own module, later.
"""

import re

import navigator

PACKAGE = navigator.PROJECT_ROOT / "navigator" / "generation"
GATED = re.compile(r"load_key\s*\([^)]*['\"](heldout|extension)['\"]")


def test_the_scan_finds_a_gated_call_when_one_exists():
    assert GATED.search("load_key('heldout', reason='x')") and GATED.search('load_key(\n "extension")')


def test_no_generation_module_opens_a_gated_key_group():
    files = sorted(PACKAGE.glob("*.py"))
    assert files, "the generation package has no modules to scan"
    for path in files:
        assert not GATED.search(path.read_text(encoding="utf-8")), f"{path.name} opens a gated key group"
