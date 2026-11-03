"""Scaffold checks: the package imports, and the repo's privacy guards are in place.

These run offline and need no keys. They exist so the very first commit already has a green suite
that proves something real (secrets stay ignored, private notes stay out of the repo).
"""

# subprocess: ask git itself what it would ignore, instead of re-implementing .gitignore rules
import subprocess

# navigator: the package under test (import also runs its .env loading)
import navigator


def _git_ignores(path: str) -> bool:
    """Return True when git's own ignore rules exclude `path` (exit code 0 from check-ignore)."""
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path],
        cwd=navigator.PROJECT_ROOT,
        capture_output=True,
        check=False,  # a non-zero exit is an answer here ("not ignored"), not an error
    )
    return result.returncode == 0


def test_project_root_is_the_repo():
    # The root must hold pyproject.toml, or every path derived from it is wrong.
    assert (navigator.PROJECT_ROOT / "pyproject.toml").is_file()


def test_real_env_file_is_ignored():
    # The real .env holds keys and must never be committable.
    assert _git_ignores(".env")


def test_env_example_is_not_ignored():
    # The placeholder file ships, so a cloner knows which settings exist.
    assert not _git_ignores(".env.example")


def test_private_handoff_folder_is_ignored():
    # Build-internal notes live in _handoff/ and never reach the public repo.
    assert _git_ignores("_handoff/BUILD-PLAN.md")
