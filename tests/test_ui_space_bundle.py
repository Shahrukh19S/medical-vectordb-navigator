"""Tests for navigator/ui/space_bundle.py: the folder uploaded to the hosting Space.

Most tests build small fake project trees in a temporary folder, so they are fast and exact. Three tests use the
real project: the real import trace (a subprocess that imports the page the way the host does), the real build,
and the empty-folder import (the built folder is the ONLY code on the path, as on the host).
"""

# json: the fake data files and the real record read back from the bundle
import json

# re: read the README's settings header
import re

# subprocess: the real import trace and the empty-folder import run in a fresh interpreter
import subprocess

# sys: the interpreter that runs the tests also runs the subprocesses
import sys
from pathlib import Path

import gradio
import pytest

import navigator
from navigator.retrieval import citations
from navigator.ui import space_bundle as sb

REAL_ROOT = navigator.PROJECT_ROOT
needs_vocabulary = pytest.mark.skipif(
    not (REAL_ROOT / "data/retrieval/vocabulary.json").is_file(),
    reason="keyword vocabulary not built (data/retrieval/)",
)

# Words and a path that the scans must catch, built from pieces so this file itself holds none of them.
# A test address for the attribution file: the build refuses without one (the real one is set at publication)
TEST_URL = "https://example.org/project/blob/main/manifest/ATTRIBUTION.md"
PLANTED_FRAMING_WORD = "Crea" + "tor"
PLANTED_DATA_WORDS = ["lear" + "ner", "mile" + "stone"]  # legitimate in public data, so the framing scan skips data
PLANTED_USER_PATH = "C:" + chr(92) + "Users" + chr(92) + "someone" + chr(92) + "file"


def write(root: Path, relative: str, text: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fake_project(tmp_path: Path, app_source: str = "", extra: dict[str, str] | None = None) -> Path:
    """A minimal project: the packages, the page module, the three data files, plus any extra modules."""
    root = tmp_path / "project"
    for package in ("navigator", "navigator/ui", "navigator/retrieval"):
        write(root, f"{package}/__init__.py")
    write(root, "navigator/ui/app.py", app_source)
    for relative in sb.DATA_FILES:
        write(root, relative, json.dumps({"ok": True}))
    for relative, text in (extra or {}).items():
        write(root, relative, text)
    return root


# --- which modules ship ---------------------------------------------------------------------------------------------


def test_a_module_imported_inside_a_function_is_followed(tmp_path):
    """The page loads its models lazily, so a reader that skipped function bodies would miss them."""
    root = fake_project(
        tmp_path,
        app_source="def load():\n    from navigator import lazy\n",
        extra={"navigator/lazy.py": ""},
    )
    assert "navigator.lazy" in sb.closure(root)


def test_a_from_import_of_a_module_is_followed_but_a_plain_name_is_not(tmp_path):
    root = fake_project(
        tmp_path,
        app_source="from navigator.retrieval import helper, NOT_A_MODULE\n",
        extra={"navigator/retrieval/helper.py": ""},
    )
    modules = sb.closure(root)
    assert "navigator.retrieval.helper" in modules
    assert not any("NOT_A_MODULE" in name for name in modules)


def test_the_command_module_is_followed_at_module_level_only(tmp_path):
    """The page borrows three functions from the retrieval command module; its other commands must not ship."""
    command = (
        "from navigator.retrieval import top\n\ndef other_command():\n    from navigator.retrieval import secret\n"
    )
    root = fake_project(
        tmp_path,
        app_source="def load():\n    from navigator.retrieval.__main__ import chosen_setup\n",
        extra={
            "navigator/retrieval/__main__.py": command,
            "navigator/retrieval/top.py": "",
            "navigator/retrieval/secret.py": "",
        },
    )
    modules = sb.closure(root)
    assert "navigator.retrieval.top" in modules
    assert "navigator.retrieval.secret" not in modules


def test_a_named_exclusion_and_everything_inside_it_stays_out(tmp_path):
    root = fake_project(
        tmp_path,
        app_source="def chain():\n    from navigator.generation import providers\n",
        extra={"navigator/generation/__init__.py": "", "navigator/generation/providers.py": ""},
    )
    assert not [name for name in sb.closure(root) if name.startswith("navigator.generation")]


def test_a_relative_import_is_refused_not_skipped(tmp_path):
    root = fake_project(tmp_path, app_source="from . import sibling\n")
    with pytest.raises(sb.BundleError, match="relative import"):
        sb.closure(root)


def test_a_package_init_ships_with_its_module(tmp_path):
    # `import a.b.c` names only the full dotted module, so each package reaches the bundle through its module alone
    root = fake_project(
        tmp_path, app_source="import navigator.retrieval.helper\n", extra={"navigator/retrieval/helper.py": ""}
    )
    assert {"navigator", "navigator.ui", "navigator.retrieval"} <= set(sb.closure(root))


TRACE = """
import sys
import navigator.ui.app
from navigator import retrieval
from navigator.embeddings import CONTESTANTS
from navigator.embeddings.encoders import Encoder
from navigator.embeddings.score import check_query_lengths
from navigator.embeddings.weights import snapshot_folder, verify
from navigator.retrieval import hybrid_pipeline, filters, index
from navigator.retrieval.__main__ import chosen_setup, connect, load_number
from navigator.retrieval.rerankers import Reranker
print("\\n".join(sorted(m for m in sys.modules if m.startswith("navigator") and sys.modules[m])))
"""


def test_the_closure_equals_what_the_hosted_start_really_imports():
    """An independent check of the reader: import what the hosted start-up imports, in a fresh interpreter, and compare."""
    run = subprocess.run([sys.executable, "-c", TRACE], cwd=REAL_ROOT, capture_output=True, text=True, check=True)
    imported = {line for line in run.stdout.splitlines() if line}
    assert set(sb.closure()) == imported


def test_held_out_and_key_code_never_ships():
    shipped = set(sb.closure())
    for name in (
        "navigator.retrieval.heldout",
        "navigator.answer_key.key_loader",
        "navigator.retrieval.retrieval_seal",
        "navigator.retrieval.retrieval_score",
        "navigator.generation",
        "navigator.ui.__main__",
        "navigator.ui.space_bundle",
        "navigator.operations",
        "navigator.operations.dashboard",
        "navigator.operations.measure",
    ):
        assert name not in shipped
    assert not [name for name in shipped if name.startswith("navigator.operations")]
    assert not [path for path in sb.expected_files() if "operations" in path]  # nor any of its files
    assert not [name for name in shipped if name.startswith("navigator.evaluation")]
    assert not [path for path in sb.expected_files() if "evaluation" in path]
    assert "navigator.evaluation" in sb.EXCLUDED  # excluded by name, not only by being unreachable


# --- the package list -----------------------------------------------------------------------------------------------


def test_requirements_pin_installed_versions_drop_the_local_build_suffix_and_skip_host_packages(tmp_path, monkeypatch):
    root = fake_project(
        tmp_path,
        app_source="import torch\nimport dotenv\nimport gradio\nimport spaces\nimport json\nimport numpy\n",
    )
    versions = {"torch": "2.11.0+cu128", "python-dotenv": "1.2.4", "numpy": "2.5.4"}
    monkeypatch.setattr(sb.importlib.metadata, "version", lambda package: versions[package])
    lines = sb.requirements_text(sb.closure(root), root).splitlines()
    assert lines == [
        "numpy==2.5.4",
        "python-dotenv==1.2.4",
        "torch==2.11.0",
    ]  # no +cu128, no gradio, no spaces, no json


def test_a_package_that_is_imported_but_not_installed_stops_the_build(tmp_path):
    root = fake_project(tmp_path, app_source="import not_a_real_package_xyz\n")
    with pytest.raises(sb.BundleError, match="not installed"):
        sb.requirements_text(sb.closure(root), root)


def test_the_real_requirements_cover_every_third_party_import_and_nothing_extra():
    modules = sb.closure()
    lines = sb.requirements_text(modules).splitlines()
    names = {line.split("==")[0] for line in lines}
    assert {"torch", "transformers", "numpy", "pinecone", "python-dotenv", "tokenizers", "huggingface_hub"} <= names
    assert names.isdisjoint({"gradio", "spaces", "langchain", "ragas"})
    assert all("+" not in line for line in lines)
    for top in sb.third_party(modules):
        assert sb.PACKAGE_OF.get(top, top) in names


# --- the folder -----------------------------------------------------------------------------------------------------


@needs_vocabulary
def test_the_real_build_holds_exactly_the_allow_list_and_no_secrets_file(tmp_path):
    dest = tmp_path / "out"
    files = sb.build(dest, attribution_url=TEST_URL)
    assert files == sb.expected_files()
    assert files == sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert not any(name.startswith(".") or "/." in name or name.endswith(".env") for name in files)
    assert not any(name.startswith(("tests/", "results/")) and name not in sb.DATA_FILES for name in files)
    assert len(files) == len(sb.closure()) + 3 + len(sb.DATA_FILES)  # modules + app/requirements/README + data


def test_the_bundle_refuses_a_destination_that_is_not_its_own_and_not_empty(tmp_path):
    root = fake_project(tmp_path)
    other = tmp_path / "something"
    write(tmp_path, "something/precious.txt", "keep")
    with pytest.raises(sb.BundleError, match="not empty"):
        sb.build(other, root, TEST_URL)
    assert (other / "precious.txt").read_text(encoding="utf-8") == "keep"


def test_a_rebuild_replaces_the_bundle_folder_and_drops_stale_files(tmp_path):
    root = fake_project(tmp_path)
    sb.build(root=root, attribution_url=TEST_URL)
    stale = root / "space" / "stale.txt"
    stale.write_text("old", encoding="utf-8")
    files = sb.build(root=root, attribution_url=TEST_URL)
    assert not stale.exists()
    assert files == sb.expected_files(root)


def test_a_missing_data_file_stops_the_build_with_its_name(tmp_path):
    root = fake_project(tmp_path)
    (root / "data/retrieval/vocabulary.json").unlink()
    with pytest.raises(sb.BundleError, match="vocabulary.json is missing"):
        sb.build(tmp_path / "out", root, TEST_URL)


def test_a_leak_in_a_data_file_stops_the_build_and_removes_the_folder(tmp_path):
    root = fake_project(tmp_path)
    write(root, "manifest/manifest.json", json.dumps({"path": PLANTED_USER_PATH}))
    dest = tmp_path / "out"
    with pytest.raises(sb.BundleError, match="local path"):
        sb.build(dest, root, TEST_URL)
    assert not dest.exists()


def test_a_framing_word_in_a_written_file_stops_the_build(tmp_path, monkeypatch):
    root = fake_project(tmp_path)
    monkeypatch.setattr(
        sb, "readme_text", lambda modules, root, url=None: f"A demo for the {PLANTED_FRAMING_WORD}" + chr(10)
    )
    with pytest.raises(sb.BundleError, match=f"framing word '{PLANTED_FRAMING_WORD}'"):
        sb.build(tmp_path / "out", root, TEST_URL)


def test_a_framing_word_in_a_data_file_is_not_a_hit(tmp_path):
    """Article titles and the keyword word list are public data, not our wording: only the leak scan covers them."""
    root = fake_project(tmp_path)
    write(root, "data/retrieval/vocabulary.json", json.dumps(PLANTED_DATA_WORDS))
    assert sb.build(tmp_path / "out", root, TEST_URL)


# --- the app file and the README ------------------------------------------------------------------------------------


def test_the_app_file_imports_the_host_library_first_and_starts_at_module_level():
    lines = [line for line in sb.SHIM.splitlines() if line.startswith(("import ", "from "))]
    assert lines[0] == "import spaces"  # before anything that could import torch
    assert "app.run_hosted(spaces.GPU)" in sb.SHIM
    assert "__main__" not in sb.SHIM  # the host runs the file as a script; a guard would never start the page
    compile(sb.SHIM, "app.py", "exec")


def test_the_readme_header_names_the_sdk_and_python_and_the_body_carries_the_statements():
    text = sb.readme_text(sb.closure())
    header = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL).group(1)
    fields = dict(line.split(": ", 1) for line in header.splitlines())
    assert fields["sdk"] == "gradio"
    assert fields["sdk_version"] == gradio.__version__
    assert fields["python_version"] == '"3.12"'
    assert fields["app_file"] == "app.py"
    assert citations.NON_DIAGNOSTIC_STATEMENT in text and citations.ATTRIBUTION_LINE in text


def test_the_readme_header_carries_the_licence_and_a_short_description_that_fits_the_card():
    # Uploading the README replaces the host's own header, so both settings must be written by the build.
    header = re.match(r"---\n(.*?)\n---\n", sb.readme_text(sb.closure()), re.DOTALL).group(1)
    fields = dict(line.split(": ", 1) for line in header.splitlines())
    assert fields["license"] == "mit"
    description = fields["short_description"]
    assert description == sb.SHORT_DESCRIPTION and 0 < len(description) <= 60
    assert ":" not in description and "#" not in description  # either would change how the header line is read


# --- the hosted folder must carry the link to the attribution file -----------------------------------------------------


def test_the_readme_points_to_the_attribution_file_with_the_same_line_as_the_page():
    text = sb.readme_text(sb.closure(), attribution_url=TEST_URL)
    assert sb.page_logic.attribution_pointer(TEST_URL) in text and f'href="{TEST_URL}" target="_blank"' in text


@pytest.mark.parametrize("address", ["", "http://example.org/a", "not a link"])
def test_the_build_refuses_without_a_plain_https_attribution_address_and_writes_nothing(tmp_path, address):
    root = fake_project(tmp_path)
    dest = tmp_path / "out"
    with pytest.raises(sb.BundleError, match="attribution address is not set"):
        sb.build(dest, root, address)
    assert not dest.exists()


def test_by_default_the_build_uses_the_address_the_copied_page_will_show(tmp_path, monkeypatch):
    # The default is the page's own constant, read at build time; test both states by setting it, never by reading
    # whatever the repository holds today (it is empty until publication, then filled).
    root = fake_project(tmp_path)
    monkeypatch.setattr(sb.page_logic, "ATTRIBUTION_URL", TEST_URL)
    sb.build(tmp_path / "out", root)
    assert f'href="{TEST_URL}"' in (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    monkeypatch.setattr(sb.page_logic, "ATTRIBUTION_URL", "")
    with pytest.raises(sb.BundleError, match="attribution address is not set"):
        sb.build(tmp_path / "out2", root)


# --- the build command reports a refusal as one plain line ------------------------------------------------------------


def test_the_build_command_prints_a_refusal_as_one_plain_line_and_fails(monkeypatch, capsys):
    # The real build with no address set: it refuses before writing anything, so the real output folder is never touched.
    from navigator.ui import __main__ as launcher

    monkeypatch.setattr(sb.page_logic, "ATTRIBUTION_URL", "")
    assert launcher.main(["--build-space"]) == 1
    out, err = capsys.readouterr()
    assert err.startswith("The Space folder was not built: the attribution address is not set")
    assert "ATTRIBUTION_URL" in err and "Traceback" not in err + out and len(err.strip().splitlines()) == 1
    assert "Wrote" not in out  # the success line is not printed


def test_the_build_command_reports_every_kind_of_refusal_the_same_way(monkeypatch, capsys):
    from navigator.ui import __main__ as launcher

    def refuse():
        raise sb.BundleError("hygiene scan failed, folder removed")

    monkeypatch.setattr(sb, "build", refuse)
    assert launcher.main(["--build-space"]) == 1
    assert capsys.readouterr().err == "The Space folder was not built: hygiene scan failed, folder removed\n"


def test_the_build_command_does_not_hide_a_real_bug(monkeypatch):
    # Only the build's own refusal is a message; any other error is a defect and must keep its traceback.
    from navigator.ui import __main__ as launcher

    def broken():
        raise ValueError("a bug")

    monkeypatch.setattr(sb, "build", broken)
    with pytest.raises(ValueError, match="a bug"):
        launcher.main(["--build-space"])


def test_the_readme_lists_every_shipped_file_under_its_folder_with_counts_read_from_the_build():
    """The visitor-facing structure is generated from the closure, so it cannot drift from what is uploaded."""
    modules = sb.closure()
    text = sb.readme_text(modules)
    assert f"({len(modules)} modules, grouped by folder)" in text
    for group, files in sb.module_groups(modules).items():
        line = next(line for line in text.splitlines() if line.startswith("- ") and sb.GROUP_ROLES[group] in line)
        assert all(f"`{name}`" in line for name in files)
        if group != sb.TOP_LEVEL:
            assert line.startswith(f"- `{group}/`")
    for path in sb.DATA_FILES:
        assert f"`{path}`" in text
    assert f"the {len(sb.third_party(modules))} packages" in text
    assert f"about {sb.download_gib():.1f} GiB" in text and 2.0 < sb.download_gib() < 3.5


def test_the_readme_lists_the_page_first_and_reads_as_public_copy():
    text = sb.readme_text(sb.closure())
    code_lines = [line for line in text.splitlines() if line.startswith("- ") and "Files:" in line]
    assert code_lines[0].startswith("- `ui/`")
    # built from code points so this file itself holds none of the characters it forbids
    em_dash, en_dash, section_sign = chr(0x2014), chr(0x2013), chr(0xA7)
    assert em_dash not in text and en_dash not in text  # no em or en dashes (they read as machine-written)
    assert section_sign not in text


def test_a_folder_the_readme_does_not_describe_stops_the_build(tmp_path):
    root = fake_project(
        tmp_path,
        app_source="import navigator.newgroup.thing\n",
        extra={"navigator/newgroup/__init__.py": "", "navigator/newgroup/thing.py": ""},
    )
    with pytest.raises(sb.BundleError, match="does not describe it"):
        sb.build(tmp_path / "out", root, TEST_URL)


@pytest.mark.skipif(not (REAL_ROOT / ".git").exists(), reason="not a git checkout (for example a source archive)")
def test_the_bundle_folder_is_git_ignored():
    run = subprocess.run(["git", "check-ignore", "-q", "space/app.py"], cwd=REAL_ROOT, check=False)  # 0 = ignored
    assert run.returncode == 0


# --- the empty-folder import ----------------------------------------------------------------------------------------

FROM_THE_BUNDLE = """
import sys
sys.path.insert(0, sys.argv[1])
import navigator
assert navigator.__file__.startswith(sys.argv[1]), navigator.__file__
import navigator.ui.app as app
from navigator.retrieval import filters, index
from navigator.retrieval.__main__ import chosen_setup, load_number
vocab = filters.vocabulary(filters.load_articles(index.ROOT / index.MANIFEST_FILE))
print(chosen_setup(), len(load_number()), len(vocab.topics), len(vocab.journals), vocab.years[0])
"""


@needs_vocabulary
def test_the_built_folder_alone_imports_the_page_and_reads_its_three_data_files(tmp_path):
    """Run from the built folder with nothing else on the path: what the page reads at start must be inside it."""
    dest = tmp_path / "bundle"
    sb.build(dest, attribution_url=TEST_URL)
    run = subprocess.run(
        [sys.executable, "-I", "-c", FROM_THE_BUNDLE, str(dest)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-800:]
    setup, words, topics, journals, first_year = run.stdout.split()
    assert setup == "hybrid+medcpt-cross"
    assert int(words) > 10_000 and int(topics) >= 2 and int(journals) > 10 and int(first_year) > 1900
