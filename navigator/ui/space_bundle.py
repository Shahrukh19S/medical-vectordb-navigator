"""Build the folder that is uploaded to the hosting Space: `python -m navigator.ui --build-space`.

A Space is a small website host. It runs one app file and installs a package list, so everything the page needs
has to be in one folder. This module writes that folder (`space/`, git-ignored, never edited by hand):

- `app.py`: three lines that start the hosted page (see `SHIM`).
- `requirements.txt`: the packages the page imports, pinned to the versions installed here.
- `README.md`: the Space's settings header (Gradio SDK, Python 3.12) and a short description.
- the `navigator` modules the page reaches, and the three data files it reads at start.

Which modules? Not a hand-kept list. `closure()` reads the source: it starts at the page's module and follows
every `import` statement, including the ones inside functions (the page loads its models lazily, so a plain
`import` of the page would miss them). A module the hosted page never calls is excluded by name (`EXCLUDED`).

The hygiene scan (`scan`) runs over the finished folder, because the folder's README becomes public with the Space:
the leak patterns (paths, emails, keys, ORCID iDs) over the files this module writes and the three data files, and
the framing words over the files this module writes. The copied code is the project's own: it is scanned at every
commit and framing-checked by its own guard tests, and those guards have to spell the patterns and words they
reject, so scanning the copies for them would flag the guards themselves.
"""

from __future__ import annotations

# ast: read each module's import statements without running it
import ast

# importlib.metadata: the installed version of each package, for the pinned package list
import importlib.metadata

# shutil: copy files and replace the output folder
import shutil

# sys.stdlib_module_names: which imports need no package
import sys

# pathlib.Path: the paths of the folder being written
from pathlib import Path

import gradio

import navigator
from navigator.embeddings import weights
from navigator.embeddings.build import framing_words
from navigator.records import scan_for_leaks
from navigator.retrieval import citations, rerankers

# page_logic: the attribution file's address and the line that points to it (the page and this README share them)
from navigator.ui import page_logic

ROOT = navigator.PROJECT_ROOT
SPACE_DIR = "space"  # the output folder, relative to the project root
START_MODULE = "navigator.ui.app"

# Two settings in the Space README's header. Uploading a README replaces the whole header the host made when the Space
# was created, so the licence and the short description must be written here or they drop off the Space page.
# The short description is shown on the Space's thumbnail card and must be 60 characters at most (the host's
# configuration page states no limit, but other Spaces' commits show the Hub refusing a longer one).
SPACE_LICENSE = "mit"
SHORT_DESCRIPTION = "Cited, filterable hybrid search over 500 PMC articles"

# Modules the hosted page never calls, left out on purpose. The generation package is the written-answer path,
# which the hosted page does not have (its function-level imports are never reached there); the launch command
# starts the local page; this module writes the bundle; the operations package (the local page's "Cost and speed" tab
# and the measurement tools) is imported only when the page is not hosted; the evaluation package (the judge, the
# key's references and the held-out opening) is never part of the hosted page.
EXCLUDED = (
    "navigator.generation",
    "navigator.ui.__main__",
    "navigator.ui.space_bundle",
    "navigator.operations",
    "navigator.evaluation",
)

# The command-line module the page borrows three small functions from (the setup name, the vocabulary loader and
# the Pinecone client). Its function-level imports belong to the other commands in it (scoring, held-out checks,
# key loading), which the page never calls and the Space must not carry; only its module-level imports are followed.
TOP_LEVEL_ONLY = ("navigator.retrieval.__main__",)

# What the page reads at start, as paths from the project root (the same paths work inside the Space).
DATA_FILES = (
    "manifest/manifest.json",  # every article's metadata: the filters and the citations
    "data/retrieval/vocabulary.json",  # the keyword weights' word list: turns a question into a sparse query
    "results/retrieval_scores_main.json",  # which retrieval setup won: the page uses that one
)

# Packages the host provides itself: Gradio at the `sdk_version` in the README header, `spaces` preinstalled.
HOST_PROVIDED = ("gradio", "spaces")
# The few imports whose package name differs from the import name.
PACKAGE_OF = {"dotenv": "python-dotenv"}

# The files this module writes itself (the rest are copies of project files).
WRITTEN_FILES = ("app.py", "requirements.txt", "README.md")

# The Space's app file. The host runs it as a script, so the page starts at module level (no `__main__` guard).
# `spaces` is imported before anything that imports torch, so its GPU patch is in place first.
SHIM = '''"""Entry point of the hosted search page: the host runs this file."""

# spaces: the host's GPU library; imported first so it can set up before torch loads
import spaces

from navigator.ui import app

app.run_hosted(spaces.GPU)
'''


class BundleError(Exception):
    """The folder could not be built safely or completely: the attribution address unset, an output folder in the
    way, a package or data file missing, a relative import, or a scan hit."""


def module_file(name: str, root: Path = ROOT) -> Path | None:
    """The source file of a dotted module name (a package's `__init__.py` counts), or None if it is not ours."""
    base = root / Path(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def statements_outside_functions(node: ast.AST):
    """Every syntax node under `node` except the insides of functions (the module-level code, if/try blocks too)."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        yield child
        yield from statements_outside_functions(child)


def imported_names(path: Path, module_level_only: bool = False) -> set[str]:
    """Every module name a file imports, anywhere in it (also inside functions), or only at module level.

    `from a.b import c` yields `a.b` and `a.b.c`: `c` may be a module (then it must be bundled) or a plain name
    (then no file exists for it and it is skipped by the caller).
    """
    names: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = statements_outside_functions(tree) if module_level_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise BundleError(f"{path.name}: a relative import; the bundle reader follows absolute imports only")
            names.add(node.module or "")
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def excluded(name: str) -> bool:
    """True if `name` is one of the named exclusions or lives inside one."""
    return any(name == gone or name.startswith(gone + ".") for gone in EXCLUDED)


def closure(root: Path = ROOT) -> list[str]:
    """Every project module the hosted page reaches, as dotted names, sorted (packages included)."""
    found: set[str] = set()
    pending = [START_MODULE]
    while pending:
        name = pending.pop()
        if name in found or excluded(name) or not name.startswith("navigator"):
            continue
        path = module_file(name, root)
        if path is None:
            continue  # a plain name taken from a module (a function or constant), not a module
        found.add(name)
        pending.extend(imported_names(path, module_level_only=name in TOP_LEVEL_ONLY))
        parent, _, _ = name.rpartition(".")
        if parent:
            pending.append(parent)  # a package's own `__init__.py` runs when a module inside it is imported
    return sorted(found)


def third_party(modules: list[str], root: Path = ROOT) -> list[str]:
    """The top-level package names the bundled modules import, minus the standard library and the host's own."""
    tops: set[str] = set()
    for name in modules:
        path = module_file(name, root)
        for imported in imported_names(path):
            top = imported.split(".")[0]
            if top and top != "navigator" and top not in sys.stdlib_module_names:
                tops.add(top)
    return sorted(tops - set(HOST_PROVIDED))


def requirements_text(modules: list[str], root: Path = ROOT) -> str:
    """One `package==version` line per third-party package, from the versions installed here.

    A local build suffix (torch's `+cu128` marks a CUDA 12.8 wheel) is dropped: the host installs its own build of
    that version from the package index.
    """
    lines = []
    for top in third_party(modules, root):
        package = PACKAGE_OF.get(top, top)
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise BundleError(f"{package} is imported by the page but is not installed here") from error
        lines.append(f"{package}=={version.split('+')[0]}")
    return "\n".join(sorted(lines)) + "\n"


TOP_LEVEL = "navigator"  # the group for the modules that sit directly in the package folder

# What each group of modules is for, in the README's own words. A group that reaches the bundle without a line
# here stops the build (see `module_groups`), so the README can never list code it does not describe.
GROUP_ROLES = {  # in the order the README lists them
    "ui": "the page itself. `app.py` draws it and starts it on the host; `page_logic.py` holds the plain functions "
    "behind it (filters, the search, the daily limit, the notices).",
    "retrieval": "the search. Meaning search and keyword search against Pinecone, the merge of the two result lists, "
    "the reranker that orders the final five, and the citations attached to each passage.",
    "embeddings": "loads the model that turns a question into a vector (bge-m3) and checks its weights. Some files "
    "here are present only because other modules import them.",
    "chunks": "pinned model versions, tokenizer helpers and the passage-fit check, present because other modules "
    "import them.",
    "answer_key": "the keyword-scoring maths the search uses, plus one file-layout module another module imports "
    "(the evaluation answer key itself is not here).",
    TOP_LEVEL: "the package marker and a shared file writer.",
}

# What each data file is, for the README (the list of files itself is `DATA_FILES`).
DATA_ROLES = {
    "manifest/manifest.json": "every article's metadata (journal, year, licence, link), used for the filters and the citations.",
    "data/retrieval/vocabulary.json": "the word list that turns a question into a keyword search.",
    "results/retrieval_scores_main.json": "the measured result that says which search setup won, so the page uses it.",
}


def module_groups(modules: list[str], root: Path = ROOT) -> dict[str, list[str]]:
    """The bundled modules grouped by the folder they live in, as file names: {group: [file, ...]}."""
    groups: dict[str, list[str]] = {}
    for name in modules:
        parts = name.split(".")
        file = module_file(name, root).name
        in_package = len(parts) > 2 or (len(parts) == 2 and file == "__init__.py")
        group = parts[1] if in_package else TOP_LEVEL
        if group not in GROUP_ROLES:
            raise BundleError(f"the bundle holds {group!r} code but GROUP_ROLES does not describe it yet")
        groups.setdefault(group, []).append(file)
    return {group: sorted(groups[group]) for group in GROUP_ROLES if group in groups}


def download_gib() -> float:
    """The total size of the model weights the hosted start-up downloads, in GiB, from the pinned sizes."""
    sizes = [weights.PINNED["bge-m3"].size, *(pin.size for pin in rerankers.PINNED.values())]
    return sum(sizes) / 2**30


def organisation_text(modules: list[str], root: Path = ROOT) -> str:
    """The README section for visitors: what the folder holds. Counts and file names are read from the build."""
    groups = module_groups(modules, root)
    packages = len(third_party(modules, root))
    lines = [
        "## How this Space is organised",
        "",
        "This Space is a generated copy of the part of the project that the search page needs. The full project has",
        "more code than this (building the corpus, cutting it into passages, the evaluation and the answer",
        "writing); none of that runs here. The copy is rebuilt from the project with one command and never edited",
        "by hand, so its code files are identical to the project's own.",
        "",
        "**Files written for the Space:**",
        "- `app.py`: the entry point the host runs. It starts the page and gives it the host's GPU.",
        f"- `requirements.txt`: the {packages} packages the host installs first.",
        "- `README.md`: this file. The settings at the top tell the host the SDK (Gradio) and the Python version.",
        "",
        "**Data files, copied as they are:**",
        *(f"- `{path}`: {DATA_ROLES[path]}" for path in DATA_FILES),
        "",
        f"**Code, in `navigator/` ({len(modules)} modules, grouped by folder):**",
    ]
    for group, files in groups.items():
        where = "top level" if group == TOP_LEVEL else f"`{group}/`"
        names = ", ".join(f"`{file}`" for file in files)
        lines.append(f"- {where}: {GROUP_ROLES[group]} Files: {names}.")
    lines += [
        "",
        "**At start-up** the host installs the packages and runs `app.py`. It downloads the model weights at their",
        f"pinned versions (about {download_gib():.1f} GiB in total), checks their hashes, loads them and connects to",
        "the search index with a secret key that lives in the Space's settings, never in a file.",
        "",
        "**What is not here:** the written-answer code, the evaluation and held-out code, the answer key, and any key",
        "or local settings file. This Space shows search and citations only.",
    ]
    return "\n".join(lines) + "\n"


def readme_text(modules: list[str], root: Path = ROOT, attribution_url: str | None = None) -> str:
    """The Space's README: the settings header the host reads, a short description, then how the folder is organised.

    `attribution_url` defaults to the page's own address constant, so the README and the page point to the same file.
    """
    return (
        "---\n"
        "title: Medical VectorDB Navigator\n"
        "sdk: gradio\n"
        f"sdk_version: {gradio.__version__}\n"
        'python_version: "3.12"\n'
        "app_file: app.py\n"
        "pinned: false\n"
        f"license: {SPACE_LICENSE}\n"
        f"short_description: {SHORT_DESCRIPTION}\n"
        "---\n\n"
        "# Medical VectorDB Navigator\n\n"
        "Search 500 open-access articles on type 2 diabetes and fatty liver disease. Each result is a passage with\n"
        "its source, licence and a link to the article. This demo shows search and citations only.\n\n"
        f"{citations.NON_DIAGNOSTIC_STATEMENT}\n\n"
        f"{citations.ATTRIBUTION_LINE}\n\n"
        f"{page_logic.attribution_pointer(attribution_url)}\n\n"
        f"{organisation_text(modules, root)}"
    )


def expected_files(root: Path = ROOT) -> list[str]:
    """Every path the finished folder must hold, relative to it, sorted: the exact allow-list."""
    modules = [module_file(name, root).relative_to(root).as_posix() for name in closure(root)]
    return sorted(["app.py", "requirements.txt", "README.md", *modules, *DATA_FILES])


def scan(folder: Path) -> list[str]:
    """Hygiene hits in a finished folder, as readable lines (empty = clean). See the module docstring for scope."""
    hits = []
    for relative in sorted(WRITTEN_FILES + DATA_FILES):
        text = (folder / relative).read_text(encoding="utf-8")
        hits.extend(f"{relative}: leak pattern '{name}'" for name in scan_for_leaks(text))
        if relative in WRITTEN_FILES:
            hits.extend(f"{relative}: framing word '{word}'" for word in framing_words(text))
    return hits


def build(dest: Path | None = None, root: Path = ROOT, attribution_url: str | None = None) -> list[str]:
    """Write the folder, scan it, and return its file paths. Refuses to touch anything but its own output.

    `dest` defaults to `space/` under the project root, which is replaced on every build (it is generated and
    git-ignored). Any other destination must not exist yet or must be empty.
    Refuses, before writing anything, while the attribution file's address is not a plain https link: the hosted page
    is public, so it must link to the authors and licences of the articles it quotes. `attribution_url` defaults to the
    page's constant (the value the copied page will show); tests pass their own address.
    """
    url = page_logic.ATTRIBUTION_URL if attribution_url is None else attribution_url
    if not page_logic.safe_link(url):
        raise BundleError(
            "the attribution address is not set: put the https address of "
            f"{page_logic.ATTRIBUTION_FILE} in the published repository into ATTRIBUTION_URL "
            "(navigator/ui/page_logic.py), then build again"
        )
    dest = dest or root / SPACE_DIR
    if dest.exists() and any(dest.iterdir()):
        if dest.resolve() != (root / SPACE_DIR).resolve():
            raise BundleError(f"{dest} exists and is not empty; the bundle only replaces its own space/ folder")
        shutil.rmtree(dest)
    modules = closure(root)
    try:
        for relative in expected_files(root):
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if relative == "app.py":
                target.write_text(SHIM, encoding="utf-8")
            elif relative == "requirements.txt":
                target.write_text(requirements_text(modules, root), encoding="utf-8")
            elif relative == "README.md":
                target.write_text(readme_text(modules, root, url), encoding="utf-8")
            else:
                source = root / relative
                if not source.is_file():
                    raise BundleError(f"{relative} is missing; build it first (it is read by the page at start)")
                shutil.copyfile(source, target)
    except BundleError:
        shutil.rmtree(dest, ignore_errors=True)  # never leave a half-written folder where it could be uploaded
        raise
    hits = scan(dest)
    if hits:
        shutil.rmtree(dest)  # never leave a folder that failed its scan where it could be uploaded
        raise BundleError("hygiene scan failed, folder removed:\n" + "\n".join(hits))
    return sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
