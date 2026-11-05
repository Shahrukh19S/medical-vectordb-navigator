"""Read the manifest's articles and their raw XML, refusing any file that is missing or has changed.

The corpus gate stored each included article as `data/raw/<pmcid>.<pmc_version>.xml` and wrote that file's md5
into the manifest (`raw_md5`). Every clean-text step reads its input through `read_article`, so a file that was
edited, truncated or swapped after the gate is caught here, before any text is taken from it.
"""

# hashlib: recompute each file's md5 and compare it with the manifest's value (an integrity check)
import hashlib

# json: read the committed manifest
import json

# xml.etree.ElementTree: standard-library XML parser (it does not fetch external entities or DTDs)
import xml.etree.ElementTree as ET

# pathlib.Path: the type of the paths below
from pathlib import Path

# the corpus package knows where the manifest and the raw files live
from navigator.corpus import MANIFEST_DIR, RAW_DIR


class RawFileError(Exception):
    """A manifest article's raw XML is missing or no longer matches the md5 the manifest recorded."""


def load_articles(manifest_dir: Path = MANIFEST_DIR) -> list[dict]:
    """The manifest's article entries, in the manifest's own (sorted) order."""
    return json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))["articles"]


def raw_path(article: dict, raw_dir: Path = RAW_DIR) -> Path:
    """Where the gate stored this article's XML: `<pmcid>.<pmc_version>.xml`."""
    return raw_dir / f"{article['pmcid']}.{article['pmc_version']}.xml"


def read_article(article: dict, raw_dir: Path = RAW_DIR) -> ET.Element:
    """Parse one article's XML after checking that the file exists and its md5 equals the manifest's `raw_md5`."""
    path = raw_path(article, raw_dir)
    if not path.is_file():
        raise RawFileError(f"{article['pmcid']}: raw file {path.name} is missing")
    data = path.read_bytes()
    # md5 here is an integrity check against the value recorded at gate time, not a security measure.
    if hashlib.md5(data).hexdigest() != article["raw_md5"]:
        raise RawFileError(f"{article['pmcid']}: {path.name} has changed since the manifest was written")
    return ET.fromstring(data)
