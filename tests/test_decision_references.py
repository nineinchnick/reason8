"""Every reference to a decision record in the repository points at a record that exists.

Records are renumbered when they are merged or reordered, so a stale number or file name
would point at a missing or a different record. This checks the links to record files, with
their anchors, and every "ADR NNNN" in docs, code comments and docstrings.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from reason8.paths import REPO_ROOT

DECISIONS = REPO_ROOT / "docs" / "decisions"
TEXT_SUFFIXES = {".md", ".py", ".as", ".cpp", ".h", ".lua", ".sh", ".yaml", ".yml", ".json"}
TEXT_SUFFIXES |= {".ipynb", ".toml"}

#: A record's file name, as linked from another record or from anywhere else.
RECORD_FILE_HERE = re.compile(r"\b\d{4}-[a-z0-9-]+\.md\b")
RECORD_FILE = re.compile(r"(?<=decisions/)\d{4}-[a-z0-9-]+\.md\b")
#: A Markdown link to a record, with its text and an optional anchor.
RECORD_LINK = re.compile(
    r"\[([^\]]*)\]\((?:[^)\s]*decisions/)?((\d{4})-[a-z0-9-]+\.md)(?:#([^)\s]+))?\)"
)
#: "ADR NNNN", also broken over a line inside a comment or a docstring.
ADR_MENTION = re.compile(r"\bADR\s+(?:(?:#|//|--)\s*)?(\d{4})\b")


def tracked_files() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [REPO_ROOT / name for name in listed if Path(name).suffix in TEXT_SUFFIXES]


def records() -> dict[str, Path]:
    return {path.name[:4]: path for path in DECISIONS.glob("[0-9][0-9][0-9][0-9]-*.md")}


def anchors(path: Path) -> set[str]:
    """GitHub's anchors of a Markdown file's headings."""
    found = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"#+ (.*)", line)
        if heading:
            text = re.sub(r"[^\w\- ]", "", heading.group(1).strip().lower())
            found.add(text.replace(" ", "-"))
    return found


@pytest.fixture(scope="module")
def texts() -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8") for path in tracked_files() if path.is_file()}


def test_records_are_numbered_without_gaps():
    numbers = sorted(int(number) for number in records())
    assert numbers == list(range(1, len(numbers) + 1))


def test_every_record_is_in_the_index():
    index = (DECISIONS / "README.md").read_text(encoding="utf-8")
    for number, path in records().items():
        assert f"[{number}. " in index and f"]({path.name})" in index, path.name


def test_record_files_exist(texts):
    names = {path.name for path in records().values()}
    missing = [
        f"{path.relative_to(REPO_ROOT)}: {match.group(0)}"
        for path, text in texts.items()
        for match in (RECORD_FILE_HERE if path.parent == DECISIONS else RECORD_FILE).finditer(text)
        if match.group(0) not in names
    ]
    assert not missing


def test_record_links_agree_with_their_text_and_anchors(texts):
    wrong = []
    for path, text in texts.items():
        for match in RECORD_LINK.finditer(text):
            label, name, number, anchor = match.groups()
            if path.parent != DECISIONS and "decisions/" not in match.group(0):
                continue
            mentioned = ADR_MENTION.search(label) or re.match(r"(\d{4})\. ", label)
            if mentioned and mentioned.group(1) != number:
                wrong.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)}")
            target = DECISIONS / name
            if anchor and target.is_file() and anchor not in anchors(target):
                wrong.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)}")
    assert not wrong


def test_adr_mentions_exist(texts):
    numbers = set(records())
    missing = [
        f"{path.relative_to(REPO_ROOT)}: ADR {match.group(1)}"
        for path, text in texts.items()
        for match in ADR_MENTION.finditer(text)
        if match.group(1) not in numbers
    ]
    assert not missing
