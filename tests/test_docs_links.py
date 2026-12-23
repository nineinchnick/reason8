"""Every relative link in the docs and the README points at a file and heading that exist."""

import re
from functools import cache
from pathlib import Path

import pytest

from reason8.paths import REPO_ROOT

FENCED_BLOCK = re.compile(r"^( *)(`{3,}|~{3,}).*?^\1\2[ ]*$", flags=re.MULTILINE | re.DOTALL)
CODE_SPAN = re.compile(r"`[^`]*`")
INLINE_LINK = re.compile(r"\]\(<?([^)\s>]+)")
LINK_DEFINITION = re.compile(r"^ *\[[^\]]+\]: +(\S+)", flags=re.MULTILINE)
HEADING = re.compile(r"^#+ +(.*)$", flags=re.MULTILINE)
URL_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*:")


def documents() -> list[Path]:
    return [
        REPO_ROOT / "README.md",
        REPO_ROOT / "AGENTS.md",
        *sorted((REPO_ROOT / "docs").rglob("*.md")),
    ]


def broken_links(document: Path) -> list[str]:
    text = CODE_SPAN.sub("", FENCED_BLOCK.sub("", document.read_text(encoding="utf-8")))
    broken = []
    for link in INLINE_LINK.findall(text) + LINK_DEFINITION.findall(text):
        if URL_SCHEME.match(link):
            continue
        name, _, anchor = link.partition("#")
        target = (document.parent / name).resolve() if name else document
        if not target.exists() or (
            anchor and target.suffix == ".md" and anchor not in anchors(target)
        ):
            broken.append(link)
    return broken


@cache
def anchors(document: Path) -> set[str]:
    """GitHub's anchors of a document's headings; a repeated heading gets a number."""
    text = FENCED_BLOCK.sub("", document.read_text(encoding="utf-8"))
    found: set[str] = set()
    for heading in HEADING.findall(text):
        label = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
        base = re.sub(r"[^\w\- ]", "", label).replace(" ", "-")
        anchor, repeat = base, 0
        while anchor in found:
            repeat += 1
            anchor = f"{base}-{repeat}"
        found.add(anchor)
    return found


def test_relative_links_exist():
    broken = [
        f"{document.relative_to(REPO_ROOT)}: {link}"
        for document in documents()
        for link in broken_links(document)
    ]
    assert broken == []


@pytest.mark.parametrize(
    ("link", "is_broken"),
    [
        ("other.md", False),
        ("other.md#the-units", False),
        ("other.md#the-units-1", False),
        ("#here", False),
        ("https://example.org/missing.md", False),
        ("missing.md", True),
        ("other.md#the-units-2", True),
        ("other.md#a-comment", True),
        ("#there", True),
    ],
)
def test_broken_links_are_found(tmp_path, link, is_broken):
    (tmp_path / "other.md").write_text(
        "# Other\n\n## The `units`\n\n```sh\n# a comment\n```\n\n## The units\n"
    )
    document = tmp_path / "document.md"
    document.write_text(f"# Here\n\n[a link]({link}), `[code](no.md)`\n\n```\n[code](no.md)\n```\n")
    assert broken_links(document) == ([link] if is_broken else [])
