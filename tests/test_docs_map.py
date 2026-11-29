"""The map of the docs links every document under docs/."""

import re

from reason8.paths import REPO_ROOT

DOCS = REPO_ROOT / "docs"


def test_every_doc_is_in_the_map():
    text = (DOCS / "README.md").read_text(encoding="utf-8")
    linked = {(DOCS / target).resolve() for target in re.findall(r"\]\(([^)#\s]+)", text)}
    documents = {path.resolve() for path in DOCS.rglob("*.md")} - {(DOCS / "README.md").resolve()}
    documents -= {(DOCS / "decisions" / "template.md").resolve()}
    missing = sorted(str(path.relative_to(DOCS)) for path in documents - linked)
    assert not missing
