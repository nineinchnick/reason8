"""Paths of the machine that made a file, which name its user and must not be published."""

from __future__ import annotations

import re
from pathlib import Path

LOCAL_PATH_PATTERN = re.compile(rb"/home/|/Users/|[A-Za-z]:\\+Users\\")


def check_no_local_paths(path: Path, data: bytes | None = None) -> None:
    """Raise ``ValueError`` if ``path`` contains a local filesystem path leak."""
    content = path.read_bytes() if data is None else data
    match = LOCAL_PATH_PATTERN.search(content)
    if match is None:
        return
    snippet = content[match.start() : match.start() + 80].decode("latin-1", errors="replace")
    raise ValueError(f"{path}: contains local filesystem path {snippet!r}")
