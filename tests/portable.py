"""A check that a file we publish says nothing about the machine that wrote it."""

import getpass
import re
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
ANY_HOME_PATH = re.compile(rb"/home/|/Users/|[A-Za-z]:\\+Users\\")


def assert_no_local_paths(path: Path) -> None:
    content = path.read_bytes()
    found = ANY_HOME_PATH.search(content)
    assert found is None, f"{path}: {content[found.start() : found.start() + 100]!r}"
    for local in (str(Path.home()), str(REPOSITORY), getpass.getuser()):
        assert local.encode() not in content, f"{path}: holds {local!r}"
