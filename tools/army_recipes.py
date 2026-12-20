"""Identify the code and SQL that produced saved army training examples."""

import hashlib
import inspect
from collections.abc import Callable, Iterable
from pathlib import Path


def recipe_sha256(arguments: Callable, files: Iterable[Path]) -> str:
    # Selected games, classes and extraction modes are verified separately.
    # Exclude only the argument parser, keeping the code that uses its values.
    lines = Path(inspect.getfile(arguments)).read_bytes().splitlines(keepends=True)
    parser, first = inspect.getsourcelines(arguments)
    del lines[first - 1 : first - 1 + len(parser)]
    digest = hashlib.sha256(b"".join(lines))
    for file in files:
        digest.update(file.read_bytes())
    return digest.hexdigest()
