"""Identify the code that runs a candidate stage."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from uuid import uuid4

from reason8.paths import REPO_ROOT

_INVOCATION = uuid4().hex
# Git expands this in the exact commit archive shipped by the dispatcher.
_ARCHIVED_COMMIT = "$Format:%H$"
_PLANNED_IDENTITY: ContextVar[Callable[[], str] | None] = ContextVar(
    "planned_checkout_identity", default=None
)


@contextmanager
def snapshot_for_plan() -> Iterator[None]:
    """Share one checkout scan while considering the stages of a plan."""
    token = _PLANNED_IDENTITY.set(cache(identity))
    try:
        yield
    finally:
        _PLANNED_IDENTITY.reset(token)


def input_identity() -> str:
    planned = _PLANNED_IDENTITY.get()
    return identity() if planned is None else planned()


def identity(root: Path = REPO_ROOT) -> str:
    """Only clean checkouts of the same commit share a reusable code identity."""
    if not (root / ".git").exists():
        if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", _ARCHIVED_COMMIT):
            return f"git:{_ARCHIVED_COMMIT}"
        raise FileNotFoundError(f"{root}: expected a Git checkout or a pinned Git archive")
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if not status:
        return f"git:{commit}"
    # The invocation separates dirty runs. The diff and file contents still
    # detect edits during this run, even when the status listing stays the same.
    changes = hashlib.sha256(status)
    changes.update(_git(root, "diff", "--binary", "--no-ext-diff", "--no-textconv", "HEAD"))
    paths = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    for name in paths.split(b"\0"):
        if not name:
            continue
        path = root / os.fsdecode(name)
        if path.is_symlink():
            changes.update(hashlib.sha256(os.fsencode(path.readlink())).digest())
            continue
        if not path.is_file():
            continue
        with path.open("rb") as source:
            changes.update(hashlib.file_digest(source, "sha256").digest())
    return f"git:{commit}:dirty:{_INVOCATION}:{changes.hexdigest()}"


def _git(root: Path, *args: str) -> bytes:
    completed = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args], capture_output=True, check=True
    )
    return completed.stdout
