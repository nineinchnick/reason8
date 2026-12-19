"""Whether a changed uv.lock still makes the same outputs: it only gained packages.

A step's record holds a fingerprint of ``uv.lock``, so adding a dependency would make every
table built with the earlier lock file out of date, though the tables would come out the
same. The lock file counts as the same when every package it locked is locked with the
same entries, the lock file's own fields are the same, and the project's own entry still
declares every dependency it declared: then nothing a step imports changed. The earlier
lock file is found in git by the fingerprint the record holds.

What this cannot notice: a package that changes what a step computes merely by being
installed, such as a plugin another package loads by itself.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib

from reason8.paths import REPO_ROOT
from reason8.workflow.steps import NotTheSame


def only_gained_packages(recorded: str | None, current: str) -> str:
    """Why the uv.lock whose fingerprint is `current` makes the same tables as the one
    `recorded` is the fingerprint of, which it finds among the lock files git holds: it
    only gained packages. Raises `NotTheSame` with what else changed."""
    if not recorded:
        raise NotTheSame("uv.lock: the record holds no fingerprint of it")
    commit, text = _earlier_lock(recorded)
    path = REPO_ROOT / "uv.lock"
    try:
        content = path.read_bytes()
    except OSError as error:
        raise NotTheSame(f"{path}: {error}") from error
    if _lock_fingerprint(content) != current:
        raise NotTheSame(f"{path} changed while it was read: plan again")
    try:
        before, now = tomllib.loads(text), tomllib.loads(content.decode())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise NotTheSame(f"uv.lock cannot be read: {error}") from error
    for key in sorted(before.keys() - {"package"} | now.keys() - {"package"}):
        if before.get(key) != now.get(key):
            raise NotTheSame(
                f"uv.lock: its {key} changed from {before.get(key)!r} to {now.get(key)!r}"
            )
    project = _project(before)
    if project and not _project(now):
        raise NotTheSame("uv.lock: the project's own entry was removed")
    _check_project(project, _project(now))
    earlier, later = _by_name(before), _by_name(now)
    for name in sorted(earlier):
        if name not in later:
            raise NotTheSame(f"uv.lock: {name} was removed")
        if earlier[name] != later[name]:
            versions = sorted(json.loads(entry).get("version", "") for entry in later[name])
            raise NotTheSame(f"uv.lock: {name} is locked otherwise, now as {', '.join(versions)}")
    added = sorted(later.keys() - earlier.keys())
    return (
        f"uv.lock only gained {', '.join(added) or 'no package'} since the record's, that "
        f"of commit {commit[:12]}, and locks every earlier package as it was"
    )


def _earlier_lock(recorded: str) -> tuple[str, str]:
    """The newest commit whose uv.lock has the fingerprint `recorded`, the rebuild's
    fingerprint of the lock file by its content, and that file's text."""
    try:
        commits = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "log", "--all", "--format=%H", "--", "uv.lock"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise NotTheSame(f"git cannot be run: {error}") from error
    if commits.returncode:
        raise NotTheSame(f"git cannot list the commits of uv.lock: {commits.stderr.strip()}")
    for commit in commits.stdout.split():
        shown = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{commit}:uv.lock"],
            capture_output=True,
            check=False,
        )
        if shown.returncode == 0 and _lock_fingerprint(shown.stdout) == recorded:
            return commit, shown.stdout.decode()
    raise NotTheSame("uv.lock: no commit holds the lock file the record was made with")


def _lock_fingerprint(content: bytes) -> str:
    """The rebuild's fingerprint of a uv.lock with `content` (`rebuild.decision_inputs`,
    `rebuild_cache.fingerprint`): its name below the repository and the hash of its
    content. It is computed here so that the plan writes no copy of an earlier lock."""
    named = json.dumps(["uv.lock", hashlib.sha256(content).hexdigest()])
    return hashlib.sha256(named.encode()).hexdigest()


def _check_project(before: dict, now: dict, at: str = "the project") -> None:
    """Refuses a change of the project's own entry other than an added dependency: every
    dependency it declared is declared as it was, with its extras and markers."""
    for key, value in before.items():
        if key not in now:
            raise NotTheSame(f"uv.lock: {at} no longer has {key}")
        match value:
            case dict():
                _check_project(value, now[key], f"{at}, {key}")
            case list():
                declared = {json.dumps(item, sort_keys=True) for item in now[key]}
                for item in value:
                    if json.dumps(item, sort_keys=True) not in declared:
                        raise NotTheSame(f"uv.lock: {at}, {key}: {item!r} was removed or changed")
            case _ if value != now[key]:
                raise NotTheSame(f"uv.lock: {at}, {key}: {value!r} is now {now[key]!r}")


def _project(lock: dict) -> dict:
    """The project's own entry, the package uv locks from the folder of the lock file."""
    for package in lock.get("package", []):
        if _is_project(package):
            return package
    return {}


def _is_project(package: dict) -> bool:
    source = package.get("source", {})
    return source.get("editable") == "." or source.get("virtual") == "."


def _by_name(lock: dict) -> dict[str, frozenset[str]]:
    """Each package's whole entries, but the project's own (`_check_project`). A package
    can be locked several times, for different platforms; its markers, files and hashes
    count too."""
    entries: dict[str, set[str]] = {}
    for package in lock.get("package", []):
        if _is_project(package):
            continue
        entries.setdefault(package["name"], set()).add(json.dumps(package, sort_keys=True))
    return {name: frozenset(found) for name, found in entries.items()}
