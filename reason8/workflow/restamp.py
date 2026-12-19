"""Renew the records of the rebuild's steps after uv.lock only gained packages.

Usage::

    uv run reason8 workflow restamp --suffix=-v6 --dry-run
    uv run reason8 workflow restamp --suffix=-v6

A step's record holds a fingerprint of ``uv.lock``, so adding a dependency makes the rebuild
refuse hours of tables that would come out the same. Restamp renews a record whose only
changed input is ``uv.lock``, when the lock file only gained packages: every package it
locked is locked with the same entries, and the project's own entry still declares every
dependency it declared. It finds the earlier lock file in git by the fingerprint the
record holds. A step whose only changed input is the record of the step before it, which
restamp renewed, is renewed too. Anything else is refused with its reason: a change of
code, games, state or settings is a rebuild. Restamp writes records only, never a table's
files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import tomllib
from pathlib import Path

import polars as pl

from reason8.context import rebuild
from reason8.context.rebuild_cache import MARKER, fingerprint, read_record, write_record
from reason8.paths import REPO_ROOT, data_dir
from reason8.workflow import plan, records, steps
from reason8.workflow import run as building
from reason8.workflow.rebuild_steps import POLICY_STEPS
from reason8.workflow.steps import Step


class Refused(Exception):
    """A step whose record restamp does not renew, with the reason."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    rebuild.add_arguments(parser)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="say what would be renewed and write nothing",
    )


def run(args: argparse.Namespace) -> int:
    area = data_dir() / building.DOIT_AREA
    area.mkdir(parents=True, exist_ok=True)
    with building.only_run(area / "lock") as held:
        if not held:
            print(f"refused: a workflow run, or a step one started, still runs on {data_dir()}")
            return 1
        try:
            restamp(args)
        except Refused as refusal:
            print(f"refused: {refusal}", flush=True)
            return 1
    return 0


def restamp(args: argparse.Namespace) -> None:
    """Renews the records of the steps in order, and raises `Refused` at the first step
    whose record it cannot renew; the steps before it stay renewed."""
    try:
        sample = pl.read_parquet(args.sample)
    except (OSError, pl.exceptions.PolarsError) as error:
        raise Refused(f"the sample of games cannot be read: {error}") from error
    by_name = {step.name: step for step in plan.chain(args, sample) if step.tracked}
    # for each step renewed by this run, what its record's `previous` holds once renewed
    renewed: dict[str, list[str]] = {}
    for name, step in by_name.items():
        if not _in_run(step, args):
            continue
        title, record_path = step.title, _record_path(step)
        if not step.keeps_record and not record_path.is_file():
            print(f"{title}: no record yet, which the plan builds", flush=True)
            continue
        record = _completed_record(step)
        try:
            fresh = steps.fingerprints_of(step)
        except (OSError, pl.exceptions.PolarsError) as error:
            raise Refused(f"{title}: an input cannot be read: {error}") from error
        changed = {
            input_name
            for input_name in fresh.keys() | record["inputs"].keys()
            if fresh.get(input_name) != record["inputs"].get(input_name)
        }
        if args.dry_run:
            # a run that writes renews the records before it, which this one does not
            changed |= {held for held, before in step.upstream.items() if before in renewed}
        changed = sorted(changed)
        if not changed:
            print(f"{title}: its record matches, nothing to renew", flush=True)
            continue
        print(f"{title}: changed inputs ({', '.join(changed)})", flush=True)
        for input_name in changed:
            if input_name == "dependencies":
                _check_dependencies(record["inputs"].get(input_name), fresh[input_name])
            elif _renewed_upstream(step, input_name, record, by_name, renewed):
                before = by_name[step.upstream[input_name]]
                print(
                    f"  {input_name}: the {before.title}'s record, renewed "
                    "for uv.lock alone, of the same files",
                    flush=True,
                )
            else:
                raise Refused(
                    f"{title}: changed inputs ({input_name}); only a uv.lock that gained "
                    "packages is renewed, and this is a rebuild"
                )
        previous = [*record.get("previous", []), fingerprint([record_path], contents=True)]
        if args.dry_run:
            print(f"  would renew {record_path}", flush=True)
        else:
            _renew(record_path, fresh, record, previous)
            print(f"  renewed {record_path}", flush=True)
        renewed[name] = previous


def _in_run(step: Step, args: argparse.Namespace) -> bool:
    """Whether the run the options `args` give builds `step`: every step whose record the
    workflow writes, and the rebuild's steps that ``--only`` keeps."""
    return not step.keeps_record or args.only != "policy" or step.name in POLICY_STEPS


def _record_path(step: Step) -> Path:
    return step.output / (MARKER if step.keeps_record else steps.RECORD)


def _output_files(step: Step) -> str:
    if step.keeps_record:
        return records.output_files(step.output)
    return steps.output_files(step.output)


def _completed_record(step: Step) -> dict:
    output = step.output
    if step.building_in is not None and step.building_in.exists():
        raise Refused(f"{output}: a build of it is unfinished in {step.building_in}")
    path = _record_path(step)
    try:
        record = read_record(path)
    except (OSError, ValueError) as error:
        raise Refused(f"{path}: {error}") from error
    if "files" not in record or not isinstance(record.get("inputs"), dict):
        raise Refused(f"{path}: the record says its step is not complete")
    previous = record.get("previous", [])
    if not isinstance(previous, list) or not all(isinstance(item, str) for item in previous):
        raise Refused(f"{path}: its previous records are not a list of fingerprints")
    try:
        files = _output_files(step)
    except OSError as error:
        raise Refused(f"{output}: its files cannot be read: {error}") from error
    # the same fingerprint of the files as the step's own, so that it matches exactly
    if record["files"] != files:
        raise Refused(f"{output}: its files changed since its record was written")
    return record


def _renewed_upstream(
    step: Step, name: str, record: dict, by_name: dict[str, Step], renewed: dict[str, list[str]]
) -> bool:
    """Whether the changed input `name` is the record of the step before, renewed by
    restamp now or in an earlier run, and this step's record holds what that record was.
    A dry run takes what the record before would hold once renewed."""
    before = step.upstream.get(name)
    if before is None:
        return False
    if before in renewed:
        previous = renewed[before]
    else:
        previous = _completed_record(by_name[before]).get("previous", [])
    return record["inputs"].get(name) in previous


def _renew(path: Path, inputs: dict[str, str], record: dict, previous: list[str]) -> None:
    """Writes the record with the new fingerprints and the same files, keeping under
    ``previous`` what the records it replaces were, as the next step's record fingerprints
    them."""
    try:
        write_record(path, {"inputs": inputs, "files": record["files"], "previous": previous})
    except OSError as error:
        raise Refused(f"{path}: the record cannot be written: {error}") from error


def _check_dependencies(recorded: str | None, current: str) -> None:
    """Refuses a uv.lock that did more than gain packages since the one `recorded` is the
    fingerprint of, which it finds among the lock files git holds. The lock file read is
    the one `current`, the fingerprint the renewed record would hold, is of."""
    if not recorded:
        raise Refused("uv.lock: the record holds no fingerprint of it")
    commit, text = _earlier_lock(recorded)
    path = REPO_ROOT / "uv.lock"
    try:
        content = path.read_bytes()
    except OSError as error:
        raise Refused(f"{path}: {error}") from error
    if _lock_fingerprint(content) != current:
        raise Refused(f"{path} changed while restamp read it: run it again")
    try:
        before, now = tomllib.loads(text), tomllib.loads(content.decode())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise Refused(f"uv.lock cannot be read: {error}") from error
    for key in sorted(before.keys() - {"package"} | now.keys() - {"package"}):
        if before.get(key) != now.get(key):
            raise Refused(
                f"uv.lock: its {key} changed from {before.get(key)!r} to {now.get(key)!r}"
            )
    project = _project(before)
    if project and not _project(now):
        raise Refused("uv.lock: the project's own entry was removed")
    _check_project(project, _project(now))
    earlier, later = _by_name(before), _by_name(now)
    for name in sorted(earlier):
        if name not in later:
            raise Refused(f"uv.lock: {name} was removed")
        if earlier[name] != later[name]:
            versions = sorted(json.loads(entry).get("version", "") for entry in later[name])
            raise Refused(f"uv.lock: {name} is locked otherwise, now as {', '.join(versions)}")
    added = sorted(later.keys() - earlier.keys())
    print(
        f"  dependencies: the record's uv.lock is that of {commit[:12]}; this one adds "
        f"{', '.join(added) or 'no package'} and locks every earlier package as it was",
        flush=True,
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
        raise Refused(f"git cannot be run: {error}") from error
    if commits.returncode:
        raise Refused(f"git cannot list the commits of uv.lock: {commits.stderr.strip()}")
    for commit in commits.stdout.split():
        shown = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{commit}:uv.lock"],
            capture_output=True,
            check=False,
        )
        if shown.returncode == 0 and _lock_fingerprint(shown.stdout) == recorded:
            return commit, shown.stdout.decode()
    raise Refused("uv.lock: no commit holds the lock file the record was made with")


def _lock_fingerprint(content: bytes) -> str:
    """The rebuild's fingerprint of a uv.lock with `content` (`rebuild.decision_inputs`):
    its name below the repository and the hash of its content, computed on a copy."""
    with tempfile.TemporaryDirectory() as folder:
        lock = Path(folder) / "uv.lock"
        lock.write_bytes(content)
        return fingerprint([lock], contents=True, base=Path(folder))


def _check_project(before: dict, now: dict, at: str = "the project") -> None:
    """Refuses a change of the project's own entry other than an added dependency: every
    dependency it declared is declared as it was, with its extras and markers."""
    for key, value in before.items():
        if key not in now:
            raise Refused(f"uv.lock: {at} no longer has {key}")
        match value:
            case dict():
                _check_project(value, now[key], f"{at}, {key}")
            case list():
                declared = {json.dumps(item, sort_keys=True) for item in now[key]}
                for item in value:
                    if json.dumps(item, sort_keys=True) not in declared:
                        raise Refused(f"uv.lock: {at}, {key}: {item!r} was removed or changed")
            case _ if value != now[key]:
                raise Refused(f"uv.lock: {at}, {key}: {value!r} is now {now[key]!r}")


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
