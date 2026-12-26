"""Sync declared input files from Fractal to a host before launching a job.

Each declaration names a ``source`` on Fractal (relative to Fractal's data directory or
absolute), a canonical relative ``target`` under the host's data directory
(``data_directory`` or ``REASON8_DATA_DIR`` in ``hosts.toml``), and optionally a content
``digest`` for immutable verified targets. A directory source syncs its contents into
``target``; a file source lands at ``target``.

Symlinks in the source are materialized (``rsync -L``); broken links and symlink cycles are
rejected before transfer. Verified declarations (with ``digest``) are checked on Fractal,
synced into ``.reason8-stage/tmp/<key>`` with ``--delete``, verified on the receiving host,
and published atomically with a marker in ``.reason8-stage/markers/<key>.json`` so concurrent
jobs on the host can share them without overwriting live inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from reason8.jobs import remote, transport
from reason8.jobs.collection import (
    RSYNC_CONNECTION_CODES,
    STOP_POLL_SECONDS,
    check_relative,
    gigabytes,
    read_json,
    start_time,
    terminate_group,
    write_json,
)
from reason8.jobs.hosts import Host
from reason8.jobs.queue import Job, JobQueue
from reason8.jobs.transport import HelperError, Unreachable
from reason8.paths import data_dir

DISK_CHECK_INTERVAL_SECONDS = 30.0


class StageSourceMissing(Exception):
    """The declared local source cannot be staged to any host."""


class StageInterrupted(Exception):
    """Staging stopped because the host was paused, the job was cancelled, or disk dropped."""


class StageDiskLow(Exception):
    """The host lacks enough free disk above its floor for the staged transfer."""


@dataclass(frozen=True, kw_only=True)
class StageDeclaration:
    source: str
    target: str
    digest: str | None = None

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("the stage source must not be empty")
        if self.target.endswith("/"):
            raise ValueError(f"the stage target must not end with '/': {self.target!r}")
        check_relative(self.target, "the stage target")
        if PurePosixPath(self.target).as_posix() != self.target:
            raise ValueError(f"the stage target must be a canonical relative path: {self.target!r}")
        if PurePosixPath(self.target).parts[0] == remote.STAGE_META_DIR:
            raise ValueError(
                f"the stage target cannot use reserved folder {remote.STAGE_META_DIR!r}"
            )
        if self.digest is not None and (
            len(self.digest) != 64 or any(c not in "0123456789abcdef" for c in self.digest)
        ):
            raise ValueError(f"the stage digest must be 64 lowercase hex chars: {self.digest!r}")

    @classmethod
    def from_dict(cls, values: dict) -> StageDeclaration:
        return cls(
            source=values["source"],
            target=values["target"],
            digest=values.get("digest"),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        if data["digest"] is None:
            data.pop("digest")
        return data


def targets_overlap(first: str, second: str) -> bool:
    """Whether two canonical relative targets are equal or one contains the other."""
    a = PurePosixPath(first).parts
    b = PurePosixPath(second).parts
    length = min(len(a), len(b))
    return a[:length] == b[:length]


def check_no_overlapping_targets(declarations: list[StageDeclaration]) -> None:
    for index, first in enumerate(declarations):
        for second in declarations[index + 1 :]:
            if targets_overlap(first.target, second.target):
                raise ValueError(
                    f"overlapping stage targets in one job: {first.target!r} and {second.target!r}"
                )


def local_source_path(raw_source: str) -> Path:
    try:
        path = Path(raw_source).expanduser()
    except RuntimeError as error:
        raise StageSourceMissing(f"cannot resolve staged source {raw_source!r}: {error}") from error
    return path if path.is_absolute() else data_dir() / path


def local_stage_overlap(job: Job, host: Host) -> str | None:
    """Why a local host cannot stage ``job`` because a source and target overlap there."""
    if not host.is_local or not job.stage or host.data_path is None:
        return None
    root = Path(host.data_path).expanduser().resolve()
    declarations = [StageDeclaration.from_dict(values) for values in job.stage]
    resolved_sources: list[tuple[StageDeclaration, Path, Path]] = []
    resolved_targets: list[tuple[StageDeclaration, Path]] = []
    for declaration in declarations:
        try:
            source = local_source_path(declaration.source)
        except StageSourceMissing:
            continue
        if source.exists():
            resolved_sources.append((declaration, source, source.resolve()))
        resolved_targets.append((declaration, (root / declaration.target).resolve()))
    for src_decl, source, resolved_source in resolved_sources:
        for dst_decl, destination in resolved_targets:
            if resolved_source == destination:
                if src_decl is dst_decl:
                    continue
                return f"staged source {source} and target {destination} overlap on {host.name}"
            if resolved_source.is_relative_to(destination) or destination.is_relative_to(
                resolved_source
            ):
                return f"staged source {source} and target {destination} overlap on {host.name}"
    return None


def manifest_digest(source: Path) -> tuple[str, int]:
    """Deterministic SHA-256 manifest and total byte size of ``source``, following symlinks."""
    entries: list[list] = []
    total_bytes = 0
    try:
        resolved_top = source.stat()
    except OSError as error:
        raise StageSourceMissing(f"cannot read staged input {source}: {error}") from error
    if not source.is_dir():
        if not source.is_file():
            raise StageSourceMissing(f"staged input is neither a file nor a directory: {source}")
        entries.append([".", bool(resolved_top.st_mode & 0o111), _sha256_file(source)])
        return _hash_entries(entries), resolved_top.st_size
    ancestors = {(resolved_top.st_dev, resolved_top.st_ino)}
    total_bytes = _walk_manifest(source, source, ancestors, entries)
    entries.sort()
    return _hash_entries(entries), total_bytes


def _walk_manifest(
    root: Path, directory: Path, ancestors: set[tuple[int, int]], entries: list[list]
) -> int:
    total_bytes = 0
    try:
        children = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError as error:
        raise StageSourceMissing(f"cannot list staged input {directory}: {error}") from error
    for child in children:
        try:
            info = child.stat()
        except OSError as error:
            raise StageSourceMissing(
                f"unreadable or broken link in staged input {child}: {error}"
            ) from error
        if child.is_dir():
            identity = (info.st_dev, info.st_ino)
            if identity in ancestors:
                raise StageSourceMissing(f"symlink cycle in staged input: {child}")
            ancestors.add(identity)
            try:
                total_bytes += _walk_manifest(root, child, ancestors, entries)
            finally:
                ancestors.remove(identity)
        elif child.is_file():
            relative = child.relative_to(root).as_posix()
            entries.append([relative, bool(info.st_mode & 0o111), _sha256_file(child)])
            total_bytes += info.st_size
        else:
            raise StageSourceMissing(f"unsupported file type in staged input: {child}")
    return total_bytes


def _sha256_file(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise StageSourceMissing(f"cannot read staged input {path}: {error}") from error


def _hash_entries(entries: list[list]) -> str:
    return hashlib.sha256(json.dumps(entries).encode("utf-8")).hexdigest()


def source_size_bytes(source: Path) -> int:
    """Validate readability and sum byte size of ``source``, following symlinks."""
    try:
        top = source.stat()
    except OSError as error:
        raise StageSourceMissing(f"cannot read staged input {source}: {error}") from error
    if not source.is_dir():
        if not source.is_file():
            raise StageSourceMissing(f"staged input is neither a file nor a directory: {source}")
        return top.st_size
    return _walk_size(source, {(top.st_dev, top.st_ino)})


def _walk_size(directory: Path, ancestors: set[tuple[int, int]]) -> int:
    total = 0
    try:
        children = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError as error:
        raise StageSourceMissing(f"cannot list staged input {directory}: {error}") from error
    for child in children:
        try:
            info = child.stat()
        except OSError as error:
            raise StageSourceMissing(
                f"unreadable or broken link in staged input {child}: {error}"
            ) from error
        if child.is_dir():
            identity = (info.st_dev, info.st_ino)
            if identity in ancestors:
                raise StageSourceMissing(f"symlink cycle in staged input: {child}")
            ancestors.add(identity)
            try:
                total += _walk_size(child, ancestors)
            finally:
                ancestors.remove(identity)
        elif child.is_file():
            total += info.st_size
        else:
            raise StageSourceMissing(f"unsupported file type in staged input: {child}")
    return total


def stage_job(
    host: Host,
    job: Job,
    *,
    queue: JobQueue | None = None,
    probe: dict | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    timeout: float | None = None,
) -> bool:
    """Sync every declared input of ``job`` from Fractal to ``host``.

    Returns ``True`` when at least one transfer ran (as opposed to all already present).
    """
    declarations = [StageDeclaration.from_dict(values) for values in job.stage]
    try:
        check_no_overlapping_targets(declarations)
    except ValueError as error:
        raise StageSourceMissing(str(error)) from error
    transferred = False
    reserved_bytes = 0
    for declaration in declarations:
        bytes_copied = stage_one(
            host,
            declaration,
            job=job,
            queue=queue,
            probe=probe,
            reserved_bytes=reserved_bytes,
            should_stop=should_stop,
            timeout=timeout,
        )
        if bytes_copied > 0:
            transferred = True
            reserved_bytes += bytes_copied
    return transferred


def precheck_disk(host: Host, job: Job, probe: dict | None) -> str | None:
    """Refusal reason when ``job``'s total staged sources would exceed ``host``'s disk floor.

    Raises ``StageSourceMissing`` when a local source does not exist or is unreadable so
    callers can reject the job before preempting running work.
    """
    if not job.stage:
        return None
    check_space = probe is not None and bool(host.disk_paths)
    present_verified = {tuple(item) for item in (probe or {}).get("stage_present", [])}
    total = 0
    for values in job.stage:
        declaration = StageDeclaration.from_dict(values)
        source = resolve_source(declaration.source)
        if not check_space:
            continue
        if host.is_local and host.data_path is not None:
            candidate = Path(host.data_path).expanduser().resolve() / declaration.target
            if candidate.exists() and source.resolve() == candidate.resolve():
                continue
        if declaration.digest is not None and (
            (declaration.target, declaration.digest) in present_verified
            or _local_verified_present(host, declaration, source)
        ):
            continue
        total += source_size_bytes(source)
    if not check_space:
        return None
    try:
        check_disk_space(host, probe, total, job.name)
    except StageDiskLow as error:
        return str(error)
    return None


def _local_verified_present(host: Host, declaration: StageDeclaration, source: Path) -> bool:
    if not host.is_local or host.data_path is None:
        return False
    resolved_root = os.path.realpath(os.path.expanduser(host.data_path))
    try:
        destination = remote.resolve_contained(resolved_root, declaration.target)
    except ValueError:
        return False
    marker = os.path.join(
        resolved_root,
        remote.STAGE_META_DIR,
        "markers",
        f"{remote._target_key(declaration.target)}.json",
    )
    return remote._marker_matches(
        destination, marker, declaration.target, declaration.digest, source.is_dir()
    )


def stage_one(
    host: Host,
    declaration: StageDeclaration,
    *,
    job: Job | None = None,
    queue: JobQueue | None = None,
    probe: dict | None = None,
    reserved_bytes: int = 0,
    should_stop: Callable[[], bool] = lambda: False,
    timeout: float | None = None,
) -> int:
    """Sync one file or directory from Fractal to ``host``; returns bytes copied (0 if skipped)."""
    if should_stop():
        raise StageInterrupted("staging stopped before transfer")
    source = resolve_source(declaration.source)
    is_dir = source.is_dir()
    if declaration.digest is not None:
        actual_digest, incoming_bytes = manifest_digest(source)
        if actual_digest != declaration.digest:
            raise StageSourceMissing(
                f"staged input {source} changed since submission"
                f" (expected {declaration.digest[:12]}, got {actual_digest[:12]})"
            )
    else:
        incoming_bytes = source_size_bytes(source)

    base = host.data_path
    if base is None:
        raise HelperError(
            f"{host.name} has no data folder for {declaration.target!r}: set"
            " data_directory or REASON8_DATA_DIR in hosts.toml"
        )

    if host.is_local:
        try:
            resolved_root = os.path.realpath(os.path.expanduser(base))
            contained = remote.resolve_contained(resolved_root, declaration.target)
        except (OSError, ValueError) as error:
            raise HelperError(
                f"{host.name}: preparing stage target {declaration.target!r}: {error}"
            ) from error
        if os.path.exists(contained) and source.resolve() == Path(contained).resolve():
            return 0

    request = {
        "action": "prepare_stage",
        "root": base,
        "target": declaration.target,
        "is_dir": is_dir,
        "digest": declaration.digest,
    }
    prepared = _call_prepare(host, request)
    if prepared["status"] == "present":
        return 0

    check_disk_space(host, probe, incoming_bytes, declaration.target, reserved_bytes=reserved_bytes)

    destination = prepared["temp_path"] or prepared["path"]
    source_argument = f"{source}/" if is_dir else str(source)
    target_argument = f"{destination.rstrip('/')}/" if is_dir else destination
    command = [
        "rsync",
        "-a",
        "-L",
        "-s",
        "--checksum",
        "--timeout=120",
        f"--partial-dir={prepared['partial_dir']}",
    ]
    if is_dir and prepared["temp_path"] is not None:
        command.append("--delete")
    command.extend(
        [
            *transport.rsync_shell(host),
            source_argument,
            transport.rsync_path(host, target_argument),
        ]
    )
    run_rsync(
        command,
        host,
        declaration.target,
        job=job,
        queue=queue,
        should_stop=should_stop,
        timeout=timeout,
    )
    if prepared["temp_path"] is not None:
        publish_request = {
            "action": "publish_stage",
            "root": base,
            "target": declaration.target,
            "is_dir": is_dir,
            "digest": declaration.digest,
        }
        _call_publish(host, publish_request)
    return max(incoming_bytes, 1)


def _call_prepare(host: Host, request: dict) -> dict:
    if host.is_local:
        try:
            return remote.prepare_stage(request)
        except (OSError, ValueError) as error:
            raise HelperError(
                f"{host.name}: preparing stage target {request['target']!r}: {error}"
            ) from error
    return transport.call_helper(host, request)


def _call_publish(host: Host, request: dict) -> dict:
    if host.is_local:
        try:
            return remote.publish_stage(request)
        except (OSError, ValueError) as error:
            raise HelperError(
                f"{host.name}: publishing stage target {request['target']!r}: {error}"
            ) from error
    return transport.call_helper(host, request, timeout=300)


def resolve_source(raw_source: str) -> Path:
    source = local_source_path(raw_source)
    if not source.exists():
        raise StageSourceMissing(f"no staged input at {source}")
    if not (source.is_dir() or source.is_file()):
        raise StageSourceMissing(f"staged input is neither a file nor a directory: {source}")
    return source


def check_disk_space(
    host: Host,
    probe: dict | None,
    incoming_bytes: int,
    label: str,
    *,
    reserved_bytes: int = 0,
) -> None:
    """Refuse to start a transfer that would take any watched disk on ``host`` below its floor."""
    if probe is None or not host.disk_paths:
        return
    disk = probe.get("disk") or {}
    total_incoming = incoming_bytes + reserved_bytes
    for path in host.disk_paths:
        floor = max(host.disk_floor_gb.get(path, 0.0), host.disk_stop_gb.get(path, 0.0))
        state = disk.get(path)
        if state is None or "error" in state:
            reason = (state or {}).get("error", "no answer")
            raise StageDiskLow(f"{host.name}: disk not checked for {path}: {reason}")
        free_gb = state["free_gb"]
        after = free_gb - total_incoming / 1024**3
        if after < floor:
            raise StageDiskLow(
                f"{host.name}: disk low for staging {label}: {path} has {free_gb:.1f} GB free,"
                f" {gigabytes(total_incoming)} to stage would leave {after:.1f} GB,"
                f" under floor {floor:g} GB"
            )


def _disk_below_stop_floor(host: Host) -> str | None:
    if not host.disk_stop_gb and not host.keep_awake:
        return None
    paths = sorted(host.disk_stop_gb)
    request = {"action": "disk_free", "disk_paths": paths}
    if host.keep_awake:
        request["keep_awake_directory"] = f"{host.work_directory}/keep-awake"
    try:
        if host.is_local:
            disk = remote.check_disks(request)["disk"]
        else:
            disk = transport.call_helper(host, request, timeout=15)["disk"]
    except Unreachable, HelperError, OSError:
        return None
    for path, floor in sorted(host.disk_stop_gb.items()):
        free = disk.get(path, {}).get("free_gb")
        if free is not None and free < floor:
            return f"disk low: {path} {free:g} GB < {floor:g} GB, the stop floor"
    return None


def run_rsync(
    command: list[str],
    host: Host,
    label: str,
    *,
    job: Job | None,
    queue: JobQueue | None,
    should_stop: Callable[[], bool],
    timeout: float | None,
) -> None:
    if queue is not None:
        stop_stage(queue, host.name)
    deadline = None if timeout is None else time.monotonic() + timeout
    next_disk_check = time.monotonic() + DISK_CHECK_INTERVAL_SECONDS
    disk_stopped: str | None = None
    with tempfile.TemporaryFile() as log, _stage_record(queue, host.name, job) as record_pid:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            raise HelperError(f"{host.name}: starting rsync for {label}: {error}") from error
        stopped = False
        timed_out = False
        try:
            record_pid(process.pid)
            while process.poll() is None:
                if should_stop():
                    stopped = True
                    break
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    timed_out = True
                    break
                if (host.disk_stop_gb or host.keep_awake) and now >= next_disk_check:
                    next_disk_check = now + DISK_CHECK_INTERVAL_SECONDS
                    disk_stopped = _disk_below_stop_floor(host)
                    if disk_stopped is not None:
                        break
                time.sleep(STOP_POLL_SECONDS)
        finally:
            if process.poll() is None:
                terminate_group(process.pid)
                process.wait()
        if disk_stopped is not None:
            raise StageDiskLow(disk_stopped)
        if stopped or should_stop():
            raise StageInterrupted("staging stopped")
        if timed_out:
            raise HelperError(f"{host.name}: staging {label} took over {timeout:g} s")
        if process.returncode == 0:
            return
        log.seek(0)
        output = log.read().decode("utf-8", errors="replace").strip()
        if process.returncode in RSYNC_CONNECTION_CODES and not host.is_local:
            raise Unreachable(f"{host.name}: staging {label} lost connection: {output[-500:]}")
        raise HelperError(
            f"{host.name}: staging {label} failed (rsync exit {process.returncode}):"
            f" {output[-500:]}"
        )


@contextmanager
def _stage_record(queue: JobQueue | None, host_name: str, job: Job | None):
    if queue is None:
        yield lambda _pid: None
        return
    path = queue.root / "stage" / f"{host_name}.stage.json"

    def record(pid: int) -> None:
        write_json(
            path,
            {
                "job": job.id if job is not None else None,
                "pid": pid,
                "start_time": start_time(pid),
                "since": time.time(),
            },
        )

    try:
        yield record
    finally:
        path.unlink(missing_ok=True)


def stop_stage(queue: JobQueue, host_name: str) -> bool:
    """Stop an in-flight staging rsync for ``host_name`` by its recorded PID."""
    path = queue.root / "stage" / f"{host_name}.stage.json"
    try:
        record = read_json(path)
    except FileNotFoundError:
        return False
    pid = record["pid"]
    recorded_start = record["start_time"]
    if recorded_start is None or start_time(pid) != recorded_start:
        path.unlink(missing_ok=True)
        return False
    terminate_group(pid)
    path.unlink(missing_ok=True)
    return True
