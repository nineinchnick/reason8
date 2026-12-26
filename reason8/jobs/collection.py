"""Bring a finished job's outputs back to Fractal's data folder.

A job declares what comes back: each declaration names a ``source`` on the host (relative to
the host's data folder, or absolute), a ``target`` folder under Fractal's data folder, and
optionally ``files``, a list of the paths to bring (relative to the source, one a line) that
the job writes among its results (``--result``), so only its own outputs come back from a
folder that holds others too. A file source lands in the target folder under its own name; a
folder's files keep their paths below it.

After the job is done, one collector per host (a thread of the dispatcher, or ``reason8 jobs
collect``) copies its files with rsync, one job at a time and never two copies of one host at
once:

1. the host lists the files with their sizes and times (its helper's ``inventory``);
2. a file Fractal already has with the same size and time is skipped; one with another size,
   or the same size and other content, is a conflict, and the job is not collected until
   someone looks: nothing on Fractal is overwritten or deleted;
3. no copy starts when it would take a disk Fractal watches below its floor;
4. rsync copies the rest, each file to a temporary name renamed when complete, and checks
   each file's checksum; ``--ignore-existing`` keeps a file that appeared meanwhile;
5. every file's size and time on Fractal are compared with the host's list;
6. with ``remove_source``, the host's copies are removed, only those still as they were.

A pause of the host stops its copy within a second (rsync is killed, by the collector or by
``jobs pause`` itself); the part of a file copied so far is kept in ``<queue>/collect/`` and
the copy continues from there once the host is resumed. The same happens when the dispatcher
stops or dies. A host that does not answer, or a failed copy, leaves the job in place with its
collection waiting, retried later; ``jobs status`` shows what waits and why.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from reason8.jobs import transport
from reason8.jobs.hosts import Host
from reason8.jobs.queue import HostPause, Job, JobQueue
from reason8.jobs.transport import HelperError, Unreachable
from reason8.paths import data_dir

# a copy that failed for another reason than an unreachable host is tried again after this
RETRY_SECONDS = 600
# a host whose collection is held (Fractal's disk is low) is looked at again after this
HOLD_SECONDS = 300
STOP_POLL_SECONDS = 0.2
# rsync's exit codes for a connection that failed or dropped
RSYNC_CONNECTION_CODES = frozenset({10, 12, 30, 35, 255})
FINISHED_STATES = ("collected", "not needed")


@dataclass(frozen=True, kw_only=True)
class Declaration:
    source: str
    target: str
    files: str | None = None
    remove_source: bool = False

    def __post_init__(self) -> None:
        check_relative(self.target, "the target")
        if self.files is not None:
            check_relative(self.files, "the file list")

    @classmethod
    def from_dict(cls, values: dict) -> Declaration:
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)


def check_relative(path: str, what: str) -> None:
    parts = PurePosixPath(path).parts
    if not parts or path.startswith(("/", "~")) or ".." in parts:
        raise ValueError(f"{what} must be a relative path without '..': {path!r}")


def pending_collections(queue: JobQueue) -> list[Job]:
    jobs = queue.jobs("done")
    jobs.extend(job for job in queue.jobs("failed") if job.can_collect_after_failure)
    return [job for job in jobs if needs_collection(job)]


def needs_collection(job: Job) -> bool:
    """Whether the job declares outputs that are not on Fractal yet; a collection made for other
    declarations than the job's present ones does not count."""
    if not job.collect:
        return False
    collection = job.collection or {}
    if collection.get("declarations") != job.collect:
        return True
    return collection.get("state") not in FINISHED_STATES


def is_due(job: Job, now: float) -> bool:
    """Whether the dispatcher tries the job now: a conflict waits for someone to look, a failed
    copy for its retry time."""
    collection = job.collection or {}
    if collection.get("declarations") != job.collect:
        return True
    if collection.get("state") == "conflict":
        return False
    return collection.get("next_try", 0.0) <= now


class CollectionError(Exception):
    """This job's collection failed; it is tried again later."""


class Conflict(CollectionError):
    """Fractal holds other files under the names the job brings; someone has to look."""


class HostHeld(Exception):
    """Nothing more of this host is collected now: unreachable, stopped or Fractal's disk."""


class Collector:
    """Collects finished jobs of one host. ``should_stop`` ends a copy, as a pause does."""

    def __init__(
        self,
        queue: JobQueue,
        host: Host,
        hosts: dict[str, Host],
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        self.queue = queue
        self.host = host
        self.fractal = next((other for other in hosts.values() if other.is_local), None)
        self.data_root = data_dir()
        self.should_stop = should_stop
        self.held_until = 0.0
        self.directory = queue.root / "collect"

    def automatic_pass(self) -> None:
        """The dispatcher's pass: collect the host's due jobs, unless it is paused, did not
        answer the dispatcher's last probe, or another copy of it runs."""
        now = time.time()
        pending = self.pending_jobs()
        due = [job for job in pending if is_due(job, now)]
        held = self.hold_reason()
        if not due or held or now < self.held_until:
            if held or not due:
                self.write_status(held)
            return
        self.collect_jobs(due, overridden_pause=None, report=None, wait=False)

    def collect_now(self, jobs: list[Job], report: Callable[[str], None]) -> dict[str, int]:
        """Collect the given jobs now, also when the host is paused (a pause asked for after
        this started still stops it), conflicts and failures included. The dispatcher's
        collector of the host finishes the job it copies and then waits until this ends."""
        overridden_pause = self.pause_record()
        with self.queue.lock(f"collect-{self.host.name}-now"):
            return self.collect_jobs(jobs, overridden_pause, report, wait=True)

    def pending_jobs(self) -> list[Job]:
        return [job for job in pending_collections(self.queue) if job.host == self.host.name]

    def hold_reason(self) -> str | None:
        pause = self.host_pause()
        if pause.damage:
            return f"host counts as paused: {pause.damage}"
        if pause.paused:
            return "host paused: collected when resumed, or now with `jobs collect`"
        if self.host.is_local:
            return None
        status = self.queue.host_status(self.host.name)
        if status is None:
            return "host not probed yet"
        if not status.get("reachable"):
            return "host unreachable"
        return None

    def collect_jobs(
        self,
        jobs: list[Job],
        overridden_pause: dict | None,
        report: Callable[[str], None] | None,
        wait: bool,
    ) -> dict[str, int]:
        """Collect the jobs one by one, each under the host's copy lock: ``wait`` waits for it,
        otherwise the pass ends when it is taken or `collect_now` runs. Any pause ends the
        pass but ``overridden_pause``, the one in force when the collection was asked for."""
        outcomes = {"collected": 0, "not collected": 0}
        held = None
        for listed in jobs:
            if self.stop_requested(overridden_pause):
                held = self.stop_note()
                break
            if not wait and self.collecting_now():
                break
            with self.job_lock(wait, report, overridden_pause) as taken:
                if not taken or self.stop_requested(overridden_pause):
                    held = self.stop_note() if taken or wait else None
                    break
                state = "failed" if listed.can_collect_after_failure else "done"
                job = self.queue.read(state, listed.id)
                if listed.can_collect_after_failure and (
                    job is None or job.token != listed.token or not job.can_collect_after_failure
                ):
                    outcomes["not collected"] += 1
                    if report:
                        report(f"{self.host.name}: {listed.name}: failed attempt changed")
                    continue
                if job is None or not needs_collection(job):
                    outcomes["collected"] += 1
                    if report:
                        report(f"{self.host.name}: {listed.name}: collected meanwhile")
                    continue
                try:
                    outcome = self.collect_one(job, overridden_pause)
                except HostHeld as error:
                    held = str(error)
                    break
                except CollectionError as error:
                    outcomes["not collected"] += 1
                    if report:
                        report(f"{self.host.name}: {job.name}: not collected: {error}")
                    continue
            outcomes["collected"] += 1
            if report:
                report(f"{self.host.name}: {job.name}: {outcome}")
        if held and report:
            report(f"{self.host.name}: {held}")
        self.write_status(held)
        return outcomes

    def collecting_now(self) -> bool:
        with self.queue.try_lock(f"collect-{self.host.name}-now") as free:
            return not free

    @contextmanager
    def job_lock(
        self, wait: bool, report: Callable[[str], None] | None, overridden_pause: dict | None
    ):
        """The host's copy lock: yields whether it was taken. Waiting ends when the host is
        paused anew or the collector stops."""
        name = f"collect-{self.host.name}"
        with self.queue.try_lock(name) as taken:
            if taken or not wait:
                yield taken
                return
        if report:
            report(f"{self.host.name}: waiting for the dispatcher's copy of one job to end")
        while True:
            with self.queue.try_lock(name) as taken:
                if taken:
                    yield True
                    return
            if self.stop_requested(overridden_pause):
                yield False
                return
            time.sleep(0.5)

    def collect_one(self, job: Job, overridden_pause: dict | None) -> str:
        """Collect one job and record the outcome; raises what ends it."""
        self.write_status(None, copying=job)
        try:
            return self.collect_job(job, overridden_pause)
        except HostHeld as error:
            self.queue.log("collection held", job=job.id, host=self.host.name, reason=str(error))
            if str(error).startswith("disk low"):
                self.held_until = time.time() + HOLD_SECONDS
            raise
        except (
            CollectionError,
            HelperError,
            ValueError,
            OSError,
            subprocess.SubprocessError,
        ) as error:
            reason = str(error) or type(error).__name__
            self.record_failure(job, reason, isinstance(error, Conflict))
            raise CollectionError(reason) from error

    def collect_job(self, job: Job, overridden_pause: dict | None) -> str:
        declarations = [Declaration.from_dict(values) for values in job.collect]
        totals = {"files": 0, "bytes": 0, "copied_files": 0, "copied_bytes": 0, "removed": 0}
        if job.can_collect_after_failure and (
            len(declarations) != 1 or not declarations[0].files or declarations[0].remove_source
        ):
            raise CollectionError("collection after failure requires one list and keeps sources")
        needed = False
        for declaration in declarations:
            counts = self.collect_declaration(job, declaration, overridden_pause)
            if counts is None:
                continue
            needed = True
            for name, value in counts.items():
                totals[name] += value
        state = "collected" if needed else "not needed"
        self.record(job, state=state, note=None, **totals)
        self.queue.log(state, job=job.id, host=self.host.name, **totals)
        if not needed:
            return "not needed: it ran where its outputs belong"
        return (
            f"collected {totals['files']} files, {gigabytes(totals['bytes'])}"
            f" ({totals['copied_files']} copied, {gigabytes(totals['copied_bytes'])})"
            + (f", {totals['removed']} removed on the host" if totals["removed"] else "")
        )

    def collect_declaration(
        self, job: Job, declaration: Declaration, overridden_pause: dict | None
    ) -> dict[str, int] | None:
        """Copy one declaration's files; ``None`` when they are where they belong already."""
        source = self.source_path(declaration)
        target = self.data_root / declaration.target
        already_there = self.host.is_local and same_place(source, target)
        if already_there and not job.can_collect_after_failure:
            return None
        if self.host.is_local and not already_there and overlapping(source, target):
            raise CollectionError(f"{source} and {target} overlap: nothing is copied")
        try:
            listed = self.listed_files(job, declaration)
            if listed == []:
                return {"files": 0, "bytes": 0, "copied_files": 0, "copied_bytes": 0, "removed": 0}
            inventory = transport.call_helper(
                self.host,
                {"action": "inventory", "source": source, "files": listed},
                timeout=300,
            )
        except Unreachable as error:
            raise HostHeld(f"host unreachable: {error}") from error
        if inventory["missing"]:
            raise CollectionError(
                f"{len(inventory['missing'])} files missing on the host, e.g."
                f" {', '.join(inventory['missing'][:3])}"
            )
        files = [(relative, size, modified) for relative, size, modified in inventory["files"]]
        to_copy, to_compare = self.compare_with_fractal(files, target, declaration)
        same_content = self.same_content(
            job, inventory["base"], target, to_compare, declaration, overridden_pause
        )
        incoming = sum(size for _, size, _ in to_copy)
        self.record_size(job, incoming)
        self.check_disk(incoming)
        if to_copy:
            relatives = [relative for relative, _, _ in to_copy]
            self.copy(job, inventory["base"], target, relatives, overridden_pause)
        self.verify(files, target, same_content, declaration)
        removed = 0
        if declaration.remove_source:
            try:
                result = transport.call_helper(
                    self.host,
                    {"action": "remove_files", "base": inventory["base"], "files": files},
                )
            except Unreachable as error:
                raise HostHeld(f"host unreachable: {error}") from error
            removed = result["removed"]
        return {
            "files": len(files),
            "bytes": sum(size for _, size, _ in files),
            "copied_files": len(to_copy),
            "copied_bytes": incoming,
            "removed": removed,
        }

    def source_path(self, declaration: Declaration) -> str:
        if declaration.source.startswith(("/", "~")):
            return declaration.source
        base = self.host.data_path
        if base is None:
            raise CollectionError(
                f"{self.host.name} has no data folder for {declaration.source!r}: set"
                " data_directory or REASON8_DATA_DIR in hosts.toml"
            )
        return f"{base.rstrip('/')}/{declaration.source}"

    def listed_files(self, job: Job, declaration: Declaration) -> list[str] | None:
        if declaration.files is None:
            return None
        if job.can_collect_after_failure:
            # Failed jobs never copy their --result directories to Fractal.
            path = declaration.files
            result = transport.call_helper(
                self.host,
                {
                    "action": "attempt_file",
                    "directory": job.directory,
                    "attempt": job.attempt,
                    "file": path,
                },
            )
            text = result["text"]
        else:
            path = self.queue.root / "results" / job.id / declaration.files
            if not path.exists():
                raise CollectionError(f"no file list yet at {path}")
            text = path.read_text(encoding="utf-8")
        listed = [line.strip() for line in text.splitlines()]
        listed = [line for line in listed if line and not line.startswith("#")]
        for line in listed:
            try:
                check_relative(line, "a listed file")
            except ValueError as error:
                raise CollectionError(f"{path}: {error}") from error
        return listed

    def compare_with_fractal(
        self, files: list[tuple[str, int, float]], target: Path, declaration: Declaration
    ) -> tuple[list[tuple[str, int, float]], list[str]]:
        """What to copy, and the files Fractal has with the same size but another time, whose
        content decides whether they conflict."""
        to_copy = []
        to_compare = []
        conflicts = []
        for relative, size, modified in files:
            try:
                present = (target / relative).lstat()
            except FileNotFoundError:
                to_copy.append((relative, size, modified))
                continue
            if not (target / relative).is_file() or present.st_size != size:
                conflicts.append(relative)
            elif int(present.st_mtime) != int(modified):
                to_compare.append(relative)
        if conflicts:
            raise Conflict(conflict_message(declaration, conflicts))
        return to_copy, to_compare

    def same_content(
        self,
        job: Job,
        base: str,
        target: Path,
        to_compare: list[str],
        declaration: Declaration,
        overridden_pause: dict | None,
    ) -> set[str]:
        """The files of ``to_compare`` whose content equals Fractal's, by rsync's checksums;
        any other is a conflict."""
        if not to_compare:
            return set()
        list_path = self.directory / f"{self.host.name}.compare"
        list_path.write_text("".join(f"{relative}\n" for relative in to_compare), "utf-8")
        command = [
            "rsync",
            "-a",
            "-s",
            "--dry-run",
            "--checksum",
            "--itemize-changes",
            f"--files-from={list_path}",
            *transport.rsync_shell(self.host),
            transport.rsync_path(self.host, f"{base.rstrip('/')}/"),
            f"{target}/",
        ]
        code, output = self.run_rsync(command, job, overridden_pause, "comparing")
        if code in RSYNC_CONNECTION_CODES and not self.host.is_local:
            raise HostHeld(f"host unreachable: {output[-300:]}")
        if code != 0:
            raise CollectionError(f"comparing failed: {output[-500:]}")
        differing = [
            line.split(" ", 1)[1]
            for line in output.splitlines()
            if line.startswith(">f") and " " in line
        ]
        if differing:
            raise Conflict(conflict_message(declaration, differing))
        return set(to_compare)

    def check_disk(self, incoming: int) -> None:
        """Hold the host's collection when the copy would take any disk Fractal watches below
        its floor (the larger of ``disk_floor_gb`` and ``disk_stop_gb``): the target's, and on
        WSL the Windows drive, which holds the disk file the target's file system grows in."""
        if self.fractal is None:
            return
        for path in self.fractal.disk_paths:
            floor = max(
                self.fractal.disk_floor_gb.get(path, 0.0), self.fractal.disk_stop_gb.get(path, 0.0)
            )
            free_gb = shutil.disk_usage(Path(path).expanduser()).free / 1024**3
            after = free_gb - incoming / 1024**3
            if after < floor:
                raise HostHeld(
                    f"disk low: {path} has {free_gb:.1f} GB free, {gigabytes(incoming)} to copy"
                    f" would leave {after:.1f} GB, under the floor of {floor:g} GB"
                )

    def copy(
        self, job: Job, base: str, target: Path, relatives: list[str], overridden_pause: dict | None
    ) -> None:
        """rsync the files, stopped within a moment by a pause or a stopping dispatcher."""
        target.mkdir(parents=True, exist_ok=True)
        partial = self.directory / f"{self.host.name}-partial"
        list_path = self.directory / f"{self.host.name}.files"
        list_path.write_text("".join(f"{relative}\n" for relative in relatives), "utf-8")
        command = [
            "rsync",
            "-a",
            "-s",
            "--ignore-existing",
            f"--partial-dir={partial}",
            "--timeout=120",
            f"--files-from={list_path}",
        ]
        if self.host.collect_mb_per_second:
            command.append(f"--bwlimit={max(1, round(self.host.collect_mb_per_second * 1024))}")
        command += [
            *transport.rsync_shell(self.host),
            transport.rsync_path(self.host, f"{base.rstrip('/')}/"),
            f"{target}/",
        ]
        code, output = self.run_rsync(command, job, overridden_pause, "copying")
        if code == 0:
            return
        if code in RSYNC_CONNECTION_CODES and not self.host.is_local:
            raise HostHeld(f"host unreachable during the copy: {output[-500:]}")
        if code in (-signal.SIGTERM, -signal.SIGKILL, 20):
            raise HostHeld(f"copy stopped from outside: {output[-500:]}")
        raise CollectionError(f"rsync exited {code}: {output[-500:]}")

    def run_rsync(
        self, command: list[str], job: Job, overridden_pause: dict | None, what: str
    ) -> tuple[int, str]:
        """Run rsync in a session of its own, recorded so `jobs pause` and the next dispatcher
        can stop it; it is stopped when the host is paused anew or the collector
        stops. Its exit code and output, or `HostHeld` when it was stopped."""
        stop_copy(self.queue, self.host.name)  # one left by a dispatcher that died
        log_path = self.directory / f"{self.host.name}.rsync.log"
        with log_path.open("w", encoding="utf-8") as log, self.copy_record(job) as process_of:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            stopped = False
            try:
                process_of(process.pid)
                while process.poll() is None:
                    if self.stop_requested(overridden_pause):
                        stopped = True
                        break
                    time.sleep(STOP_POLL_SECONDS)
            finally:
                # also after an error here: once its record is gone nothing could stop it
                if process.poll() is None:
                    terminate_group(process.pid)
                    process.wait()
                elif process.returncode != 0:
                    group_ends(process.pid)
        if stopped or self.stop_requested(overridden_pause):
            self.queue.log(f"{what} stopped", job=job.id, host=self.host.name)
            raise HostHeld(self.stop_note())
        output = log_path.read_text(encoding="utf-8", errors="replace").strip()
        return process.returncode, output

    @contextmanager
    def copy_record(self, job: Job):
        """``<queue>/collect/<host>.copy.json`` names the running rsync, so `jobs pause` and a
        new dispatcher can stop it by its PID."""
        path = self.directory / f"{self.host.name}.copy.json"

        def record(pid: int) -> None:
            write_json(
                path,
                {"job": job.id, "pid": pid, "start_time": start_time(pid), "since": time.time()},
            )

        try:
            yield record
        finally:
            path.unlink(missing_ok=True)

    def verify(
        self,
        files: list[tuple[str, int, float]],
        target: Path,
        same_content: set[str],
        declaration: Declaration,
    ) -> None:
        """Every file is on Fractal with the host's size and time; a file of another size or
        time came from elsewhere while the copy ran."""
        differing = []
        for relative, size, modified in files:
            try:
                present = (target / relative).stat()
            except FileNotFoundError:
                raise CollectionError(f"{relative} is not on Fractal after the copy") from None
            if present.st_size != size:
                differing.append(relative)
            elif relative not in same_content and int(present.st_mtime) != int(modified):
                differing.append(relative)
        if differing:
            raise Conflict(conflict_message(declaration, differing))

    def stop_requested(self, overridden_pause: dict | None) -> bool:
        """The dispatcher stops, or the host is paused by another pause than the overridden one.

        The records are compared, not their times: a recorded time is rounded and the clock
        can be set back, so a new pause can look older than the collection it has to stop."""
        if self.should_stop():
            return True
        pause = self.host_pause()
        if pause.damage:
            return True  # a new pause may be what it no longer shows
        return pause.paused and pause.record is not None and pause.record != overridden_pause

    def stop_note(self) -> str:
        damage = self.host_pause().damage
        if damage:
            return f"stopped: host counts as paused: {damage}"
        return "stopped: host paused or dispatcher stopping"

    def pause_record(self) -> dict | None:
        pause = self.host_pause()
        return pause.record if pause.paused else None

    def host_pause(self) -> HostPause:
        return self.queue.host_pauses([self.host])[self.host.name]

    def record_size(self, job: Job, incoming: int) -> None:
        def change(collection: dict) -> None:
            collection["bytes_to_copy"] = incoming

        self.update(job, change)

    def record(self, job: Job, **values) -> None:
        def change(collection: dict) -> None:
            collection.update(values)
            collection["next_try"] = 0.0

        self.update(job, change)

    def record_failure(self, job: Job, reason: str, conflict: bool) -> None:
        def change(collection: dict) -> None:
            collection["state"] = "conflict" if conflict else "failed"
            collection["note"] = reason
            collection["tries"] = collection.get("tries", 0) + 1
            collection["next_try"] = time.time() + RETRY_SECONDS

        self.update(job, change)
        event = "collection conflict" if conflict else "collection failed"
        self.queue.log(event, job=job.id, host=self.host.name, reason=reason)

    def update(self, job: Job, change: Callable[[dict], None]) -> None:
        """Change the finished job's collection record for the declarations it started with."""
        state = "failed" if job.can_collect_after_failure else "done"
        with self.queue.lock(state):
            current = self.queue.read(state, job.id)
            if current is None or current.token != job.token:
                return
            collection = dict(current.collection or {})
            if collection.get("declarations") != job.collect:
                collection = {"declarations": job.collect, "state": "waiting", "tries": 0}
            change(collection)
            collection["updated"] = round(time.time(), 3)
            current.collection = collection
            self.queue.write(state, current)

    def write_status(self, held: str | None, copying: Job | None = None) -> None:
        status = {
            "host": self.host.name,
            "checked": round(time.time(), 3),
            "held": held,
            "copying": copying.name if copying else None,
        }
        write_json(self.directory / f"{self.host.name}.json", status)


def stop_copy(queue: JobQueue, host_name: str) -> bool:
    """Stop the host's running copy, by the PID its collector recorded; ``True`` when one ran.
    The PID's start time must match, so a reused PID is never signalled."""
    path = queue.root / "collect" / f"{host_name}.copy.json"
    try:
        record = read_json(path)
    except FileNotFoundError:
        return False
    if start_time(record["pid"]) != record["start_time"] or record["start_time"] is None:
        return False
    terminate_group(record["pid"])
    return True


def terminate_group(pid: int) -> None:
    """TERM rsync and its ssh (a session of their own), KILL what is left after a few seconds.

    rsync keeps the part of a file it copied when it gets TERM."""
    started = start_time(pid)
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    # another start time means the group ended and its PID was given to a new process
    if group_ends(pid) or start_time(pid) not in (started, None):
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def start_time(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return int(stat.rsplit(")", 1)[1].split()[19])


def group_ends(group: int, seconds: float = 5.0) -> bool:
    """Wait until no process of the group is left. rsync's receiver outlives the process that
    started it and only then saves the part of the file it copied."""
    deadline = time.monotonic() + seconds
    while group_is_alive(group):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def group_is_alive(group: int) -> bool:
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            stat = path.read_text()
        except OSError:
            continue  # it ended meanwhile
        state, _, process_group = stat.rsplit(")", 1)[1].split()[:3]
        if int(process_group) == group and state != "Z":
            return True
    return False


def same_place(source: str, target: Path) -> bool:
    """Whether a local source is the target itself, or a file already in it."""
    resolved = Path(source).expanduser().resolve()
    target = target.resolve()
    return resolved == target or (resolved.is_file() and resolved.parent == target)


def overlapping(source: str, target: Path) -> bool:
    """Whether a local source and the target contain one another without being the same."""
    resolved = Path(source).expanduser().resolve()
    target = target.resolve()
    return resolved.is_relative_to(target) or target.is_relative_to(resolved)


def conflict_message(declaration: Declaration, names: list[str]) -> str:
    return (
        f"{len(names)} files differ from Fractal's in {declaration.target}, e.g."
        f" {', '.join(names[:3])}; nothing was overwritten"
    )


def gigabytes(size: int) -> str:
    return f"{size / 1024**3:.2f} GB"


def write_json(path: Path, value: dict) -> None:
    # the dispatcher and `jobs collect` write a host's status at the same time
    part = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    part.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(part, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
