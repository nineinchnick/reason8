"""The job queue: one JSON file per job in ``queued/``, ``running/``, ``done/`` or ``failed/``.

A job moves between the folders by `os.rename`, which is atomic, so two hosts never claim the
same job and a job is never in two folders. ``events.jsonl`` logs every move, one JSON line
each. ``host-state.json`` keeps which hosts are paused, so a pause survives reboots and
dispatcher restarts. Locks are `fcntl.flock` files in ``locks/``: one per host, held while a
job of that host is started, stopped or changes state, and one held by the dispatcher for as
long as it runs.
"""

from __future__ import annotations

import fcntl
import getpass
import json
import os
import re
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from reason8.paths import data_dir, is_present

STATES = ("queued", "running", "done", "failed")
# lowest first; a host starts the highest first, and may stop running filler jobs to make
# room for a job above them
PRIORITIES = ("filler", "normal", "urgent")
DEFAULT_PRIORITY = "normal"
HOST_STATE_FILE = "host-state.json"
HOSTS_FILE = "hosts.toml"


def default_root() -> Path:
    return data_dir() / "jobs"


class DamagedHostState(ValueError):
    """``host-state.json`` does not say whether a host is paused."""


def read_host_state(path: Path) -> dict:
    """The pause records by host, each still to be checked by `pause_record`, so that a damaged
    record of one host holds up no other."""
    try:
        if not is_present(path):
            return {}
        state = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise DamagedHostState(f"{path}: {error}") from error
    if not isinstance(state, dict):
        raise DamagedHostState(f"{path} holds no records by host")
    return state


def pause_record(state: dict, host_name: str) -> dict | None:
    """The host's record; ``None`` when nobody has paused or resumed it yet."""
    if host_name not in state:
        return None
    record = state[host_name]
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("paused"), bool)
        or not is_time(record.get("since"))
    ):
        raise DamagedHostState(f"not a pause record of {host_name}: {record!r}")
    return record


def is_time(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        time.localtime(value)
    except OverflowError, ValueError, OSError:
        return False
    return value >= 0


@dataclass(frozen=True, kw_only=True)
class HostPause:
    """Whether a host is paused, as the queue acts on it."""

    paused: bool
    record: dict | None = None
    # why the record cannot be used; the host then counts as paused
    damage: str | None = None


@dataclass(kw_only=True)
class Job:
    id: str
    name: str
    command: str
    threads: int = 1
    memory_gb: float = 1.0
    gpu: bool = False
    engines: int = 0
    hosts: list[str] = field(default_factory=list)
    commit: str | None = None
    # Directories protected against sample replacement. Older records have unknown reads.
    reads: list[str] | None = field(default_factory=list)
    # inputs synced from Fractal to the host before launch (`reason8.jobs.stage`)
    stage: list[dict] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    # what the dispatcher brings back to Fractal once the job is done (`reason8.jobs.collection`)
    collect: list[dict] = field(default_factory=list)
    collect_on_failure: bool = False
    max_attempts: int = 3
    batch: str | None = None
    priority: str = DEFAULT_PRIORITY
    submitted: float = 0.0
    # how often it was launched, and how often it failed; a pause is not a failure
    attempt: int = 0
    failures: int = 0
    host: str | None = None
    # the attempt's folder on the host, absolute
    directory: str | None = None
    launched: float | None = None
    pid: int | None = None
    exit_code: int | None = None
    cancel_requested: bool = False
    finished: float | None = None
    reason: str | None = None
    history: list[dict] = field(default_factory=list)
    # how far collecting ``collect`` got: its state, tries, sizes and the reason it waits
    collection: dict | None = None

    @property
    def cancelled(self) -> bool:
        return self.cancel_requested or self.reason == "cancelled"

    @property
    def can_collect_after_failure(self) -> bool:
        return (
            self.collect_on_failure
            and not self.cancelled
            and self.exit_code not in (None, 0)
            and self.directory is not None
            and self.host is not None
        )

    @property
    def rank(self) -> int:
        """The priority's place in `PRIORITIES`; an unknown level counts as the default."""
        if self.priority in PRIORITIES:
            return PRIORITIES.index(self.priority)
        return PRIORITIES.index(DEFAULT_PRIORITY)

    @property
    def token(self) -> str:
        return f"{self.id}.{self.attempt}"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Job:
        values = json.loads(text)
        values.setdefault("reads", None)
        known = {item.name for item in fields(cls)}
        return cls(**{name: value for name, value in values.items() if name in known})


class JobQueue:
    def __init__(self, root: Path) -> None:
        self.root = root
        for state in STATES:
            (root / state).mkdir(parents=True, exist_ok=True)
        (root / "locks").mkdir(exist_ok=True)
        (root / "hosts").mkdir(exist_ok=True)
        (root / "results").mkdir(exist_ok=True)
        (root / "collect").mkdir(exist_ok=True)
        (root / "stage").mkdir(exist_ok=True)
        (root / "cancel").mkdir(exist_ok=True)
        self.events = root / "events.jsonl"
        self.host_state = root / HOST_STATE_FILE

    def add(self, jobs: Iterable[Job]) -> list[Job]:
        added = []
        for job in jobs:
            self.write("queued", job)
            self.log("added", job=job.id, name=job.name)
            added.append(job)
        return added

    def jobs(self, state: str) -> list[Job]:
        """The jobs in a folder, oldest first (ids start with the time they were added)."""
        found = []
        for path in sorted((self.root / state).glob("*.json")):
            try:
                found.append(Job.from_json(path.read_text(encoding="utf-8")))
            except FileNotFoundError:
                continue  # moved on between the listing and the read
        return found

    def update_queued(self, job_id: str, change: Callable[[Job], None]) -> Job | None:
        """Change a queued job's record; ``None`` when a host claimed it first.

        The record is renamed out of the queue's view while it changes, so a host cannot claim
        it meanwhile and the new record cannot bring back a job that was claimed."""
        path = self.path("queued", job_id)
        hidden = path.with_name(path.name + ".changing")
        try:
            os.rename(path, hidden)
        except FileNotFoundError:
            return None
        job = Job.from_json(hidden.read_text(encoding="utf-8"))
        change(job)
        part = hidden.with_name(hidden.name + ".part")
        part.write_text(job.to_json(), encoding="utf-8")
        os.replace(part, hidden)
        os.rename(hidden, path)
        return job

    def find(self, job_id: str) -> tuple[str, Job] | None:
        for state in STATES:
            path = self.path(state, job_id)
            try:
                return state, Job.from_json(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
        return None

    def read(self, state: str, job_id: str) -> Job | None:
        try:
            return Job.from_json(self.path(state, job_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def claim(self, job_id: str) -> Job | None:
        """Move a queued job to ``running/``; ``None`` when someone else took it first."""
        try:
            os.rename(self.path("queued", job_id), self.path("running", job_id))
        except FileNotFoundError:
            return None
        return self.read("running", job_id)

    def write(self, state: str, job: Job) -> None:
        path = self.path(state, job.id)
        part = path.with_name(path.name + ".part")
        part.write_text(job.to_json(), encoding="utf-8")
        os.replace(part, path)

    def move(self, job: Job, source: str, target: str, event: str, **details) -> None:
        """Write the job's new record in place, then rename it, so it is never in two folders."""
        self.write(source, job)
        os.rename(self.path(source, job.id), self.path(target, job.id))
        self.log(event, job=job.id, host=job.host, **details)

    def path(self, state: str, job_id: str) -> Path:
        return self.root / state / f"{job_id}.json"

    def log(self, event: str, **details) -> None:
        line = json.dumps({"time": round(time.time(), 3), "event": event, **details})
        with self.events.open("a", encoding="utf-8") as events:
            events.write(line + "\n")

    def paused_hosts(self, hosts: Iterable) -> set[str]:
        return {name for name, pause in self.host_pauses(hosts).items() if pause.paused}

    def host_pauses(self, hosts: Iterable) -> dict[str, HostPause]:
        """By host; one with no recorded state is paused when attended. A damaged record pauses
        its own host only, so the jobs there can still be stopped and followed."""
        try:
            state = self.read_host_state()
        except DamagedHostState as error:
            return {host.name: HostPause(paused=True, damage=str(error)) for host in hosts}
        pauses = {}
        for host in hosts:
            try:
                record = pause_record(state, host.name)
            except DamagedHostState as error:
                pauses[host.name] = HostPause(paused=True, damage=str(error))
                continue
            paused = host.attended if record is None else record["paused"]
            pauses[host.name] = HostPause(paused=paused, record=record)
        return pauses

    def set_paused(
        self, names: Iterable[str], paused: bool, reason: str | None = None, by: str | None = None
    ) -> None:
        """Record the hosts as paused or resumed, with who did it (the OS user, and ``by``, the
        name an agent gives itself) and why."""
        names = list(names)
        change = {"user": os_user(), "by": by, "reason": reason}
        with self.lock("host-state"):
            state = self.read_host_state()
            for name in names:
                state[name] = {"paused": paused, "since": round(time.time(), 3), **change}
            part = self.host_state.with_name(self.host_state.name + ".part")
            part.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            os.replace(part, self.host_state)
        for name in names:
            self.log("paused" if paused else "resumed", host=name, **change)

    def read_host_state(self) -> dict:
        return read_host_state(self.host_state)

    def write_host_status(self, name: str, status: dict) -> None:
        path = self.root / "hosts" / f"{name}.json"
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        os.replace(part, path)

    def host_status(self, name: str) -> dict | None:
        path = self.root / "hosts" / f"{name}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def request_cancel(self, job_id: str) -> None:
        """Record a cancellation independently of any host lock so in-flight staging stops."""
        path = self.root / "cancel" / job_id
        part = path.with_name(f"{job_id}.{os.getpid()}.part")
        part.write_text(f"{round(time.time(), 3)}\n", encoding="utf-8")
        os.replace(part, path)

    def is_cancel_requested(self, job_id: str) -> bool:
        return (self.root / "cancel" / job_id).exists()

    def clear_cancel(self, job_id: str) -> None:
        (self.root / "cancel" / job_id).unlink(missing_ok=True)

    @contextmanager
    def lock(self, name: str) -> Iterator[None]:
        with (self.root / "locks" / f"{name}.lock").open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    @contextmanager
    def try_lock(self, name: str) -> Iterator[bool]:
        """The lock if it is free, without waiting: yields whether it was taken."""
        with (self.root / "locks" / f"{name}.lock").open("a") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    @contextmanager
    def dispatcher_lock(self) -> Iterator[None]:
        """Held for as long as the dispatcher runs; a second dispatcher stops at once."""
        with (self.root / "locks" / "dispatcher.lock").open("a+") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"a dispatcher already runs on {self.root}") from None
            lock_file.truncate(0)
            lock_file.write(f"{os.getpid()}\n")
            lock_file.flush()
            yield

    def dispatcher_pid(self) -> int | None:
        """The running dispatcher's PID, or ``None`` when none holds the lock."""
        path = self.root / "locks" / "dispatcher.lock"
        if not path.exists():
            return None
        with path.open("a+") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock_file.seek(0)
                text = lock_file.read().strip()
                return int(text) if text.isdigit() else -1
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            return None


def os_user() -> str:
    try:
        return getpass.getuser()
    except OSError:
        return "unknown"


def start_order(jobs: Iterable[Job]) -> list[Job]:
    """Highest priority first, oldest first within a priority."""
    return sorted(jobs, key=lambda job: (-job.rank, job.id))


def new_job_id(name: str, index: int, added: float) -> str:
    """Ids sort in the order jobs were added: the time, the place within a batch, the name."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")[:60] or "job"
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(added))
    return f"{stamp}.{int(added * 1000) % 1000:03d}-{index:05d}-{slug}"
