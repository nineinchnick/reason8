"""Keep a training on the same samples until its last read."""

from __future__ import annotations

import fcntl
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

from reason8.context.rebuild_cache import swap_in
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import JobQueue, default_root


@contextmanager
def reading(folders: Path | Sequence[Path]) -> Iterator[None]:
    paths = [folders] if isinstance(folders, Path) else folders
    with ExitStack() as locks:
        for folder in paths:
            locks.enter_context(_lock(folder, writing=False))
        yield


@contextmanager
def publishing(cache: Path, built: Path) -> Iterator[None]:
    # complete() either reuses a published manifest or refuses it. A staged
    # manifest still has to replace the current samples.
    writing = built != cache or not (cache / "manifest.json").is_file()
    cache.parent.mkdir(parents=True, exist_ok=True)
    with _lock(cache, writing=writing):
        if writing:
            _check_queue(cache)
        elif not (cache / "manifest.json").is_file():
            raise ValueError(f"{cache} changed before reuse, retry the rebuild")
        yield
        if built == cache:
            swap_in(built, cache)
            return
        # Older trainers ignore our sample lock. The dispatcher takes each
        # local host lock before claiming jobs, even on older revisions.
        with ExitStack() as hosts:
            settings = default_root() / "hosts.toml"
            if settings.is_file():
                queue = JobQueue(default_root())
                for name, host in sorted(load_hosts(settings).items()):
                    if host.is_local:
                        hosts.enter_context(queue.lock(name))
            _check_queue(cache)
            swap_in(built, cache)


def _check_queue(cache: Path) -> None:
    # A queued rebuild can outlive its plan. Jobs pinned to earlier commits
    # do not take a shared lock.
    from reason8.workflow import readers

    if reasons := readers.conflicts([cache]):
        raise ValueError("\n".join(reasons))


@contextmanager
def _lock(folder: Path, *, writing: bool) -> Iterator[None]:
    # A swap renames the directory behind a symlink. The lock must stay
    # beside it, on the same inode before, during and after both renames.
    real = folder.resolve()
    with real.with_name(f".{real.name}.lock").open("a") as lock:
        mode = fcntl.LOCK_EX if writing else fcntl.LOCK_SH
        try:
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            action = "rebuild" if writing else "read"
            raise ValueError(f"cannot {action} {folder}: samples in use, retry later") from error
        yield
