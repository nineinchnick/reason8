"""Stage the bulk replay runner's inputs from Fractal, even when the source host is away."""

from __future__ import annotations

import shlex
import subprocess
import tomllib
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from reason8.jobs import transport
from reason8.jobs.hosts import Host
from reason8.jobs.queue import Job


def prepare_replays(data: Path, host: Host, jobs: list[Job], *, dry_run: bool) -> dict[str, Job]:
    batches = [(job, name) for job in jobs if (name := list_name(job)) is not None]
    if not batches:
        return {}
    base = data / "scratch/resim-bulk"
    config = base / "rebalance.toml"
    if not config.is_file():
        raise SystemExit(f"missing replay paths for {host.name}: {config}")
    settings = tomllib.loads(config.read_text(encoding="utf-8"))
    try:
        paths = settings["hosts"][host.name]
        script, bar, state, replays = (
            Path(paths[key]) for key in ("script", "bar", "state", "replays")
        )
        archives = [base / folder for folder in settings["lists"]]
    except KeyError as error:
        raise SystemExit(f"{config}: missing {error} for {host.name}") from None
    if not all(path.is_absolute() for path in (script, bar, state, replays)):
        raise SystemExit(f"{config}: use absolute paths for {host.name}")

    prepared = {}
    files = set()
    destination = script.parent / "rebalanced-lists"
    with TemporaryDirectory() as temporary:
        lists = Path(temporary)
        for job, name in batches:
            relative = replay_files(archives, name, data / "replays")
            files.update(relative)
            if not dry_run:
                (lists / name).write_text("".join(f"{replays / path}\n" for path in relative))
            command = shlex.join(
                ["bash", str(script), str(destination / name), str(bar), str(state)]
            )
            prepared[job.id] = replace(
                job, command=command, collect=[{**job.collect[0], "source": str(state)}]
            )
        print(f"{len(files)} replays for {host.name} in {replays}, lists in {destination}")
        if not dry_run:
            check_runner(host, script, bar)
            if not host.is_local or replays != (data / "replays").resolve():
                copy_files(host, data / "replays", replays, sorted(files))
            copy_files(host, lists, destination, sorted(path.name for path in lists.iterdir()))
    return prepared


def list_name(job: Job) -> str | None:
    words = shlex.shlex(job.command, posix=True)
    words.whitespace_split = True
    words.commenters = ""
    try:
        if next(words, None) != "bash":
            return None
        script = next(words, "")
    except ValueError:
        return None
    if Path(script).name != "resim-job.sh":
        return None

    try:
        arguments = list(words)
    except ValueError as error:
        raise SystemExit(f"{job.id}: cannot parse replay command: {error}") from error
    match arguments:
        case [path, _, _] if Path(path).suffix == ".txt":
            if len(job.collect) == 1 and job.collect[0].get("files"):
                return Path(path).name
    raise SystemExit(f"{job.id}: expected resim-job.sh LIST BAR STATE and one collection file list")


def replay_files(archives: list[Path], name: str, replays: Path) -> list[Path]:
    sources = [folder / name for folder in archives if (folder / name).is_file()]
    if len(sources) != 1:
        raise SystemExit(f"expected one archived list for {name}, found {len(sources)}")
    files = []
    for line in sources[0].read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        path = Path(line)
        if path.suffix != ".sdfz" or not path.parent.name.startswith("date="):
            raise SystemExit(f"{name}: expected a date-partitioned replay, got {line!r}")
        relative = Path(path.parent.name) / path.name
        if not (replays / relative).is_file():
            raise SystemExit(f"{name}: missing replay {replays / relative}")
        files.append(relative)
    if not files:
        raise SystemExit(f"empty replay list: {sources[0]}")
    return files


def check_runner(host: Host, script: Path, bar: Path) -> None:
    check = f"test -r {shlex.quote(str(script))} && test -d {shlex.quote(str(bar))}"
    result = subprocess.run(transport.remote_command(host, check))
    if result.returncode:
        raise SystemExit(f"could not verify {script} and {bar} on {host.name}")


def copy_files(host: Host, source: Path, destination: Path, files: Iterable[str | Path]) -> None:
    command = [
        "rsync",
        "-r",
        "--checksum",
        "--files-from=-",
        *transport.rsync_shell(host),
        f"{source}/",
        transport.rsync_path(host, f"{destination}/"),
    ]
    result = subprocess.run(command, input="".join(f"{path}\n" for path in files), text=True)
    if result.returncode:
        raise SystemExit(f"rsync to {host.name}:{destination} failed (exit {result.returncode})")
