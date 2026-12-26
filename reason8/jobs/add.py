"""Add a job, or a batch of similar jobs, to the queue on Fractal.

    uv run reason8 jobs add --no-samples --name smoke 'hostname; sleep 60'
    uv run reason8 jobs add --no-samples --name resim-s3 --threads 5 --memory-gb 28 --engines 4 \\
        --host fractal --host orb --commit main --each-line lists.txt \\
        'reason8 headless batch --list {item} --jobs 4 --max-frame 0'
    uv run reason8 jobs add --no-samples --name eval --count 10 \\
        'reason8 eval games ... --seed {index}'

A job is a shell command, run with bash on one host in its repository (or, with ``--commit``,
in that commit's tree, shipped to the host as a `git archive`). What it needs decides where
it may start: ``--threads``, ``--memory-gb`` (its peak), ``--gpu``, ``--engines`` (headless
engines it runs at once) and ``--host`` (any host when left out). ``--priority`` is
``filler``, ``normal`` (the default) or ``urgent``: a host starts the highest first, and stops
running ``filler`` jobs to make room for a job above them that would not fit otherwise. Bulk
re-simulation is ``filler``.

Declare every sample directory the job reads with ``--reads DIR``, including defaults.
Give absolute paths for every host where the job may run. A job that reads no samples
declares ``--no-samples``. The workflow checks these declarations before replacing samples,
even while the job waits for a host.

``--each`` (values), ``--each-line`` (a file, one value a line, ``#`` lines skipped) and
``--count`` add one job per value or number, with ``{item}`` and ``{index}`` replaced in the
command, the paths in ``--reads`` and the name; a name without them gets ``-<index>`` appended.

The contract every job must keep: it may be killed at any moment (a pause kills it within
seconds) and is then started again from the beginning, possibly on another host. So it must
be safe to run again, skip work that is already done (``headless batch`` skips games with a
state file), and be small enough that losing a run of it is cheap; a training resumes from
its last checkpoint. ``REASON8_JOB_DIR`` is a folder of its own on the host that is kept
between attempts on that host; ``--result PATH`` (inside that folder, or absolute) is copied
back to ``<data>/jobs/results/<job id>/`` when the job succeeds. A job must not detach from
its process tree's environment: its processes are found by ``REASON8_JOB_TOKEN``.

Big outputs that belong in Fractal's data folder are declared with ``--collect SOURCE
TARGET`` (and ``--collect-files``, ``--collect-remove``; see `reason8.jobs.collect`): the
dispatcher brings them over after the job is done, while the job's slot is already free.
With ``--collect-on-failure``, the final attempt's file list also applies after a nonzero exit.

    uv run reason8 jobs add --no-samples --name export --result out \\
        --collect exports exports --collect-files out/complete.txt --collect-on-failure '...'
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from reason8.jobs.collect import add_declaration_arguments, declarations
from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import (
    DEFAULT_PRIORITY,
    PRIORITIES,
    Job,
    JobQueue,
    default_root,
    new_job_id,
)
from reason8.jobs.stage import (
    StageDeclaration,
    StageSourceMissing,
    check_no_overlapping_targets,
    local_source_path,
)
from reason8.paths import REPO_ROOT


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("command", help="the shell command; {item} and {index} for batches")
    parser.add_argument("--name", required=True, help="the job's (or batch's) name")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads it keeps busy")
    parser.add_argument("--memory-gb", type=float, default=1.0, help="its peak memory")
    parser.add_argument("--gpu", action="store_true", help="it trains on the GPU")
    parser.add_argument("--engines", type=int, default=0, help="headless engines it runs")
    parser.add_argument(
        "--host", action="append", default=[], help="a host it may run on (repeat; default any)"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--reads",
        action="append",
        default=[],
        metavar="DIR",
        help="absolute sample directory read by the job (repeat for every path)",
    )
    inputs.add_argument("--no-samples", action="store_true", help="the job reads no samples")
    parser.add_argument("--commit", help="run this commit's tree (a commit, branch or tag)")
    parser.add_argument(
        "--stage",
        nargs=2,
        action="append",
        default=[],
        metavar=("SOURCE", "TARGET"),
        help="sync SOURCE on Fractal (data-relative or absolute) to TARGET under the host's data",
    )
    parser.add_argument(
        "--stage-verified",
        nargs=3,
        action="append",
        default=[],
        metavar=("SOURCE", "TARGET", "DIGEST"),
        help="sync SOURCE to TARGET, verify manifest DIGEST on both sides, and publish atomically",
    )
    parser.add_argument(
        "--result", action="append", default=[], help="a path to copy back on success"
    )
    add_declaration_arguments(parser)
    parser.add_argument("--attempts", type=int, default=3, help="failures before giving up")
    parser.add_argument(
        "--priority",
        choices=PRIORITIES,
        default=DEFAULT_PRIORITY,
        help="higher starts first; running filler jobs make room for the others",
    )
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--each", nargs="+", help="one job per value")
    batch.add_argument("--each-line", type=Path, help="one job per line of the file")
    batch.add_argument("--count", type=int, help="this many jobs, {index} from 0")


def validate_hosts(hosts: dict[str, Host], args: argparse.Namespace) -> None:
    unknown = sorted(set(args.host) - set(hosts))
    if unknown:
        raise SystemExit(f"no such host: {', '.join(unknown)} (hosts: {', '.join(hosts)})")
    eligible = [hosts[name] for name in args.host] if args.host else list(hosts.values())
    if args.stage or args.stage_verified:
        if not any(host.data_path is not None for host in eligible):
            raise SystemExit(
                "--stage requires a host with data_directory or REASON8_DATA_DIR in hosts.toml"
            )
    if any(not source.startswith(("/", "~")) for source, _ in args.collect):
        missing_data = [host.name for host in eligible if host.data_path is None]
        if missing_data and args.host:
            raise SystemExit(
                f"relative --collect source requires data_directory or REASON8_DATA_DIR on:"
                f" {', '.join(missing_data)}"
            )


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    validate_hosts(hosts, args)
    commit = resolve_commit(args.commit) if args.commit else None
    jobs = make_jobs(args, commit, time.time())
    queue.add(jobs)
    for job in jobs[:5]:
        print(job.id)
    if len(jobs) > 5:
        print(f"... and {len(jobs) - 5} more, {len(jobs)} jobs in all")
    return 0


def make_jobs(args: argparse.Namespace, commit: str | None, added: float) -> list[Job]:
    items = batch_items(args)
    collect = declarations(args)
    batch = args.name if items is not None else None
    jobs = []
    for index, item in enumerate(items if items is not None else [None]):
        name = args.name
        command = args.command
        reads = list(args.reads)
        raw_stage = [(src, dst, None) for src, dst in args.stage] + [
            (src, dst, digest) for src, dst, digest in args.stage_verified
        ]
        if item is not None:
            name = fill(name, item, index)
            if name == args.name:
                name = f"{args.name}-{index}"
            command = fill(command, item, index)
            reads = [fill(path, item, index) for path in reads]
            raw_stage = [
                (fill(src, item, index), fill(dst, item, index), digest)
                for src, dst, digest in raw_stage
            ]
        for path in reads:
            if not Path(path).is_absolute():
                raise SystemExit(f"{name}: --reads needs an absolute directory path, got {path!r}")
        try:
            stage_declarations = [
                StageDeclaration(source=source, target=target, digest=digest)
                for source, target, digest in raw_stage
            ]
            for declaration in stage_declarations:
                local_source_path(declaration.source)
            check_no_overlapping_targets(stage_declarations)
            staged = [declaration.to_dict() for declaration in stage_declarations]
        except (ValueError, StageSourceMissing) as error:
            raise SystemExit(f"{name}: {error}") from None
        jobs.append(
            Job(
                id=new_job_id(name, index, added),
                name=name,
                command=command,
                reads=reads,
                stage=staged,
                threads=args.threads,
                memory_gb=args.memory_gb,
                gpu=args.gpu,
                engines=args.engines,
                hosts=list(args.host),
                commit=commit,
                results=list(args.result),
                collect=collect,
                collect_on_failure=args.collect_on_failure,
                max_attempts=args.attempts,
                batch=batch,
                priority=args.priority,
                submitted=round(added, 3),
            )
        )
    return jobs


def batch_items(args: argparse.Namespace) -> list[str] | None:
    if args.each:
        return list(args.each)
    if args.each_line:
        lines = args.each_line.read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    if args.count is not None:
        return [str(index) for index in range(args.count)]
    return None


def fill(text: str, item: str, index: int) -> str:
    return text.replace("{item}", item).replace("{index}", str(index))


def resolve_commit(reference: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{reference}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(f"no such commit: {reference}")
    return completed.stdout.strip()
