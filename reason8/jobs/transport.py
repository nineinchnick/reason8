"""Reaching a host: the helper over SSH (or a local shell), code archives and results.

A host without an address is reached through ``sh -c`` instead of SSH, on the same code path,
which is how Fractal runs its own jobs and how the tests run jobs on localhost.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

from reason8.jobs import remote
from reason8.jobs.hosts import Host
from reason8.paths import REPO_ROOT

HELPER_SOURCE = Path(remote.__file__).read_text(encoding="utf-8")
# ssh exits with 255 when it cannot connect or the connection drops
SSH_FAILURE = 255
LOGIN_VARIABLES = ("HOME", "USER", "LOGNAME", "LANG", "SHELL")
# WSL adds its GPU tools (nvidia-smi) to a login PATH
LOGIN_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib"


class Unreachable(Exception):
    """The host did not answer: asleep, away, or the network is down."""


class HelperError(Exception):
    """The host answered, but the helper could not do what was asked."""


class CommitUnavailable(Exception):
    """This repository cannot give the commit's tree, whatever the host."""


def call_helper(host: Host, request: dict, timeout: float = 60) -> dict:
    program = f"{HELPER_SOURCE}\nmain(json.loads({json.dumps(json.dumps(request))}))\n"
    try:
        completed = subprocess.run(
            remote_command(host, f"{shlex.quote(host.python)} -"),
            input=program,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=command_environment(host),
        )
    except subprocess.TimeoutExpired as error:
        raise Unreachable(f"{host.name}: no answer in {timeout:.0f} s") from error
    if completed.returncode == SSH_FAILURE and not host.is_local:
        raise Unreachable(f"{host.name}: {completed.stderr.strip()[-300:]}")
    lines = completed.stdout.strip().splitlines()
    if completed.returncode != 0 or not lines:
        raise HelperError(
            f"{host.name}: helper exited {completed.returncode}: {completed.stderr[-500:]}"
        )
    result = json.loads(lines[-1])
    if "error" in result:
        raise HelperError(f"{host.name}: {result['error']}")
    return result


def remote_command(host: Host, script: str) -> list[str]:
    if host.is_local:
        return ["sh", "-c", script]
    return [*host.ssh, host.address, script]


def command_environment(host: Host) -> dict[str, str] | None:
    """A local host gets what an SSH login would give, not the caller's environment: jobs
    started from an agent's shell must not inherit its worktree's PYTHONPATH or uv settings."""
    if not host.is_local:
        return None
    kept = {name: os.environ[name] for name in LOGIN_VARIABLES if name in os.environ}
    return {**kept, "PATH": LOGIN_PATH}


def ship_code(host: Host, commit: str, directory: str, timeout: float = 600) -> None:
    """Unpack the commit's tree into ``directory`` on the host, from a `git archive`, so the
    host needs no checkout of its own; a partial unpack never takes the final name."""
    try:
        archive = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", commit],
            capture_output=True,
            check=True,
            timeout=timeout,
        ).stdout
    except subprocess.CalledProcessError as error:
        output = error.stderr.decode(errors="replace").strip()[-300:]
        raise CommitUnavailable(f"no code of commit {commit[:10]}: {output}") from error
    except subprocess.TimeoutExpired as error:
        raise HelperError(f"archiving {commit[:10]} took over {timeout:.0f} s") from error
    quoted = directory.replace("~", "$HOME", 1) if directory.startswith("~") else directory
    part = f'"{quoted}.part"'
    script = (
        f'rm -rf {part} && mkdir -p {part} && tar -x -C {part} && mv {part} "{quoted}"'
        f" || {{ rm -rf {part}; exit 1; }}"
    )
    try:
        completed = subprocess.run(
            remote_command(host, script),
            input=archive,
            capture_output=True,
            timeout=timeout,
            env=command_environment(host),
        )
    except subprocess.TimeoutExpired as error:
        raise Unreachable(f"{host.name}: code transfer took over {timeout:.0f} s") from error
    if completed.returncode == SSH_FAILURE and not host.is_local:
        raise Unreachable(f"{host.name}: {completed.stderr.decode(errors='replace')[-300:]}")
    if completed.returncode != 0:
        raise HelperError(f"{host.name}: unpacking {commit[:10]} failed: {completed.stderr!r}")


def copy_results(
    host: Host, job_directory: str, relative: str, target: Path, timeout: float = 3600
) -> None:
    """Copy ``relative`` (a path inside the job's directory on the host) to ``target`` on
    Fractal with rsync, over the host's SSH command, keeping the relative path. A connection
    that carries nothing for two minutes, as when the host fell asleep, ends the copy."""
    target.mkdir(parents=True, exist_ok=True)
    source = f"{job_directory.rstrip('/')}/./{relative}"
    command = [
        "rsync",
        "-a",
        "--relative",
        "--timeout=120",
        *rsync_shell(host),
        rsync_path(host, source),
    ]
    command.append(f"{target}/")
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise HelperError(f"{host.name}: copying {relative} took over {timeout:g} s") from error
    if completed.returncode != 0:
        raise HelperError(f"{host.name}: copying {relative} failed: {completed.stderr[-500:]}")


def rsync_shell(host: Host) -> list[str]:
    """rsync's options that reach the host over its own SSH command; none for a local host."""
    return [] if host.is_local else ["-e", shlex.join(host.ssh)]


def rsync_path(host: Host, path: str) -> str:
    """A path on the host as rsync names it."""
    return path if host.is_local else f"{host.address}:{path}"
