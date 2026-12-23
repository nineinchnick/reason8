import os
import signal
from pathlib import Path

import pytest

from reason8.jobs import wol
from reason8.jobs.queue import JobQueue


@pytest.fixture
def queue(tmp_path):
    yield JobQueue(tmp_path / "jobs")
    kill_jobs_left_in(tmp_path)


def kill_jobs_left_in(folder: Path) -> None:
    """A test that fails before it stops its jobs would leave them running for minutes."""
    marker = f"REASON8_JOB_DIR={folder}/".encode()
    for environ in Path("/proc").glob("[0-9]*/environ"):
        try:
            if any(value.startswith(marker) for value in environ.read_bytes().split(b"\0")):
                os.kill(int(environ.parent.name), signal.SIGKILL)
        except OSError:
            continue  # another user's process, or one that has just ended


@pytest.fixture(autouse=True)
def no_windows_sender(tmp_path, monkeypatch):
    """On WSL a test that wakes a host would otherwise send a packet onto the LAN."""
    monkeypatch.setattr(wol, "WINDOWS_POWERSHELL", str(tmp_path / "no-powershell.exe"))
