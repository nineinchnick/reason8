import pytest

from reason8.jobs import wol
from reason8.jobs.queue import JobQueue


@pytest.fixture
def queue(tmp_path):
    return JobQueue(tmp_path / "jobs")


@pytest.fixture(autouse=True)
def no_windows_sender(tmp_path, monkeypatch):
    """On WSL a test that wakes a host would otherwise send a packet onto the LAN."""
    monkeypatch.setattr(wol, "WINDOWS_POWERSHELL", str(tmp_path / "no-powershell.exe"))
