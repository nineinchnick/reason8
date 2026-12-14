import pytest

from reason8.jobs.queue import JobQueue


@pytest.fixture
def queue(tmp_path):
    return JobQueue(tmp_path / "jobs")
