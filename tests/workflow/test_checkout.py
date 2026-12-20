import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from reason8.paths import REPO_ROOT
from reason8.workflow import checkout


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init", "--quiet")
    (tmp_path / "stage.py").write_text("print('first')\n")
    (tmp_path / ".gitignore").write_text("scratch/\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "-m", "Define stage")
    return tmp_path


def test_commits_are_distinct_even_if_the_source_tree_is_identical(repository):
    original = checkout.identity(repository)
    assert checkout.identity(repository) == original
    git(repository, "commit", "--quiet", "--allow-empty", "-m", "Record another revision")
    assert checkout.identity(repository) != original


def test_dirty_code_is_reusable_only_inside_its_invocation(repository, monkeypatch):
    original = checkout.identity(repository)
    module = repository / "stage.py"
    module.write_text("print('second')\n")
    edited = checkout.identity(repository)
    assert edited != original
    assert checkout.identity(repository) == edited

    module.write_text("print('third')\n")
    latest = checkout.identity(repository)
    assert latest != edited
    monkeypatch.setattr(checkout, "_INVOCATION", "next-run")
    assert checkout.identity(repository) != latest


def test_untracked_source_counts_but_ignored_outputs_do_not(repository):
    original = checkout.identity(repository)
    (repository / "scratch").mkdir()
    (repository / "scratch/model").write_bytes(b"model")
    assert checkout.identity(repository) == original

    query = repository / "extra query.sql"
    query.write_text("SELECT 1\n")
    first = checkout.identity(repository)
    assert first != original
    query.write_text("SELECT 2\n")
    assert checkout.identity(repository) != first


def test_an_archived_worker_uses_the_shipped_commit_even_inside_another_checkout(
    repository, tmp_path
):
    files = (
        ".gitattributes",
        "reason8/__init__.py",
        "reason8/paths.py",
        "reason8/workflow/__init__.py",
        "reason8/workflow/checkout.py",
    )
    for name in files:
        destination = repository / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, destination)
    git(repository, "add", *files)
    git(repository, "commit", "--quiet", "-m", "Record worker")
    expected = checkout.identity(repository)
    tar_path = tmp_path / "worker.tar"
    git(repository, "archive", "-o", str(tar_path), "HEAD")

    git(repository, "commit", "--quiet", "--allow-empty", "-m", "Move enclosing checkout")
    shipped = repository / "worker"
    shipped.mkdir()
    with tarfile.open(tar_path) as bundle:
        bundle.extractall(shipped, filter="data")
    output = subprocess.check_output(
        [sys.executable, "-c", "from reason8.workflow.checkout import identity; print(identity())"],
        cwd=shipped,
        env=dict(os.environ, PYTHONPATH=str(shipped)),
        text=True,
    )
    assert output.strip() == expected


def test_planning_checks_the_checkout_once_then_execution_checks_it_again(monkeypatch):
    identities = iter(("before", "after"))
    monkeypatch.setattr(checkout, "identity", lambda: next(identities))
    with checkout.snapshot_for_plan():
        assert checkout.input_identity() == "before"
        assert checkout.input_identity() == "before"
    assert checkout.input_identity() == "after"


def git(root: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgSign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        capture_output=True,
        check=True,
    )
