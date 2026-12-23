"""Tests for the record of how a model or a release was made (`reason8.bot.provenance`)."""

import json
import subprocess
from pathlib import Path

import pytest

from reason8.bot import provenance
from reason8.bot.provenance import Artifact, Provenance, Stage

REPO = Path("/home/alice/src/reason8")
DATA = Path("/mnt/data/reason8")


def sanitized(*argv, data_dir=DATA):
    return provenance.sanitize_command(argv, repo_root=REPO, data_dir=data_dir)


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("/mnt/data/reason8/models/v6.pt", "$DATA_DIR/models/v6.pt"),
        ("/mnt/data/reason8", "$DATA_DIR"),
        ("--out=/mnt/data/reason8/runs/v6", "--out=$DATA_DIR/runs/v6"),
        ("/home/alice/src/reason8/ai/Reason8", "$REPO/ai/Reason8"),
        ("/home/alice/src/reason8/../secret/v6.pt", "<v6.pt>"),
        ("/home/alice/v6.pt", "<v6.pt>"),
        ("/mnt/data/reason8-other/v6.pt", "<v6.pt>"),
        ("--samples=/mnt/wsl/disk/policy_samples_v6", "--samples=<policy_samples_v6>"),
        ("--ai-option=file=/srv/alice/a.json", "--ai-option=file=<a.json>"),
        ("../../alice/v6.pt", "<v6.pt>"),
        ("~/v6.pt", "<v6.pt>"),
        ("~alice/v6.pt", "<v6.pt>"),
        (r"C:\Users\alice\v6.pt", "<v6.pt>"),
        ("C:/Users/alice/v6.pt", "<v6.pt>"),
        (r"--out=d:\work\alice\v6", "--out=<v6>"),
        (r"\\wsl$\Ubuntu\home\alice\v6.pt", "<v6.pt>"),
        # where a user's folder is the last part, its name is the user's
        ("/home/alice", "<home>"),
        ("/home/alice/", "<home>"),
        (r"C:\Users\alice", "<home>"),
        ("/mnt/c/Users/alice", "<home>"),
        # where a path in the middle of a text ends is not known
        ("--train-options=--inputs /home/alice/in puts.json", "--train-options=<path>"),
        ("a.json,/srv/alice/b.json", "<path>"),
        ("PATH:/srv/alice", "<path>"),
        ("-I/home/alice/include", "<path>"),
        ("file:///srv/alice/a.json", "<path>"),
        ("//srv/alice/a.json", "<a.json>"),
        ("..", "<path>"),
    ],
)
def test_no_path_of_the_machine_is_left_in_a_command(argument, expected):
    assert sanitized("reason8", argument) == f"reason8 {expected}"
    provenance.validate_no_local_paths({"command": sanitized(argument)})


@pytest.mark.parametrize(
    "argument",
    [
        "data/models/v6.pt",
        "--learning-rate=0.0003",
        "--kl-weight",
        "army_general_v4",
        "https://github.com/nineinchnick/reason8",
        "111-114",
    ],
)
def test_arguments_without_a_path_of_the_machine_stay(argument):
    assert sanitized(argument) == argument


def test_a_command_is_quoted_for_a_shell():
    command = sanitized("reason8", "--game", "Beyond All Reason test-1", "/home/alice/my run")
    assert command == "reason8 --game 'Beyond All Reason test-1' '<my run>'"


def test_the_data_directory_may_be_a_link_or_lie_in_the_repository(tmp_path):
    disk, link = tmp_path / "disk", tmp_path / "link"
    disk.mkdir()
    link.symlink_to(disk)
    for path in (disk, link):
        assert sanitized(str(path / "v6.pt"), data_dir=link) == "$DATA_DIR/v6.pt"
    assert sanitized(f"{REPO}/data/v6.pt", data_dir=REPO / "data") == "$DATA_DIR/v6.pt"


@pytest.mark.parametrize(
    "leak",
    [
        "/home/alice/v6.pt",
        "--out=/home/alice",
        r"C:\Users\alice\v6.pt",
        r"c:\users\alice",
        "/mnt/c/Users/alice",
        "/srv/alice/v6.pt",
        "see ~/v6.pt",
        r"\\host\alice",
    ],
)
def test_a_path_of_a_machine_is_neither_written_nor_read(leak):
    for stage in (
        Stage(stage="train", command=leak),
        Stage(stage="train", summary=leak),
        Stage(stage="train", outputs=(Artifact(name=leak),)),
    ):
        with pytest.raises(ValueError, match=r"stages\[0\].* holds a local") as refusal:
            Provenance(stages=(stage,)).to_bytes()
        # the message ends up in the public log of a release
        assert "alice" not in str(refusal.value)
        document = {"format": provenance.FORMAT, "stages": [stage.to_json()]}
        with pytest.raises(ValueError, match="holds a local filesystem path"):
            Provenance.from_bytes(json.dumps(document).encode())
    with pytest.raises(ValueError, match="holds a local filesystem path"):
        provenance.validate_no_local_paths({"stages": [{leak: 1}]})


TRAIN = Stage(
    stage="train",
    command="reason8 policy train --out=$DATA_DIR/runs/v6",
    commit="a" * 40,
    dirty=True,
    outputs=(Artifact(name="$DATA_DIR/runs/v6/v6.pt", sha256="1" * 64),),
)
GATE = Stage(stage="gate", inputs=(Artifact(name="v6.pt"),), summary="passed")


def test_a_record_reads_back_as_written():
    record = Provenance(stages=(TRAIN, GATE), not_recorded=("policy",))
    assert Provenance.from_bytes(record.to_bytes()) == record
    document = json.loads(record.to_bytes())
    assert document["format"] == "reason8.provenance/1"
    assert document["stages"][1] == {
        "stage": "gate",
        "inputs": [{"name": "v6.pt"}],
        "summary": "passed",
    }


@pytest.mark.parametrize(
    "content",
    [
        b"{",
        b"[]",
        b'{"format": "reason8.provenance/2", "stages": []}',
        b'{"format": "reason8.provenance/1"}',
        b'{"format": "reason8.provenance/1", "stages": [{"command": "no name"}]}',
        b'{"format": "reason8.provenance/1", "stages": [{"stage": "train", "host": "x"}]}',
        b'{"format": "reason8.provenance/1", "stages": ["train"]}',
    ],
)
def test_another_file_is_no_record(content):
    with pytest.raises(ValueError, match="JSON|record"):
        Provenance.from_bytes(content)


def test_a_record_knows_its_files_and_what_it_continues():
    record = Provenance(stages=(TRAIN,))
    assert record.names("1" * 64)
    assert not record.names("2" * 64)
    longer = record.with_stage(GATE)
    assert longer.stages == (TRAIN, GATE)
    assert longer.with_stage(GATE) == longer
    assert longer.continues(record)
    assert not record.continues(longer)


def test_the_companion_of_a_file_and_of_a_folder():
    assert provenance.companion(Path("m/v6.1.r8onnx")) == Path("m/v6.1.provenance.json")
    assert provenance.companion(Path("m/army.r8army")) == Path("m/army.provenance.json")
    assert provenance.companion(Path("m/general_v5.1")) == Path("m/general_v5.1/provenance.json")


def test_markdown_shows_each_part_in_order():
    release = Stage(stage="release", command="python -m tools.release pack", part="release")
    policy = Stage(**{**vars(TRAIN), "part": "policy"})
    record = Provenance(stages=(release, policy), not_recorded=("army_general",))
    assert provenance.render_markdown(record) == (
        "#### Policy\n\n"
        "**1. train**, commit `aaaaaaaaaaaa` with uncommitted changes\n\n"
        "```sh\nreason8 policy train --out=$DATA_DIR/runs/v6\n```\n\n"
        "- Outputs: `$DATA_DIR/runs/v6/v6.pt` (`111111111111`)\n\n"
        "#### Army general\n\n"
        "not recorded (legacy model)\n\n"
        "#### Release\n\n"
        "**1. release**\n\n"
        "```sh\npython -m tools.release pack\n```"
    )


def commit_all(directory: Path) -> str:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    for command in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-qm", "Test"]):
        subprocess.run(["git", *command], cwd=directory, check=True, capture_output=True)
    head = ["git", "rev-parse", "HEAD"]
    return subprocess.run(
        head, cwd=directory, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_the_commit_of_a_queued_job_is_not_that_of_the_checkout_around_it(tmp_path, monkeypatch):
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path.resolve() / "checkout"
    root.mkdir()
    code = root / "code.py"
    code.write_text("1")
    commit = commit_all(root)
    assert provenance.code_version(root) == {"commit": commit, "dirty": False}
    code.write_text("2")
    assert provenance.code_version(root) == {"commit": commit, "dirty": True}

    archive = root / "data" / "code" / ("b" * 40)
    archive.mkdir(parents=True)
    assert provenance.code_version(archive) == {"commit": "b" * 40, "dirty": False}
    other = root / "data" / "copy"
    other.mkdir()
    assert provenance.code_version(other) == {"commit": None, "dirty": False}
