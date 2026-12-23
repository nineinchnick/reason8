"""How a model or a release was made: its commands, their commits and the files' SHA-256.

A record lies next to its model: ``<name>.provenance.json`` beside a policy's or an army
model's file, ``provenance.json`` in an army general's folder and in a release archive. It
has the format ``reason8.provenance/1``::

    {
      "format": "reason8.provenance/1",
      "stages": [
        {
          "stage": "export",
          "command": "reason8 policy export $DATA_DIR/runs/v6/v6.pt",
          "commit": "<git SHA>",
          "inputs": [{"name": "$DATA_DIR/runs/v6/v6.pt", "sha256": "..."}],
          "outputs": [{"name": "$DATA_DIR/runs/v6/v6.r8onnx", "sha256": "..."}],
          "summary": "..."
        }
      ]
    }

The stages are in the order they ran, and what is not known is left out. A release's stages
also name the ``part`` they made, and ``not_recorded`` lists its parts without a record.

Releases are public, so a record holds no path of the machine that made it.
`sanitize_command` rewrites them, and nothing with one left is written or read.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from reason8 import paths
from reason8.bot.local_paths import LOCAL_PATH_PATTERN
from reason8.bot.shipped_models import ARMY_MODEL_SUFFIX, POLICY_SUFFIX
from reason8.paths import REPO_ROOT

FORMAT = "reason8.provenance/1"
FILE_NAME = "provenance.json"
SUFFIX = ".provenance.json"
#: A release's parts, in the order they are made.
MODEL_PARTS = ("policy", "army_model", "army_general")
LIBRARY_PART, RELEASE_PART = "library", "release"
PARTS = (*MODEL_PARTS, LIBRARY_PART, RELEASE_PART)
SHORT_HASH = 12

COMMIT_NAME = re.compile(r"[0-9a-f]{40}")
#: An absolute path anywhere in a text, also under a home folder (``~``), a Windows drive or a
#: network share. The slashes of URLs, relative paths and our own placeholders are none.
ABSOLUTE_PATH = re.compile(
    r"""(?<![\w.$~/\\>-])
        (?: ~[\w.-]*(?=[/\\]) | [A-Za-z]:(?=[/\\]) )?
        (?: /(?!/) | (?<!:)//+ | (?<=file:)//+ | \\ )
        [^\s'",;/]""",
    re.VERBOSE,
)
#: What may stand before the path in an argument: ``--out=``, ``KEY=`` or both.
ASSIGNMENTS = re.compile(r"(?:[\w.-]+=)*")
#: Arguments a shell takes as they are, besides our placeholders.
UNQUOTED = re.compile(r"[\w@%+=:,./$<>-]+", re.ASCII)
HOME_PARENTS = ("home", "users")
HOME, HIDDEN_PATH = "<home>", "<path>"


@dataclass(frozen=True, kw_only=True)
class Artifact:
    """A file a stage read or wrote."""

    name: str
    sha256: str | None = None


@dataclass(frozen=True, kw_only=True)
class Stage:
    stage: str
    command: str | None = None
    commit: str | None = None
    #: whether the code had changes that the commit does not hold
    dirty: bool = False
    inputs: tuple[Artifact, ...] = ()
    outputs: tuple[Artifact, ...] = ()
    summary: str | None = None
    part: str | None = None

    def to_json(self) -> dict[str, Any]:
        document = {
            "part": self.part,
            "stage": self.stage,
            "command": self.command,
            "commit": self.commit,
            "dirty": self.dirty,
            "inputs": [_artifact_json(artifact) for artifact in self.inputs],
            "outputs": [_artifact_json(artifact) for artifact in self.outputs],
            "summary": self.summary,
        }
        return {key: value for key, value in document.items() if value}


@dataclass(frozen=True, kw_only=True)
class Provenance:
    stages: tuple[Stage, ...] = ()
    not_recorded: tuple[str, ...] = ()

    @classmethod
    def from_bytes(cls, content: bytes) -> Provenance:
        """The record in a file's `content`, or ``ValueError`` saying what is wrong with it."""
        try:
            document = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid JSON ({error})") from error
        if not isinstance(document, dict) or document.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} record")
        validate_no_local_paths(document)
        try:
            return cls(
                stages=tuple(_stage_from(entry) for entry in document["stages"]),
                not_recorded=tuple(document.get("not_recorded", ())),
            )
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(f"not a valid {FORMAT} record") from error

    def to_bytes(self) -> bytes:
        document: dict[str, Any] = {
            "format": FORMAT,
            "stages": [stage.to_json() for stage in self.stages],
        }
        if self.not_recorded:
            document["not_recorded"] = list(self.not_recorded)
        validate_no_local_paths(document)
        return (json.dumps(document, indent=2) + "\n").encode()

    def names(self, sha256: str) -> bool:
        """Whether a stage read or wrote the file with this hash."""
        return any(
            artifact.sha256 == sha256
            for stage in self.stages
            for artifact in (*stage.inputs, *stage.outputs)
        )

    def with_stage(self, stage: Stage) -> Provenance:
        """This record with `stage` at the end, unless it has it already."""
        if stage in self.stages:
            return self
        return replace(self, stages=(*self.stages, stage))

    def continues(self, earlier: Provenance) -> bool:
        """Whether this record is `earlier` with nothing changed and maybe more stages."""
        return self.stages[: len(earlier.stages)] == earlier.stages


def companion(model: Path) -> Path:
    """Where the record of a model file or of an army general's folder is."""
    if model.suffix in (POLICY_SUFFIX, ARMY_MODEL_SUFFIX):
        return model.with_suffix(SUFFIX)
    return model / FILE_NAME


def load(path: Path) -> Provenance:
    try:
        return Provenance.from_bytes(path.read_bytes())
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def describe_file(path: Path) -> Artifact:
    """The file by its public name, without a hash when it is not there."""
    return Artifact(name=public_path(str(path)), sha256=file_sha256(path))


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_version(root: Path = REPO_ROOT) -> dict[str, Any]:
    """The ``commit`` of the code in `root`, None when unknown, and whether it is ``dirty``."""
    if _git(root, "rev-parse", "--show-toplevel") != str(root):
        # A queued job runs an archive of its commit, in a folder named after it. That folder
        # can lie inside another checkout, whose commit git would give instead.
        commit = root.name if COMMIT_NAME.fullmatch(root.name) else None
        return {"commit": commit, "dirty": False}
    return {
        "commit": _git(root, "rev-parse", "HEAD"),
        "dirty": bool(_git(root, "status", "--porcelain", "--untracked-files=no")),
    }


def sanitize_command(
    argv: Sequence[str], *, repo_root: Path | None = None, data_dir: Path | None = None
) -> str:
    """`argv` as one shell line without paths of this machine.

    Paths in the data directory start with ``$DATA_DIR`` and paths in the repository with
    ``$REPO``. Of any other absolute path only the last part is kept: ``<model.pt>``.
    """

    def sanitized(argument: str) -> str:
        assignments = ASSIGNMENTS.match(argument).group()
        value = argument.removeprefix(assignments)
        return assignments + public_path(value, repo_root=repo_root, data_dir=data_dir)

    return " ".join(_quoted(sanitized(str(argument))) for argument in argv)


def public_path(text: str, *, repo_root: Path | None = None, data_dir: Path | None = None) -> str:
    """`text` when it is no path of this machine, else what may be published of it."""
    shown = _without_machine(text, repo_root or REPO_ROOT, data_dir or paths.data_dir())
    # a path in the middle of the text: where it ends is not known when it has spaces
    return HIDDEN_PATH if _holds_local_path(shown) else shown


def validate_no_local_paths(payload: object) -> None:
    """Raise ``ValueError`` when any text of a JSON `payload` holds a path of a machine.

    The error names the field and not the path, because a release's log is public too.
    """
    for field, text in _texts(payload):
        if _holds_local_path(text):
            raise ValueError(f"{field or 'the record'} holds a local filesystem path")


def render_markdown(provenance: Provenance) -> str:
    """The stages for a release's notes, under a heading for each part."""
    parts = {stage.part for stage in provenance.stages} | set(provenance.not_recorded)
    known = {part: index for index, part in enumerate((None, *PARTS))}
    blocks = []
    for part in sorted(parts, key=lambda part: (known.get(part, len(known)), part or "")):
        if part is not None:
            blocks.append(f"#### {part.replace('_', ' ').capitalize()}")
        if part in provenance.not_recorded:
            blocks.append("not recorded (legacy model)")
        stages = [stage for stage in provenance.stages if stage.part == part]
        blocks += [_stage_markdown(number, stage) for number, stage in enumerate(stages, start=1)]
    return "\n\n".join(blocks)


def _stage_markdown(number: int, stage: Stage) -> str:
    title = f"**{number}. {stage.stage}**"
    if stage.commit:
        title += f", commit `{stage.commit[:SHORT_HASH]}`"
    if stage.dirty:
        title += " with uncommitted changes"
    command = f"```sh\n{stage.command}\n```" if stage.command else "Command not recorded."
    details = [stage.summary] if stage.summary else []
    details += [
        f"{label}: {', '.join(map(_artifact_markdown, artifacts))}"
        for label, artifacts in (("Inputs", stage.inputs), ("Outputs", stage.outputs))
        if artifacts
    ]
    return "\n\n".join([title, command, "\n".join(f"- {detail}" for detail in details)]).rstrip()


def _artifact_markdown(artifact: Artifact) -> str:
    if artifact.sha256 is None:
        return f"`{artifact.name}`"
    return f"`{artifact.name}` (`{artifact.sha256[:SHORT_HASH]}`)"


def _artifact_json(artifact: Artifact) -> dict[str, str]:
    return {"name": artifact.name} | ({"sha256": artifact.sha256} if artifact.sha256 else {})


def _stage_from(entry: Mapping[str, Any]) -> Stage:
    files = {
        side: tuple(Artifact(**artifact) for artifact in entry.get(side, ()))
        for side in ("inputs", "outputs")
    }
    return Stage(**{**entry, **files})


def _git(directory: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=directory, capture_output=True, text=True, check=True
        )
    except OSError, subprocess.CalledProcessError:
        return None
    return result.stdout.strip()


def _quoted(argument: str) -> str:
    return argument if UNQUOTED.fullmatch(argument) else shlex.quote(argument)


def _without_machine(text: str, repo_root: Path, data_directory: Path) -> str:
    absolute = ABSOLUTE_PATH.match(text) is not None
    if not absolute and ".." not in re.split(r"[/\\]", text):
        return text
    if text.startswith("/"):
        path = PurePosixPath(os.path.normpath(text))
        # the data directory first: it is in the repository by default
        for placeholder, root in (("$DATA_DIR", data_directory), ("$REPO", repo_root)):
            for base in (root.absolute(), root.resolve()):
                if path.is_relative_to(base):
                    return (PurePosixPath(placeholder) / path.relative_to(base)).as_posix()
    return _last_part(text)


def _last_part(text: str) -> str:
    """The last part of a path outside the repository, unless it names a user."""
    parts = [part for part in re.split(r"[/\\]+", text) if part and part != "."]
    if not parts or parts[-1] == "..":
        return HIDDEN_PATH
    parent = parts[-2].lower() if len(parts) > 1 else ""
    if parent in HOME_PARENTS or parts[-1] in (Path.home().name, "~"):
        return HOME
    return f"<{parts[-1]}>"


def _holds_local_path(text: str) -> bool:
    return (
        ABSOLUTE_PATH.search(text) is not None
        or LOCAL_PATH_PATTERN.search(text.encode()) is not None
    )


def _texts(payload: object, field: str = "") -> Iterator[tuple[str, str]]:
    """Every text in a JSON payload with the field it is in, the fields' names too."""
    match payload:
        case str():
            yield field, payload
        case Mapping():
            for key, value in payload.items():
                yield f"a name in {field or 'the record'}", str(key)
                yield from _texts(value, f"{field}.{key}" if field else str(key))
        case Iterable():
            for index, value in enumerate(payload):
                yield from _texts(value, f"{field}[{index}]")
