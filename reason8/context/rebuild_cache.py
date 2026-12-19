"""Check the inputs and files of a context rebuild before reusing its work."""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
from collections.abc import Iterable
from pathlib import Path

MARKER = "rebuild.json"


def complete(output: Path, inputs: dict[str, str], *, table: bool) -> bool:
    # Table builders rename the whole work directory. Sample builders publish one
    # chunk at a time in the final directory.
    if not output.is_dir() or not any(output.iterdir()):
        work = output.with_name(output.name + ".building") if table else output
        work.mkdir(parents=True, exist_ok=True)
        if any(work.iterdir()):
            _check_inputs(work, inputs, read_record(work / MARKER))
        else:
            write_record(work / MARKER, {"inputs": inputs})
        return False

    saved = read_record(output / MARKER)
    _check_inputs(output, inputs, saved)
    if "files" not in saved:
        if table or (output / "manifest.json").exists():
            raise stale(output, "missing completion record")
        return False
    if saved["files"] != _files(output):
        raise stale(output, "missing or changed output files")
    return True


def staged(output: Path) -> Path:
    """Where a replacement of `output` is built: in a folder of its own under one no output's
    name can take, with the output's own name, which manifests record. It is next to the
    folder a link of `output` leads to, on the same disk."""
    return output.resolve().parent / ".replacing" / output.name / output.name


def built_in(output: Path, inputs: dict[str, str], *, replace: bool) -> Path:
    """Where a step is built: in `output`, or with `replace` in `staged` when `output`
    holds what other inputs made, or a swap stopped after moving it away. A builder
    removes whatever is where it publishes, so the old output is left alone until
    `swap_in` puts the complete new one in its place."""
    if output.is_symlink() and not output.exists():
        raise stale(output, f"a link to {output.readlink()}, which is missing")
    if not replace:
        return output
    found = staged(output)
    building = found.with_name(found.name + ".building")
    if outdated(output, inputs):
        return found
    if not _holds_files(output) and (found.exists() or building.exists()):
        return found
    return output


def outdated(output: Path, inputs: dict[str, str]) -> bool:
    """Whether `output` holds a record made from inputs other than `inputs`."""
    try:
        saved = read_record(output / MARKER)
    except ValueError:
        return False
    return isinstance(saved.get("inputs"), dict) and saved["inputs"] != inputs


def swap_in(built: Path, output: Path) -> None:
    """Puts the complete `built` in the place of `output`. Each rename is atomic: a stop
    leaves the old output, or `built` complete with no output, which the next rebuild
    renames in. The old output is deleted last, or by the next rebuild of the step. A link
    of `output` keeps leading where it did: the folders behind it are swapped."""
    replaced = staged(output).with_name(output.name + ".replaced")
    real = output.resolve()
    if built != output:
        check_finished(built)
        if replaced.exists():
            shutil.rmtree(replaced)
        if real.exists():
            real.rename(replaced)
        built.rename(real)
    if replaced.exists():
        shutil.rmtree(replaced)
    for emptied in (replaced.parent, replaced.parent.parent):
        with contextlib.suppress(OSError):
            emptied.rmdir()


def finish(output: Path, inputs: dict[str, str]) -> None:
    _check_inputs(output, inputs, read_record(output / MARKER))
    check_finished(output)
    write_record(output / MARKER, {"inputs": inputs, "files": _files(output)})


def check_finished(output: Path) -> None:
    """Refuses a build whose manifest is missing or counts failed games."""
    manifest = read_record(output / "manifest.json")
    if manifest.get("counts", {}).get("failed"):
        raise stale(output, "some games failed")


def _holds_files(directory: Path) -> bool:
    return directory.is_dir() and any(directory.iterdir())


def record_chunk(directory: Path, *, destination: Path) -> None:
    # Each worker publishes the record with its directory in one rename.
    root = directory.parent.parent
    if (root / MARKER).is_file():
        write_record(directory / MARKER, _chunk_record(directory, destination))


def check_chunk(directory: Path) -> None:
    if read_record(directory / MARKER) != _chunk_record(directory, directory):
        raise stale(directory, "incomplete or changed chunk")


def _chunk_record(directory: Path, destination: Path) -> dict[str, str]:
    root = directory.parent.parent
    return {
        "destination": destination.relative_to(root).as_posix(),
        "build": fingerprint([root / MARKER, root / "inputs.json"], contents=True),
        "files": _files(directory),
    }


def stale(directory: Path, reason: str) -> ValueError:
    return ValueError(
        f"{directory}: {reason}. Move the affected output and its unfinished work aside "
        "or run context rebuild with a fresh --suffix."
    )


def fingerprint(paths: Iterable[Path], *, contents: bool = False, base: Path | None = None) -> str:
    """Hash small definitions by content. For multi-GB tables, use file metadata,
    including the change time so replacing a file with its timestamp preserved counts."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        name = path.relative_to(base) if base else path.absolute()
        try:
            if contents:
                value = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                stat = path.stat()
                value = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        except FileNotFoundError:
            value = None
        digest.update(json.dumps([str(name), value]).encode())
    return digest.hexdigest()


def write_record(path: Path, record: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


def read_record(path: Path) -> dict:
    try:
        record = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise stale(path.parent, f"missing or invalid {path.name}") from error
    if not isinstance(record, dict):
        raise stale(path.parent, f"invalid {path.name}")
    return record


def _check_inputs(directory: Path, inputs: dict[str, str], saved: dict) -> None:
    if saved.get("inputs") == inputs:
        return
    previous = saved.get("inputs")
    if not isinstance(previous, dict):
        raise stale(directory, "missing rebuild inputs")
    changed = sorted(
        name for name in inputs.keys() | previous.keys() if previous.get(name) != inputs.get(name)
    )
    raise stale(directory, f"changed rebuild inputs ({', '.join(changed)})")


def _files(directory: Path) -> str:
    paths = (path for path in directory.rglob("*") if path.is_file() and path != directory / MARKER)
    return fingerprint(paths, base=directory)
