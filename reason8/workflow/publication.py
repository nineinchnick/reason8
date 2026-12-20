"""Publish an isolated candidate step only after all of its commands finish."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from reason8.context.rebuild_cache import fingerprint, read_record, write_record
from reason8.workflow import checkout, steps
from reason8.workflow.product import Product
from reason8.workflow.records import Action, Decision
from reason8.workflow.steps import Step


def declared(
    product: Product,
    *,
    root: Path,
    previous: dict[str, Step],
    options: tuple[str, ...],
    reuse_across_code_changes: bool = False,
) -> Step:
    output = root / product.name
    for dependency in product.depends:
        if dependency not in previous:
            raise ValueError(f"{product.name} requires {dependency} earlier in the workflow")
    dependencies = {name: previous[name].record for name in product.depends}
    reads = {
        "command": tuple(map(str, product.commands)),
        "code": ("the Git checkout",),
        "inputs": product.inputs,
        **{name: (record,) for name, record in dependencies.items()},
    }

    def fingerprints() -> dict[str, str]:
        return {
            "command": digest((product.commands, product.required)),
            "code": checkout.input_identity(),
            "inputs": fingerprint(_files(product.inputs)),
            **{name: fingerprint([record], contents=True) for name, record in dependencies.items()},
        }

    return Step(
        name=product.name,
        command=("workflow", "run-step", product.name, *options),
        reads=reads,
        writes=(output,),
        upstream={name: name for name in dependencies},
        fingerprints=fingerprints,
        building_in=_building(output),
        measured=product.measured,
        product=product,
        reuse_across_code_changes=reuse_across_code_changes,
        in_the_way=lambda: check_candidate_paths(output, product),
    )


def check_candidate_paths(output: Path, product: Product) -> Decision | None:
    for directory in (output.parent.parent, output.parent):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            return Decision(Action.REFUSE, f"expected a candidate directory at {directory}")
    owner = _owner(output)
    if owner.is_symlink() or (owner.exists() and not owner.is_file()):
        return Decision(Action.REFUSE, f"unrecognized work marker {owner}")
    marker = {}
    if owner.exists():
        try:
            marker = read_record(owner)
        except ValueError as error:
            return Decision(Action.REFUSE, str(error))
        if marker.get("product") != product.name or not isinstance(marker.get("expected"), str):
            return Decision(Action.REFUSE, f"unrecognized work marker {owner}")
    for path in product.inputs:
        if not path.exists():
            return Decision(Action.REFUSE, f"missing input {path}")
    published = False
    for path in (output, _previous(output), _building(output)):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            return Decision(Action.REFUSE, f"expected a candidate directory at {path}")
        if not path.exists():
            continue
        if path == _building(output):
            if not _owner(output).is_file():
                return Decision(Action.REFUSE, f"unrecognized work folder {path}")
            continue
        # A stop during backup cleanup can leave just part of the old
        # directory. Only the matching publication marker permits cleanup.
        if path == _previous(output) and published and not _building(output).exists():
            continue
        try:
            record = read_record(path / steps.RECORD)
        except ValueError as error:
            return Decision(Action.REFUSE, str(error))
        if (
            record.get("product") != product.name
            or not isinstance(record.get("inputs"), dict)
            or not isinstance(record.get("files"), str)
        ):
            return Decision(Action.REFUSE, f"no completion record for {path}")
        if path == output:
            published = marker.get("expected") == digest(record["inputs"])
    return None


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def build_and_publish(step: Step, expected: str) -> bool:
    product = step.product
    if product is None:
        raise ValueError(f"{step.name} is not a candidate product")
    output = step.output
    if refused := check_candidate_paths(output, product):
        raise ValueError(refused.reason)
    inputs = steps.fingerprints_of(step)
    if digest(inputs) != expected:
        raise ValueError(f"inputs changed before {step.name} started")
    previous = _previous(output)
    if previous.exists() and not output.exists():
        previous.rename(output)
    if previous.exists():
        shutil.rmtree(previous)
    if steps.reuse_or_run(step, inputs).action is Action.REUSE:
        finish_publication(step)
        return True

    work = step.work
    owner = _owner(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    resume = (
        product.resume_from is not None
        and (work / product.resume_from).exists()
        and read_record(owner)["expected"] == expected
    )
    if not resume:
        if work.exists():
            shutil.rmtree(work)
        write_record(owner, {"product": product.name, "expected": expected})
        work.mkdir()
    for command in product.commands:
        result = subprocess.run([sys.executable, "-m", *command], check=False, close_fds=False)
        if result.returncode:
            return False
    for name in product.required:
        path = work / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"{step.name} did not write {path}")
    if inputs != steps.fingerprints_of(step):
        raise ValueError(f"inputs changed while building {step.name}")
    write_record(
        work / steps.RECORD,
        {"product": product.name, "inputs": inputs, "files": steps.output_files(work)},
    )
    if output.exists():
        output.rename(previous)
    work.rename(output)
    finish_publication(step)
    return True


def finish_publication(step: Step) -> None:
    # A stop after the final rename leaves a reusable output and its backup.
    if step.work.exists():
        return
    previous = _previous(step.output)
    if previous.exists():
        shutil.rmtree(previous)
    _owner(step.output).unlink(missing_ok=True)


def _files(paths: list[Path] | tuple[Path, ...]):
    for path in paths:
        if path.is_dir():
            yield from (
                file
                for file in path.rglob("*")
                if file.is_file() and "__pycache__" not in file.parts
            )
        else:
            yield path


def _building(output: Path) -> Path:
    return output.with_name(output.name + ".building")


def _owner(output: Path) -> Path:
    return output.with_name(output.name + ".started")


def _previous(output: Path) -> Path:
    return output.with_name(output.name + ".previous")
