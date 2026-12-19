"""Records the run writes anew instead of building their steps again.

A step's record is renewed when its output is complete and every input that changed
counts as the same: the step declares why for that input (`Step.still_the_same`, such as a
uv.lock that only gained packages, or code whose comparison found the same rows), or the
input is the record of an earlier step that was renewed so. A changed input that counts as
the same only once it is compared makes the plan ask for the comparison first. A renewed
record keeps under ``previous`` the fingerprints of the records it replaced, which is how a
later step's record, made from the earlier one, is known to hold the same thing. The plan
only asks (`check`); the run renews (`renew`), under its lock.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from reason8.context.rebuild_cache import fingerprint, read_record
from reason8.workflow.records import Action, Decision
from reason8.workflow.steps import NotCompared, NotTheSame, Step


@dataclass(frozen=True)
class Renewal:
    """What a step's record allows: renewing it, or not, with a `note` for the plan on a
    changed input the step declared it can tell about; neither when nothing changed or
    the record is not complete."""

    decision: Decision | None = None
    note: str | None = None


def check(
    step: Step,
    inputs: dict[str, str],
    decisions: Mapping[str, Decision],
    by_name: Mapping[str, Step],
) -> Renewal:
    """Whether `step`'s record is renewed for its current `inputs`. `decisions` holds what
    the plan decided for the steps before it: a record the run renews first counts as
    renewed, so that the plan says beforehand what the run will do."""
    record = _complete_record(step)
    if record is None:
        return Renewal()
    recorded = record["inputs"]
    changed = sorted(
        name for name in inputs.keys() | recorded.keys() if inputs.get(name) != recorded.get(name)
    )
    reasons = []
    pending = []
    for name in changed:
        if name not in step.still_the_same or name not in inputs:
            continue
        try:
            why = step.still_the_same[name](recorded.get(name), inputs[name])
        except NotTheSame as error:
            return Renewal(note=f"not renewed: {name} changed: {error}")
        except NotCompared as error:
            pending.append(f"{name} changed: {error}")
            continue
        reasons.append(f"{name} changed, but {why}")
    others = []
    for name in changed:
        if name in step.still_the_same and name in inputs:
            continue
        before = step.upstream.get(name)
        if before is not None and _was_renewed(recorded.get(name), by_name[before]):
            reasons.append(f"{name} is the {by_name[before].title}'s record, renewed")
            continue
        others.append(name)
    if others:
        if not reasons and not pending:
            return Renewal()
        blocked = f"not renewed, as {', '.join(others)} changed too"
        return Renewal(note="; ".join([*reasons, blocked]))
    if pending:
        return Renewal(decision=Decision(Action.COMPARE, "; ".join([*reasons, *pending])))
    for name, before in step.upstream.items():
        upstream = decisions.get(before)
        if name not in changed and upstream is not None and upstream.action is Action.RENEW:
            reasons.append(f"{name} is the {by_name[before].title}'s record, renewed first")
    if not reasons:
        return Renewal()
    reason = "; ".join(reasons) + "; the run renews the record and rebuilds nothing"
    return Renewal(decision=Decision(Action.RENEW, reason))


def renew(step: Step, inputs: dict[str, str]) -> None:
    """Writes `step`'s record with its current `inputs` and the same files, keeping under
    ``previous`` the fingerprint of the record it replaces, as a later step's record
    fingerprints it."""
    record = _complete_record(step)
    if record is None:
        raise ValueError(f"{step.record}: no complete record to renew")
    previous = [*record.get("previous", []), fingerprint([step.record], contents=True)]
    renewed = {"inputs": inputs, "files": record["files"], "previous": previous}
    # beside the output, not in it: a copy left in it by a kill would change its files
    temporary = step.output.with_name(f".{step.output.name}.{step.record.name}.renewed")
    temporary.write_text(json.dumps(renewed, indent=2) + "\n")
    temporary.replace(step.record)


def _was_renewed(recorded: str | None, before: Step) -> bool:
    """Whether the earlier step's record that a later record holds as `recorded` is one a
    renewal replaced."""
    record = _complete_record(before)
    return record is not None and recorded in record.get("previous", [])


def _complete_record(step: Step) -> dict | None:
    """The step's record when it says the step is complete and its files are as it says,
    with no build of it unfinished."""
    if step.building_in is not None and step.building_in.exists():
        return None
    try:
        record = read_record(step.record)
    except OSError, ValueError:
        return None
    if "files" not in record or not isinstance(record.get("inputs"), dict):
        return None
    previous = record.get("previous", [])
    if not isinstance(previous, list) or not all(isinstance(item, str) for item in previous):
        return None
    try:
        files = step.recorded_files()
    except OSError:
        return None
    return record if record["files"] == files else None
