"""Report how well the saved models learned from replays, without running training."""

import argparse
import json
import math
import pickle
import sys
from pathlib import Path


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--policy", type=Path, action="append", default=[], help="builder .pt file, once per stage"
    )
    parser.add_argument("--army", type=Path, help="army training history JSON or its directory")
    parser.add_argument("--retreat", type=Path, help="retreat_report.json or its directory")
    parser.add_argument("--out", type=Path, required=True, help="write the Markdown report here")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run(parser.parse_args(argv))


def run(args: argparse.Namespace) -> int:
    inputs = [(path, _policy) for path in args.policy]
    if args.army:
        inputs.append((_file(args.army, "history.json", "training_history.json"), _army))
    if args.retreat:
        inputs.append((_file(args.retreat, "retreat_report.json"), _retreat))
    if not inputs:
        print("Supply at least one of --policy, --army or --retreat.", file=sys.stderr)
        return 1

    sections = [
        "# Training health",
        "Lower error means closer predictions on replays. Held-out games are games the model "
        "did not train on. The gap is held-out minus training error at the end of training. "
        "A fall at the last check alone cannot tell us how the bot will play or whether more "
        "training would help.",
        "Parameters are numbers the model learns. Counts describe each run. These files alone "
        "cannot establish which other model sizes or training lengths were tried.",
    ]
    for path, read in inputs:
        try:
            if args.out.exists() and path.samefile(args.out):
                raise ValueError("the report would overwrite its input")
            sections.append(read(path))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            pickle.UnpicklingError,
            EOFError,
            RuntimeError,
        ) as error:
            print(f"Cannot read training results from {path}: {error}", file=sys.stderr)
            return 1
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n\n".join(sections) + "\n")
    except OSError as error:
        print(f"Cannot write training report to {args.out}: {error}", file=sys.stderr)
        return 1
    return 0


def _file(path: Path, name: str, shipped: str | None = None) -> Path:
    if not path.is_dir():
        return path
    if shipped and not (path / name).exists() and (path / shipped).is_file():
        return path / shipped
    return path / name


def _policy(path: Path) -> str:
    import torch

    # The trainer saves torch.__version__ as a TorchVersion subclass of str.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        model = torch.load(path, weights_only=True, map_location="meta")
    match model:
        case {"format": "reason8.neural-policy/1", "training": dict(training)}:
            # The first trainer saved the final weights even when an earlier check was better.
            kept = training.get("steps")
        case {"format": "reason8.neural-policy/2", "training": dict(training)}:
            kept = training.get("kept_step")
        case _:
            raise ValueError("expected a finished builder policy")
    _check_finite(training, "training")
    history = training.get("history", [])
    final, previous = _last_checks(history, training.get("steps"), "step")
    config = model.get("config", {})
    lines = [
        f"## Builder orders - `{model.get('name', path.stem)}`",
        _steps(kept, training.get("steps")),
        _size(model.get("samples", {}).get("train_samples"), training.get("weights")),
        "Training error averages groups of examples as the model learns between checks. "
        "This makes any gap approximate.",
    ]
    train = final.get("train", {})
    if model["format"] == "reason8.neural-policy/1" and _short_interval(history):
        train = {}
        lines.append(
            "The old trainer counted a short final interval as a full one. "
            "We omit its understated training error."
        )
    for key, label in (("what", "Which order to give"), ("leave", "When to leave a unit alone")):
        if key == "leave" and not any(
            key in row.get("validation", {}) or key in row.get("train", {}) for row in history
        ):
            continue
        weighted = config.get("outcome_weights", False) or (
            key == "what" and config.get("action_weights", False)
        )
        lines.append(
            _errors(
                label,
                train=train.get(key),
                held=final.get("validation", {}).get(key),
                previous=previous.get("validation", {}).get(key),
                weighted=weighted,
            )
        )
    return "\n\n".join(lines)


def _short_interval(history: list[dict]) -> bool:
    if len(history) < 2:
        return False
    first, previous, last = (row.get("step") for row in (history[0], history[-2], history[-1]))
    return None not in (first, previous, last) and last - previous < first


def _army(path: Path) -> str:
    run = json.loads(path.read_text())
    settings, history = run["settings"], run["history"]
    _check_finite(run, "army")
    final, previous = _last_checks(history, settings.get("steps"), "steps")
    steps = settings.get("steps", final.get("steps"))
    moments = settings.get("train_moments")
    late = settings.get("late_moments", 0)
    lines = [
        "## Army placement",
        _steps(steps, steps),
        _size(moments + late if moments is not None else None, settings.get("parameters")),
    ]
    if late:
        lines.append(f"The training pool includes {late:,} late moments. The checks exclude them.")
    for key, view in (("visible", "shown"), ("hidden", "hidden")):
        lines.append(
            _errors(
                f"With the player's army positions {view}",
                train=final.get(f"train_{key}"),
                held=final.get(f"heldout_{key}"),
                previous=previous.get(f"heldout_{key}"),
            )
        )
    return "\n\n".join(lines)


def _retreat(path: Path) -> str:
    report = json.loads(path.read_text())
    _check_finite(report, "retreat")
    depth = report["chosen_depth"]
    chosen = report[f"depth {depth}"]
    rounds = chosen.get("rounds")
    depths = [key.removeprefix("depth ") for key in report if key.startswith("depth ")]
    return "\n\n".join(
        [
            "## Retreat after a hit",
            f"The trainer tried tree depths {', '.join(depths)}. It chose depth {depth} and kept "
            f"all {_number(rounds)} rounds. Lowest held-out error at round "
            f"{_number(chosen.get('best_round'))}.",
            _size(
                report.get("rows", {}).get("train_stayed"), chosen.get("nodes"), unit="tree node"
            ),
            _errors(
                "Risk of dying after staying",
                train=chosen.get("train_loss_end"),
                held=chosen.get("held_out_loss_end"),
                gain=chosen.get("held_out_gain_last_100_rounds"),
                interval="over the last 100 rounds",
            ),
        ]
    )


def _last_checks(history: list[dict], steps: int | None, key: str) -> tuple[dict, dict]:
    if not history:
        return {}, {}
    if steps is not None and history[-1].get(key, steps) != steps:
        raise ValueError("the last check does not match the final training step")
    return history[-1], history[-2] if len(history) > 1 else {}


def _steps(kept: int | None, final: int | None) -> str:
    return f"Kept step {_number(kept)}. Training ended at step {_number(final)}."


def _size(examples: int | None, size: int | None, *, unit: str = "parameter") -> str:
    counts = f"{_number(examples)} training examples and {_number(size)} {unit}s."
    if examples is None or not size:
        return counts
    return f"{counts} That gives {examples / size:,.3g} examples per {unit}."


def _number(value: int | float | None) -> str:
    if value is None:
        return "unknown"
    return f"{value:,}" if isinstance(value, int) else f"{value:.6g}"


def _errors(
    label: str,
    *,
    train: float | None,
    held: float | None,
    previous: float | None = None,
    weighted: bool = False,
    gain: float | None = None,
    interval: str = "since the previous check",
) -> str:
    if previous is not None and held is not None:
        gain = previous - held
    if gain is None:
        trend = "The change in held-out error is unknown."
    elif gain == 0:
        trend = f"Held-out error stayed level {interval} at the recorded precision."
    else:
        direction = "fell" if gain > 0 else "rose"
        trend = f"Held-out error {direction} by {abs(gain):.6g} {interval}."
    if weighted:
        gap = "The gap is not comparable because training weighted the examples differently."
    elif train is None or held is None:
        gap = "The gap is unknown."
    else:
        gap = f"Gap {held - train:+.6g}."
    return (
        f"**{label}**. {trend} Final training error {_number(train)}, "
        f"held-out error {_number(held)}. {gap}"
    )


def _check_finite(value: object, field: str) -> None:
    match value:
        case dict():
            for key, child in value.items():
                _check_finite(child, f"{field}.{key}")
        case list():
            for index, child in enumerate(value):
                _check_finite(child, f"{field}[{index}]")
        case float() if not math.isfinite(value):
            raise ValueError(f"nonfinite value in {field}")


if __name__ == "__main__":
    sys.exit(main())
