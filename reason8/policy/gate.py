"""Compare builder policies on held-out steps before spending time on games.

Every step of the split is read once, with every model on the same steps. For the step's
first order, given what the builder can do (ADR 0007), the gate measures

- the log-loss and top-1 of the player's answer to 10:00, to 20:00 and after 20:00;
- the share of its probability a model gives to a group of answers (`RATES`), averaged
  over the builders that can choose among them, beside how often players gave them;

for all steps, and for Armada's and Cortex's apart. `Limits` says how far a candidate may be
from the baseline (the policy the bot plays) and from the anchor (the model it was fine-tuned
from). A model that passes is worth playing, not better: one whose early wind, energy and
extractors were all within 0.6 points of the shipped model's still finished 24% fewer wind
turbines in games.

A model trained on other samples is compared by names: its own inputs, unit types and answers
are looked up in these samples (`translation`). The loss and top-1 are then taken over the
answers every model has, so that a model is not marked down for one the others cannot give.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import enum
import json
import math
import pickle
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
lazy import torch

from reason8 import markdown
from reason8.bot.shipped_models import load_shipped_models
from reason8.context import builders, sample_lock
from reason8.context.entities import RADAR_BLIP
from reason8.context.factory_state import STAY_IDLE
from reason8.models.ngram import models_dir
from reason8.policy import samples
from reason8.replays.replay import GAME_SPEED
lazy from reason8.policy import export, network, training

FORMAT = "reason8.policy-gate/1"
BATCH = 2048
PLAYERS = "players"

EARLY, OPENING_AND_MIDDLE, LATE = "0-10m", "0-20m", ">20m"
#: The frames of each window: after the first, up to and including the second.
WINDOWS = {
    EARLY: (-math.inf, 10 * 60 * GAME_SPEED),
    OPENING_AND_MIDDLE: (-math.inf, 20 * 60 * GAME_SPEED),
    LATE: (20 * 60 * GAME_SPEED, math.inf),
}
EVERYONE = "all"
#: Legion's steps count among all of them only: few games have it.
FACTIONS = (EVERYONE, "Armada", "Cortex")
SLICES = [(window, faction) for window in WINDOWS for faction in FACTIONS]

T1_CONSTRUCTORS = ("armck", "armca", "armcv", "corck", "corca", "corcv")
T2_CONSTRUCTORS = ("armack", "armaca", "armacv", "corack", "coraca", "coracv")
#: The builders a rate is averaged over, by unit; factories are told by the samples' own kind.
BUILDERS = {
    "t1_builders": (*T1_CONSTRUCTORS, "armcom", "corcom"),
    "t1_constructors": T1_CONSTRUCTORS,
    "t2_constructors": T2_CONSTRUCTORS,
}
FACTORIES = "factories"
BUILDER_GROUPS = (*BUILDERS, FACTORIES)


@dataclass(frozen=True)
class Rate:
    """The probability given to any of `answers`, averaged over the steps of `builders`."""

    label: str
    builders: str
    answers: tuple[str, ...]


WIND = ("armwin", "corwin")
SOLAR = ("armsolar", "corsolar", "armadvsol", "coradvsol")
GEOTHERMAL = ("armgeo", "corgeo")
FUSION = ("armfus", "corfus")
ADVANCED_FUSION = ("armafus", "corafus")
ADVANCED_GEOTHERMAL = ("armageo", "corageo")
RATES = {
    "early_extractors": Rate("mex", "t1_builders", ("armmex", "cormex")),
    "wind": Rate("wind", "t1_builders", WIND),
    "solar": Rate("solar", "t1_builders", SOLAR),
    "geothermal": Rate("geo", "t1_builders", GEOTHERMAL),
    "early_energy": Rate(
        "early energy", "t1_builders", (*WIND, *SOLAR, *GEOTHERMAL, "armtide", "cortide")
    ),
    "t2_extractors": Rate("T2 mex", "t2_constructors", ("armmoho", "cormoho")),
    "fusion": Rate("fusion", "t2_constructors", FUSION),
    "advanced_fusion": Rate("adv. fusion", "t2_constructors", ADVANCED_FUSION),
    "advanced_geothermal": Rate("adv. geo", "t2_constructors", ADVANCED_GEOTHERMAL),
    "t2_energy": Rate(
        "T2 energy", "t2_constructors", (*FUSION, *ADVANCED_FUSION, *ADVANCED_GEOTHERMAL)
    ),
    "gantries": Rate("T3 gantry", "t2_constructors", ("armshltx", "corgant")),
    "t1_factories": Rate(
        "T1 factory",
        "t1_constructors",
        ("armlab", "armvp", "armap", "corlab", "corvp", "corap"),
    ),
    "stay_idle": Rate("stay idle", FACTORIES, (STAY_IDLE,)),
}
EARLY_RATES = ("early_extractors", "wind", "solar", "geothermal", "early_energy")
LATE_RATES = tuple(name for name in RATES if name not in EARLY_RATES)


def _limit(default: float, text: str) -> Any:
    return field(default=default, metadata={"help": text})


@dataclass(frozen=True, kw_only=True)
class Limits:
    """How far a candidate may be from its references. The defaults come from four Stage 2
    trainings compared on policy_samples_v4's test split and played on 2026-12-23. They pass
    the one that kept its early economy in games. The other three moved early extractors by
    0.6 to 5.6 points, and in games built less wind and solar."""

    max_loss_increase: float = _limit(
        0.03, "most log-loss (nats) a candidate may add to 20:00 over the anchor"
    )
    max_early_wind_drift: float = _limit(
        0.3, "most points the probability of wind to 10:00 may move from the baseline"
    )
    max_early_energy_drift: float = _limit(
        0.5, "most points the probability of any early energy to 10:00 may move"
    )
    max_early_extractor_drift: float = _limit(
        0.5, "most points the probability of T1 extractors to 10:00 may move"
    )
    min_late_t2_extractor_ratio: float = _limit(
        0.9, "least share of the baseline's T2 extractor probability kept after 20:00"
    )
    min_late_t2_energy_ratio: float = _limit(
        0.9, "least share of the baseline's T2 energy probability kept after 20:00"
    )
    min_late_gantry_ratio: float = _limit(
        0.9, "least share of the baseline's T3 gantry probability kept after 20:00"
    )
    max_late_t1_factory_ratio: float = _limit(
        1.1, "most T1 factory probability after 20:00, as a multiple of the baseline's"
    )

    def options(self) -> list[str]:
        """The command line that gives these limits."""
        return [f"{_flag(entry)}={getattr(self, entry.name)}" for entry in dataclasses.fields(self)]


def add_arguments(parser: argparse.ArgumentParser, *, anchor: str) -> None:
    """The gate's options besides the models and samples; `anchor` tells its default."""
    parser.add_argument(
        "--baseline",
        type=Path,
        default=shipped_policy(),
        help="the policy the rates are compared with (default: the shipped one)",
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        default=None,
        help=f"the model the loss is compared with (default: {anchor})",
    )
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument(
        "--limit-parts",
        type=_count,
        default=None,
        help="only this many chunks of the split, for a quick look",
    )
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    group = parser.add_argument_group("limits", "a candidate past any of them fails (exit code 1)")
    for entry in dataclasses.fields(Limits):
        group.add_argument(
            _flag(entry),
            type=_limit_value,
            default=entry.default,
            help=f"{entry.metadata['help']} (default: {entry.default})",
        )


def limits_from(args: argparse.Namespace) -> Limits:
    return Limits(**{entry.name: getattr(args, entry.name) for entry in dataclasses.fields(Limits)})


def _flag(entry: dataclasses.Field) -> str:
    return "--" + entry.name.replace("_", "-")


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a number from 1 up")
    return value


def _limit_value(text: str) -> float:
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"{text} is not a number from 0 up")
    return value


@dataclass(frozen=True, kw_only=True)
class Check:
    """One limit held against one slice of the steps. `change` is None, and the check fails,
    when the slice has no step to measure it on."""

    candidate: str
    reference: str
    measure: str
    window: str
    faction: str
    value: float | None
    reference_value: float | None
    change: float | None
    limit: float
    passed: bool


def shipped_policy() -> Path:
    """The checkpoint of the policy `reason8 bot build` installs."""
    return models_dir() / f"{load_shipped_models().policy}.pt"


def run_command(args: argparse.Namespace) -> int:
    """0 when every candidate passes, 1 when one does not, 2 when they cannot be compared."""
    try:
        document = run(
            args.candidates,
            args.baseline,
            args.anchor,
            args.samples,
            split=args.split,
            limits=limits_from(args),
            limit_parts=args.limit_parts,
            device=args.device,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    text = report(document)
    print(text)
    for path, content in ((args.json, json.dumps(document, indent=1)), (args.out, text)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content + "\n")
    return 0 if document["passed"] else 1


def run(
    candidates: Sequence[Path],
    baseline: Path,
    anchor: Path | None,
    directory: Path,
    *,
    split: str = "validation",
    limits: Limits | None = None,
    limit_parts: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Compare the `candidates` with the `baseline`, and their loss with the `anchor`'s (the
    baseline's without one), on a split of the samples in `directory`: the measures of every
    model and the checks, as `report` prints them."""
    limits = limits or Limits()
    references = [baseline] if anchor is None else [baseline, anchor]
    names = _names([*references, *candidates])
    judged = list(dict.fromkeys(names[path.resolve()] for path in candidates))
    with sample_lock.reading(directory):
        manifest = _manifest(directory)
        found = training.parts_of(directory, split) if (directory / split).is_dir() else []
        parts = [part for part in found if samples.complete(part)][:limit_parts]
        if not parts:
            raise ValueError(f"{directory} has no finished chunk of the {split} split")
        paths = {name: path for path, name in names.items()}
        measured = measure(paths, manifest, parts, torch.device(device))
    checks = [
        check
        for candidate in judged
        for check in judge(
            measured,
            candidate,
            names[baseline.resolve()],
            names[references[-1].resolve()],
            limits,
        )
    ]
    return {
        "format": FORMAT,
        "samples": {"directory": str(directory), "built_at": manifest["built_at"]},
        "split": split,
        "parts": len(parts),
        "models": {name: str(path) for name, path in paths.items()},
        "candidates": judged,
        "baseline": names[baseline.resolve()],
        "anchor": None if anchor is None else names[anchor.resolve()],
        "limits": {name: _json_number(value) for name, value in dataclasses.asdict(limits).items()},
        "measures": measured,
        "checks": [
            dataclasses.asdict(check) | {"limit": _json_number(check.limit)} for check in checks
        ],
        "passed": all(check.passed for check in checks),
    }


def check_models(paths: Sequence[Path], directory: Path) -> None:
    """Raise `ValueError` when a model cannot be compared on the samples in `directory`."""
    names = {name: path for path, name in _names(paths).items()}
    _load(names, _manifest(directory), torch.device("cpu"))


def _manifest(directory: Path) -> dict[str, Any]:
    path = directory / "manifest.json"
    if not path.is_file():
        raise ValueError(f"no finished samples at {directory}")
    return json.loads(path.read_text())


def _json_number(value: float) -> float | None:
    """JSON has no infinity, the limit that turns a check off."""
    return value if math.isfinite(value) else None


def _names(paths: Sequence[Path]) -> dict[Path, str]:
    """A name for each file: its own, or with its folder where two share one."""
    files = list(dict.fromkeys(path.resolve() for path in paths))
    stems = [path.stem for path in files]
    names = {
        path: path.stem if stems.count(path.stem) == 1 else f"{path.parent.name}/{path.stem}"
        for path in files
    }
    if len(set(names.values())) < len(files) or PLAYERS in names.values():
        names = {path: str(path.with_suffix("")) for path in files}
    return names


# --- measuring


def measure(
    paths: Mapping[str, Path],
    manifest: Mapping[str, Any],
    parts: Sequence[Path],
    device: torch.device,
) -> dict[str, Any]:
    """The measures of each model by window and faction, with the players' own rates."""
    models, translations = _load(paths, manifest, device)
    shared = torch.stack([entry.answers >= 0 for entry in translations.values()]).all(0)
    masks = training.mask_table(manifest, device)
    slices = _Slices(manifest["inputs"])
    groups = _answer_groups(manifest["inputs"]["answers"], device)
    tallies = {name: _Tally() for name in (PLAYERS, *models)}
    arrays = training.array_names(
        any(model.shape.use_entities for model in models.values()),
        any(model.shape.use_strategy for model in models.values()),
    )
    arrays = [name for name in arrays if name not in training.ORDERS]
    arrays += ["orders_what", "frame", "builder_kind"]
    with torch.no_grad(), _full_precision(device):
        for cpu in _first_orders(parts, arrays):
            truth = cpu.pop("answer").long()
            members = slices.members(cpu)
            for tally in tallies.values():
                tally.count(members)
            batch = training.with_strategy_kept(training.to_device(cpu, device), 1.0, 1.0)
            truth = truth.to(device)
            allowed = masks[batch["mask"].long()]
            # the player's answer counts, as in training, even where the mask lacks it
            allowed = allowed.scatter(1, truth.unsqueeze(1), True)
            given = torch.nn.functional.one_hot(truth, allowed.shape[1]).float()
            tallies[PLAYERS].add_rates(members, given @ groups)
            for name, model in models.items():
                logits = _answer_logits(model, translations[name], batch)
                probabilities = torch.softmax(
                    logits.masked_fill(~allowed, network.NEGATIVE), dim=-1
                )
                tallies[name].add_rates(members, probabilities @ groups)
                # NEGATIVE keeps the softmax finite where a model has none of the answers
                scored = torch.log_softmax(
                    logits.masked_fill(~(allowed & shared), network.NEGATIVE), dim=-1
                )
                tallies[name].add_answers(
                    members,
                    loss=-scored.gather(1, truth.unsqueeze(1)).squeeze(1),
                    right=scored.argmax(1) == truth,
                    known=shared[truth],
                    gantry=groups[truth, list(RATES).index("gantries")] > 0,
                )
    answers = manifest["inputs"]["answers"]
    given_by = {name: entry.answers.cpu().numpy() >= 0 for name, entry in translations.items()}
    given_by[PLAYERS] = np.ones(len(answers), bool)
    return {
        name: tally.document(_lacking(given_by[name], answers)) for name, tally in tallies.items()
    }


@contextlib.contextmanager
def _full_precision(device: torch.device) -> Iterator[None]:
    """Float32 on every device, as the bot evaluates a policy. Training's bfloat16 moves the
    rates by several hundredths of a point, enough to change the verdict near a limit."""
    matmul_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(matmul_precision)


def _load(
    paths: Mapping[str, Path], manifest: Mapping[str, Any], device: torch.device
) -> tuple[dict[str, network.Policy], dict[str, Translation]]:
    """Each model, and how it reads the samples of `manifest`."""
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"no model at {', '.join(missing)}")
    loaded = {name: _load_policy(path, device) for name, path in paths.items()}
    trained_with = own_inputs(paths, loaded, manifest)
    models = {name: model for name, (model, _) in loaded.items()}
    return models, {
        name: translation(name, model.shape, trained_with[name], manifest["inputs"], device)
        for name, model in models.items()
    }


def _load_policy(path: Path, device: torch.device) -> tuple[network.Policy, Mapping[str, Any]]:
    try:
        return training.load(path, device)
    except (EOFError, KeyError, RuntimeError, TypeError, pickle.UnpicklingError) as error:
        raise ValueError(f"{path} is damaged or not a trained policy: {error}") from error


def _first_orders(
    parts: Sequence[Path], arrays: Sequence[str]
) -> Iterator[dict[str, torch.Tensor]]:
    """The samples in batches, with the player's first answer as ``answer`` and an empty
    batch of one order: the first order is decided before any other is known."""
    generator = np.random.default_rng(0)
    for batch in training.batches(parts, arrays, BATCH, generator, 1, shuffle=False):
        answer = batch["orders_what"][:, 0]
        given = answer >= 0
        found = {name: tensor[given] for name, tensor in batch.items()}
        found["answer"] = answer[given]
        for name in ("orders_what", "orders_dx", "orders_dz", "orders_has_place"):
            found[name] = torch.zeros((int(given.sum()), 1), dtype=torch.int16)
        yield found


def _answer_logits(
    model: network.Policy, translated: Translation, batch: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """The logits of the first order, in the order of the samples' answers."""
    own = translated.batch(batch)
    torso, _ = model.encode(own)
    state, _ = model.orders(torso, own)
    logits = model.what(state)[:, 0].float()
    found = logits[:, translated.answers.clamp(min=0)]
    return found.masked_fill(translated.answers < 0, network.NEGATIVE)


def _answer_groups(answers: Sequence[str], device: torch.device) -> torch.Tensor:
    """Which of the samples' `answers` (rows) each rate counts (columns)."""
    table = [[float(answer in rate.answers) for rate in RATES.values()] for answer in answers]
    return torch.tensor(table, device=device)


def _lacking(given: np.ndarray, answers: Sequence[str]) -> frozenset[str]:
    """The rates none of whose answers are among the `given` of the samples' `answers`."""
    known = {answers[index] for index in np.flatnonzero(given)}
    return frozenset(name for name, rate in RATES.items() if known.isdisjoint(rate.answers))


class _Slices:
    """Which slices of `SLICES` and which of `BUILDER_GROUPS` each step belongs to."""

    def __init__(self, inputs: Mapping[str, Any]) -> None:
        self.column = list(inputs["categorical"]).index("faction")
        self.factions = inputs["categorical"]["faction"]
        # builders with the same choices share a row, whatever the game version
        rows = [(key.split("|")[-1], row) for key, row in inputs["mask_index"].items()]
        self.rows = {
            group: np.unique([row for unit, row in rows if unit in units]).astype(np.int64)
            for group, units in BUILDERS.items()
        }

    def members(self, batch: Mapping[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
        frame = batch["frame"].numpy()
        faction = batch["categorical"][:, self.column].numpy()
        mask = batch["mask"].numpy()
        inside = [
            (frame > first) & (frame <= last) & (name == EVERYONE or faction == self._code(name))
            for first, last in WINDOWS.values()
            for name in FACTIONS
        ]
        factory = samples.BUILDER_KINDS.index(builders.FACTORY)
        kinds = [np.isin(mask, self.rows[group]) for group in BUILDERS]
        kinds.append(batch["builder_kind"].numpy() == factory)
        return np.stack(inside, 1).astype(np.float64), np.stack(kinds, 1).astype(np.float64)

    def _code(self, faction: str) -> int:
        return self.factions.index(faction) if faction in self.factions else -1


class _Tally:
    """Sums over the steps of each slice, for one model."""

    def __init__(self) -> None:
        self.steps = np.zeros(len(SLICES))
        self.builder_steps = np.zeros((len(SLICES), len(BUILDER_GROUPS)))
        self.rates = np.zeros((len(SLICES), len(RATES)))
        self.scored = np.zeros(len(SLICES))
        self.loss = np.zeros(len(SLICES))
        self.right = np.zeros(len(SLICES))
        self.gantries = np.zeros(len(SLICES))
        self.gantries_right = np.zeros(len(SLICES))
        self.group = [BUILDER_GROUPS.index(rate.builders) for rate in RATES.values()]

    def count(self, members: tuple[np.ndarray, np.ndarray]) -> None:
        inside, kinds = members
        self.steps += inside.sum(0)
        self.builder_steps += inside.T @ kinds

    def add_rates(self, members: tuple[np.ndarray, np.ndarray], given: torch.Tensor) -> None:
        inside, kinds = members
        self.rates += inside.T @ (given.double().cpu().numpy() * kinds[:, self.group])

    def add_answers(
        self,
        members: tuple[np.ndarray, np.ndarray],
        *,
        loss: torch.Tensor,
        right: torch.Tensor,
        known: torch.Tensor,
        gantry: torch.Tensor,
    ) -> None:
        inside, kinds = members
        scored = known.cpu().numpy()
        hit = right.cpu().numpy() & scored
        built = gantry.cpu().numpy() * kinds[:, BUILDER_GROUPS.index("t2_constructors")]
        self.scored += scored @ inside
        self.loss += np.where(scored, loss.double().cpu().numpy(), 0.0) @ inside
        self.right += hit @ inside
        self.gantries += built @ inside
        self.gantries_right += (built * hit) @ inside

    def document(self, lacking: frozenset[str]) -> dict[str, dict[str, dict[str, Any]]]:
        """The measures by window and faction; None where nothing was there to measure."""
        found: dict[str, dict[str, dict[str, Any]]] = {window: {} for window in WINDOWS}
        for row, (window, faction) in enumerate(SLICES):
            entry: dict[str, Any] = {
                "steps": int(self.steps[row]),
                "scored_steps": int(self.scored[row]),
                "log_loss": _share(self.loss[row], self.scored[row]),
                "top1": _share(self.right[row], self.scored[row]),
                "gantries_built": int(self.gantries[row]),
                "gantry_top1": _share(self.gantries_right[row], self.gantries[row]),
                "rates": {},
                "builder_steps": {
                    group: int(self.builder_steps[row, column])
                    for column, group in enumerate(BUILDER_GROUPS)
                },
            }
            for column, name in enumerate(RATES):
                count = self.builder_steps[row, self.group[column]]
                entry["rates"][name] = (
                    None if name in lacking else _share(self.rates[row, column], count)
                )
            found[window][faction] = entry
        return found


def _share(total: float, count: float) -> float | None:
    return float(total / count) if count else None


# --- models trained on other samples


def own_inputs(
    paths: Mapping[str, Path],
    models: Mapping[str, tuple[network.Policy, Mapping[str, Any]]],
    manifest: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    """The inputs and answers each model was trained with. A checkpoint records only when its
    samples were built: their manifest is these samples', the one on disk under the recorded
    name, or repeated in the exported file next to a model trained on them."""
    built_at = {
        name: (document.get("samples") or {}).get("built_at", manifest["built_at"])
        for name, (_, document) in models.items()
    }
    known = {manifest["built_at"]: manifest["inputs"]}
    for name, (_, document) in models.items():
        if built_at[name] in known:
            continue
        found = _exported_inputs(paths[name], document) or _recorded_inputs(document)
        if found is not None:
            known[built_at[name]] = found
    missing = [name for name in models if built_at[name] not in known]
    if missing:
        raise ValueError(
            f"cannot tell the inputs of {', '.join(missing)}: put the exported "
            f"{export.SUFFIX} next to the checkpoint, or gate on the samples it was trained on"
        )
    found = {name: known[built_at[name]] for name in models}
    for name, (model, _) in models.items():
        export.validate_inputs(model.shape, found[name])
    return found


def _exported_inputs(path: Path, document: Mapping[str, Any]) -> dict[str, Any] | None:
    bundle = path.with_suffix(export.SUFFIX)
    if not bundle.is_file():
        return None
    header = export.read_header(bundle)
    if header.get("training", {}).get("trained_at") != document["training"]["trained_at"]:
        return None  # another training's export left under this name
    return header["inputs"] | {"categorical": dict(header["inputs"]["categorical"])}


def _recorded_inputs(document: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        directory = export.resolve_samples_dir(document)
    except FileNotFoundError:
        return None
    manifest = json.loads((directory / "manifest.json").read_text())
    return manifest["inputs"] if manifest["built_at"] == document["samples"]["built_at"] else None


@dataclass(frozen=True, kw_only=True)
class Translation:
    """How a model reads samples made with other inputs: for each of the model's numbers its
    column in the samples, for each code or type of the samples the model's, and for each
    answer of the samples the model's, -1 where it has none. None: the inputs are the same."""

    answers: torch.Tensor
    numeric: torch.Tensor | None = None
    categorical: tuple[torch.Tensor, ...] = ()
    types: torch.Tensor | None = None

    def batch(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        if self.numeric is None or self.types is None:
            return batch
        codes = batch["categorical"].long()
        translated = {
            "numeric": batch["numeric"][:, self.numeric],
            "categorical": torch.stack(
                [
                    table[codes[:, column].clamp(0, len(table) - 1)]
                    for column, table in enumerate(self.categorical)
                ],
                dim=1,
            ),
        }
        for name in ("units_type", "features_wreck"):
            if name in batch:
                types = batch[name].long()
                looked_up = self.types[types.clamp(0, len(self.types) - 1)]
                translated[name] = torch.where(types >= 0, looked_up, types)
        return {**batch, **translated}


def translation(
    name: str,
    shape: network.Shape,
    own: Mapping[str, Any],
    given: Mapping[str, Any],
    device: torch.device,
) -> Translation:
    """How the model `name`, trained with the inputs `own`, reads samples with the inputs
    `given`. Samples that lack an input of the model's cannot judge it."""
    answers = _indices(given["answers"], own["answers"], -1, device)
    if all(own[key] == given[key] for key in ("numeric", "categorical", "unit_types")):
        _check_roles(name, shape, own, given)
        return Translation(answers=answers)
    lacking = [entry for entry in own["numeric"] if entry not in set(given["numeric"])]
    if lacking or list(own["categorical"]) != list(given["categorical"]):
        named = ", ".join(lacking[:5]) or "its categories"
        raise ValueError(f"the samples lack inputs {name} was trained with: {named}")
    _check_roles(name, shape, own, given)
    types = own["unit_types"]
    # a type the model does not know looks like a radar blip, as in the bot
    unknown = types.index(RADAR_BLIP) if RADAR_BLIP in types else len(types)
    return Translation(
        answers=answers,
        numeric=_indices(own["numeric"], given["numeric"], -1, device),
        categorical=tuple(
            _indices([*values, None], own["categorical"][key], len(own["categorical"][key]), device)
            for key, values in given["categorical"].items()
        ),
        types=_indices([*given["unit_types"], RADAR_BLIP], types, unknown, device),
    )


def _check_roles(
    name: str, shape: network.Shape, own: Mapping[str, Any], given: Mapping[str, Any]
) -> None:
    if shape.use_strategy and own.get("roles") != given["roles"]:
        raise ValueError(f"{name} reads strategies with other roles than these samples have")


def _indices(
    wanted: Sequence[str | None], among: Sequence[str], missing: int, device: torch.device
) -> torch.Tensor:
    position = {value: index for index, value in enumerate(among)}
    return torch.tensor([position.get(value, missing) for value in wanted], device=device)


# --- judging


class Comparison(enum.Enum):
    INCREASE = "at most {limit} more"
    DRIFT = "within {limit} points"
    KEPT = "at least {limit}x"
    MULTIPLE = "at most {limit}x"


@dataclass(frozen=True)
class Rule:
    """What is compared where, and the entry of `Limits` it is held to."""

    measure: str
    window: str
    comparison: Comparison
    limit: str


LOSS_RULE = Rule("log_loss", OPENING_AND_MIDDLE, Comparison.INCREASE, "max_loss_increase")
RULES = (
    LOSS_RULE,
    Rule("wind", EARLY, Comparison.DRIFT, "max_early_wind_drift"),
    Rule("early_energy", EARLY, Comparison.DRIFT, "max_early_energy_drift"),
    Rule("early_extractors", EARLY, Comparison.DRIFT, "max_early_extractor_drift"),
    Rule("t2_extractors", LATE, Comparison.KEPT, "min_late_t2_extractor_ratio"),
    Rule("t2_energy", LATE, Comparison.KEPT, "min_late_t2_energy_ratio"),
    Rule("gantries", LATE, Comparison.KEPT, "min_late_gantry_ratio"),
    Rule("t1_factories", LATE, Comparison.MULTIPLE, "max_late_t1_factory_ratio"),
)


def judge(
    measured: Mapping[str, Any], candidate: str, baseline: str, anchor: str, limits: Limits
) -> list[Check]:
    """Every rule, for all steps and for each faction: a faction that gains must not hide
    one that loses. Only the loss is compared with the anchor."""
    checks = []
    for rule in RULES:
        reference = anchor if rule is LOSS_RULE else baseline
        limit = getattr(limits, rule.limit)
        for faction in FACTIONS:
            value = _value(measured[candidate][rule.window][faction], rule.measure)
            expected = _value(measured[reference][rule.window][faction], rule.measure)
            change = _change(rule.comparison, value, expected)
            checks.append(
                Check(
                    candidate=candidate,
                    reference=reference,
                    measure=rule.measure,
                    window=rule.window,
                    faction=faction,
                    value=value,
                    reference_value=expected,
                    change=change,
                    limit=limit,
                    passed=change is not None and _within(rule.comparison, change, limit),
                )
            )
    return checks


def _value(entry: Mapping[str, Any], measure: str) -> float | None:
    return entry["log_loss"] if measure == "log_loss" else entry["rates"][measure]


def _change(comparison: Comparison, value: float | None, expected: float | None) -> float | None:
    if value is None or expected is None:
        return None
    match comparison:
        case Comparison.INCREASE:
            return value - expected
        case Comparison.DRIFT:
            return 100 * (value - expected)
        case Comparison.KEPT | Comparison.MULTIPLE:
            # a reference that never does it gives nothing to compare with
            return value / expected if expected > 0 else None


def _within(comparison: Comparison, change: float, limit: float) -> bool:
    match comparison:
        case Comparison.INCREASE | Comparison.MULTIPLE:
            return change <= limit
        case Comparison.DRIFT:
            return abs(change) <= limit
        case Comparison.KEPT:
            return change >= limit


# --- the report


def report(document: Mapping[str, Any]) -> str:
    """The document of `run` as Markdown, the verdict first."""
    failed = [check for check in document["checks"] if not check["passed"]]
    verdict = "**PASS**" if document["passed"] else f"**FAIL**, {len(failed)} checks"
    anchor = document["anchor"] or document["baseline"]
    steps = document["measures"][PLAYERS]
    total = sum(steps[window][EVERYONE]["steps"] for window in (OPENING_AND_MIDDLE, LATE))
    folder = Path(document["samples"]["directory"]).name
    lines = [
        "# Offline policy gate",
        "",
        f"{verdict}: {', '.join(document['candidates'])} against {document['baseline']}, "
        f"the loss against {anchor}. {total} steps of {document['parts']} chunks of the "
        f"{document['split']} split of `{folder}`.",
        "",
        "Rates are the mean probability of the answers, in percent, over the builders that "
        "choose among them. Passing does not show that a model plays better.",
        "",
        "## Checks",
        "",
        *_check_tables(document),
        "## Early economy, 0-10m: T1 constructors and commanders",
        "",
        *_rate_table(document["measures"], EARLY, EARLY_RATES),
        "",
        "## Log-loss and top-1 of the player's answer",
        "",
        *_answer_table(document),
        "",
        "## Late game, >20m",
        "",
        "T2 constructors' answers, T1 constructors' T1 factories and factories left idle. "
        "Gantry top-1: how often the gantry a player built was the model's first choice.",
        "",
        *_rate_table(document["measures"], LATE, LATE_RATES, gantry_top1=True),
    ]
    return "\n".join(lines)


def _check_tables(document: Mapping[str, Any]) -> list[str]:
    rules = {rule.measure: rule for rule in RULES}
    lines = []
    for candidate in document["candidates"]:
        rows = []
        for check in document["checks"]:
            if check["candidate"] != candidate:
                continue
            rule = rules[check["measure"]]
            loss = rule is LOSS_RULE
            written = _loss if loss else _percent
            limit = math.inf if check["limit"] is None else check["limit"]
            rows.append(
                [
                    "log-loss" if loss else RATES[rule.measure].label,
                    check["window"],
                    check["faction"],
                    written(check["value"]),
                    written(check["reference_value"]),
                    _written_change(rule.comparison, check["change"]),
                    rule.comparison.value.format(limit=f"{limit:g}"),
                    "pass" if check["passed"] else "**FAIL**",
                ]
            )
        header = ["measure", "window", "faction", "value", "reference", "change", "limit"]
        lines += [f"### {candidate}", "", *markdown.table([*header, "result"], rows), ""]
    return lines


def _written_change(comparison: Comparison, change: float | None) -> str:
    if change is None:
        return "not measured"
    match comparison:
        case Comparison.INCREASE:
            return f"{change:+.4f}"
        case Comparison.DRIFT:
            return f"{change:+.2f}"
        case Comparison.KEPT | Comparison.MULTIPLE:
            return f"{change:.2f}x"


def _rate_table(
    measured: Mapping[str, Any], window: str, rates: Sequence[str], *, gantry_top1: bool = False
) -> list[str]:
    rows = []
    for faction in FACTIONS:
        for name, windows in measured.items():
            entry = windows[window][faction]
            row = [faction, name, *(_percent(entry["rates"][rate]) for rate in rates)]
            if gantry_top1:
                top1 = f"{_percent(entry['gantry_top1'])} of {entry['gantries_built']}"
                row.append("-" if name == PLAYERS else top1)
            rows.append(row)
    header = ["faction", "model", *(RATES[rate].label for rate in rates)]
    return markdown.table([*header, "gantry top-1"] if gantry_top1 else header, rows)


def _answer_table(document: Mapping[str, Any]) -> list[str]:
    measured = document["measures"]
    rows = []
    for window, faction in SLICES:
        expected = measured[document["baseline"]][window][faction]
        for name in document["models"]:
            entry = measured[name][window][faction]
            difference = _change(Comparison.INCREASE, entry["log_loss"], expected["log_loss"])
            rows.append(
                [
                    window,
                    faction,
                    entry["scored_steps"],
                    name,
                    _loss(entry["log_loss"]),
                    "-" if difference is None else f"{difference:+.4f}",
                    _percent(entry["top1"]),
                ]
            )
    header = ["window", "faction", "steps", "model", "log-loss", "vs baseline", "top-1"]
    return markdown.table(header, rows)


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.2f}%"


def _loss(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"
