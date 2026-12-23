"""The models selected for a release, independent of local training and exports."""

import os
import re
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

MANIFEST = Path(__file__).with_name("shipped_models.toml")
FORMAT = "reason8.shipped-models/1"
# in <REASON8_DATA_DIR>/models/: the policy the bot plays, required for a build. It is made
# from players' data and not published: `reason8 policy train` trains it and
# `reason8 policy export` writes this file (docs/reference/workflows.md)
POLICY_SUFFIX = ".r8onnx"
# none by default: BARb's military manager keeps the army until the army model plays better
ARMY_MODEL_SUFFIX = ".r8army"
NO_MODEL = "none"
NAME_PATTERN = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*")


@dataclass(frozen=True, kw_only=True)
class ShippedModels:
    policy: str
    army_model: str
    army_general: str


def load_shipped_models(manifest: Path | None = None) -> ShippedModels:
    target = MANIFEST if manifest is None else manifest
    try:
        choices = tomllib.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise SystemExit(f"cannot read {target}: {error}") from error
    try:
        return _parse_shipped_models(choices, source=target)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def validate_model_name(
    name: object,
    *,
    key: str,
    allow_none: bool = True,
    source: Path | str | None = None,
) -> str:
    """Validate one model name (or ``none`` when allowed) for ``shipped_models.toml``."""
    prefix = f"{source}: " if source is not None else ""
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"{prefix}expected a model name for {key}")
    if name.endswith((POLICY_SUFFIX, ARMY_MODEL_SUFFIX)):
        raise ValueError(f"{prefix}use a model name without the suffix for {key}")
    if not allow_none and name == NO_MODEL:
        raise ValueError(f"{prefix}{key} is required")
    return name


def format_shipped_models(models: ShippedModels) -> str:
    """Render validated ``ShippedModels`` into the canonical TOML manifest text."""
    _validate_models(models)
    lines = [
        f'format = "{FORMAT}"',
        f'policy = "{models.policy}"',
        f'army_model = "{models.army_model}"',
        f'army_general = "{models.army_general}"',
    ]
    return "\n".join(lines) + "\n"


def write_shipped_models(models: ShippedModels, manifest: Path | None = None) -> str:
    """Validate and atomically write ``models`` to ``shipped_models.toml``."""
    target = MANIFEST if manifest is None else manifest
    text = format_shipped_models(models)
    _parse_shipped_models(tomllib.loads(text), source=target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.tmp-",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    load_shipped_models(target)
    return text


def _validate_models(models: ShippedModels, *, source: Path | str | None = None) -> ShippedModels:
    for model_field in fields(ShippedModels):
        validate_model_name(
            getattr(models, model_field.name),
            key=model_field.name,
            allow_none=model_field.name != "policy",
            source=source,
        )
    return models


def _parse_shipped_models(choices: Mapping[str, object], *, source: Path) -> ShippedModels:
    values = dict(choices)
    if values.pop("format", None) != FORMAT:
        raise ValueError(f"{source}: expected format {FORMAT}")
    keys = [model_field.name for model_field in fields(ShippedModels)]
    for key in keys:
        validate_model_name(
            values.get(key),
            key=key,
            allow_none=key != "policy",
            source=source,
        )
    unknown = values.keys() - keys
    if unknown:
        raise ValueError(f"{source}: unknown keys: {', '.join(sorted(unknown))}")
    return ShippedModels(
        policy=str(values["policy"]),
        army_model=str(values["army_model"]),
        army_general=str(values["army_general"]),
    )
