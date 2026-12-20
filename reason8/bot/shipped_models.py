"""The models selected for a release, independent of local training and exports."""

import re
import tomllib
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


@dataclass(frozen=True, kw_only=True)
class ShippedModels:
    policy: str
    army_model: str
    army_general: str


def load_shipped_models() -> ShippedModels:
    try:
        choices = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise SystemExit(f"cannot read {MANIFEST}: {error}") from error

    if choices.pop("format", None) != FORMAT:
        raise SystemExit(f"{MANIFEST}: expected format {FORMAT}")
    keys = [field.name for field in fields(ShippedModels)]
    for key in keys:
        name = choices.get(key)
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
            raise SystemExit(f"{MANIFEST}: expected a model name for {key}")
        if name.endswith((POLICY_SUFFIX, ARMY_MODEL_SUFFIX)):
            raise SystemExit(f"{MANIFEST}: use a model name without the suffix for {key}")
    if choices["policy"] == NO_MODEL:
        raise SystemExit(f"{MANIFEST}: policy is required")
    unknown = choices.keys() - keys
    if unknown:
        raise SystemExit(f"{MANIFEST}: unknown keys: {', '.join(sorted(unknown))}")
    return ShippedModels(**choices)
