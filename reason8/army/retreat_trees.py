"""The learned retreat's trees (``retreat_trees.json`` of an army general's folder), evaluated
as the library does: the training and the checks of a game compare with these numbers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

TREES_FORMAT = "reason8.army-trees/1"
WORKERS_FORMAT = "reason8.worker-retreat/1"
WORKER_ROLES: tuple[str, ...] = ("commander", "ground", "rezbot", "air")
WORKER_MODELS = {role: "commander" if role == "commander" else "builders" for role in WORKER_ROLES}
OBJECTIVE = "binary:logistic"
NODE_FIELDS = ("feature", "threshold", "left", "right", "default_left", "leaf")
LARGEST_SINGLE = float(np.finfo(np.float32).max)
#: What the trees read, in the order of `ai/native/RetreatInputs.h`'s INPUT_NAMES.
INPUTS = (
    "health_pct",
    "health_pct_5s_before",
    "damage_1s_share",
    "damage_5s_share",
    "metal",
    "max_health",
    "speed",
    "range",
    "minute",
    "frames_into_episode",
    "side_army_metal",
    "own_army_metal",
    "side_army_units",
    "seen_enemy_army_metal",
    "seen_enemy_army_units",
    "enemy_defence_metal",
    "home_distance",
    "front",
    "seen_balance",
    "class_index",
)


def risks(document: dict, rows: np.ndarray) -> np.ndarray:
    """The chance of dying the trees give each row. An unknown input is NaN."""
    return 1 / (1 + np.exp(-tree_margins(document, rows).astype(np.float64)))


def tree_margins(document: dict, rows: np.ndarray) -> np.ndarray:
    """The trees' sums as `ai/native/ArmyTrees.h` computes them, in single precision.
    ValueError for trees the library would refuse."""
    check_document(document)
    rows = np.asarray(rows, dtype=np.float32)
    margin = np.full(len(rows), np.float32(document["base_margin"]), dtype=np.float32)
    everyone = np.arange(len(rows))
    for tree in document["trees"]:
        feature = np.array(tree["feature"])
        threshold = np.array(tree["threshold"], dtype=np.float32)
        left, right = np.array(tree["left"]), np.array(tree["right"])
        default_left = np.array(tree["default_left"])
        leaf = np.array(tree["leaf"], dtype=np.float32)
        node = np.zeros(len(rows), dtype=np.int64)
        while (split := feature[node] >= 0).any():
            at = everyone[split]
            value = rows[at, feature[node[at]]]
            lower = np.where(np.isnan(value), default_left[node[at]], value < threshold[node[at]])
            node[at] = np.where(lower, left[node[at]], right[node[at]])
        margin = margin + leaf[node]
    return margin


def check_document(document: Any) -> None:
    """ValueError unless the library would read `document` (``ReadFields`` in
    `ai/native/ArmyTrees.h`), for the inputs of the retreat."""
    if not isinstance(document, Mapping) or document.get("format") != TREES_FORMAT:
        raise ValueError(f"the trees are not a {TREES_FORMAT} file")
    if document.get("objective") != OBJECTIVE:
        raise ValueError(f"the trees' objective is {document.get('objective')!r}")
    if document.get("inputs") != list(INPUTS):
        raise ValueError("the trees read other inputs than the library builds")
    if not _is_single(document.get("base_margin")):
        raise ValueError(f"the trees' base margin is {document.get('base_margin')!r}")
    trees = document.get("trees")
    if not isinstance(trees, list) or not trees:
        raise ValueError("there are no trees")
    for number, tree in enumerate(trees):
        if problem := _tree_problem(tree):
            raise ValueError(f"tree {number}: {problem}")


def _tree_problem(tree: Any) -> str | None:
    if not isinstance(tree, Mapping) or not all(
        isinstance(tree.get(name), list) for name in NODE_FIELDS
    ):
        return f"not a list for each of {', '.join(NODE_FIELDS)}"
    count = len(tree["feature"])
    if not count or any(len(tree[name]) != count for name in NODE_FIELDS):
        return "its lists are empty or of different lengths"
    nodes = zip(*(tree[name] for name in NODE_FIELDS), strict=True)
    for index, (feature, threshold, left, right, default_left, leaf) in enumerate(nodes):
        whole = all(type(value) is int for value in (feature, left, right))
        if not whole or type(default_left) is not bool:
            return f"node {index} does not say where it leads"
        if not _is_single(threshold) or not _is_single(leaf):
            return f"node {index} has a threshold or a leaf that is no finite number"
        if feature >= len(INPUTS):
            return f"node {index} splits on the input {feature} of {len(INPUTS)}"
        # children come after their parent, so that every walk ends at a leaf
        if feature >= 0 and not all(index < child < count for child in (left, right)):
            return f"node {index} leads to the nodes {left} and {right} of {count}"
    return None


def _is_single(value: Any) -> bool:
    return type(value) in (int, float) and abs(value) <= LARGEST_SINGLE  # NaN is not


def check_workers(retreat: Mapping, trees: dict, units: dict, classes: dict) -> None:
    settings = retreat.get("workers")
    if not isinstance(settings, dict) or settings.get("format") != WORKERS_FORMAT:
        raise ValueError("Missing or unknown worker retreat format")
    roles = check_worker_inputs(retreat, trees, units, classes)
    models = trees.get("workers")
    if (
        settings.get("models") != WORKER_MODELS
        or not isinstance(models, dict)
        or set(models) != set(WORKER_MODELS.values())
    ):
        raise ValueError("Incomplete or inconsistent worker retreat bundle")
    for name, document in models.items():
        check_document(document)
        if document.get("name") != name:
            raise ValueError(f"Wrong worker retreat model for {name}")
    cuts = settings.get("cuts")
    if (
        not isinstance(cuts, dict)
        or not cuts.keys() <= roles
        or any(not _is_single(cut) or not 0 < cut <= 1 for cut in cuts.values())
    ):
        raise ValueError("Invalid worker retreat cuts")


def check_worker_inputs(retreat: Mapping, trees: dict, units: dict, classes: dict) -> set[str]:
    check_document(trees)
    if not isinstance(units, dict) or not isinstance(classes, dict):
        raise ValueError("Invalid worker unit tables")
    workers = units.get("workers")
    if (
        retreat.get("inputs") != list(INPUTS)
        or not isinstance(workers, dict)
        or not workers
        or not isinstance(units.get("units"), dict)
        or workers.keys() & units["units"].keys()
    ):
        raise ValueError("Incomplete or inconsistent worker retreat bundle")
    roles = set()
    for name, row in workers.items():
        general = classes.get(name, {})
        role = row.get("role") if isinstance(row, dict) else None
        if (
            not isinstance(general, dict)
            or not isinstance(role, str)
            or role not in WORKER_MODELS
            or general.get("class") != ("commander" if role == "commander" else "builder")
            or any(
                not _is_single(row.get(key)) or row[key] < 0
                for key in ("metal", "health", "speed", "range")
            )
            or not row["health"]
            or not row["speed"]
            or any(
                not _is_single(general.get(key)) or row[key] != general[key]
                for key in ("metal", "range")
            )
        ):
            raise ValueError(f"Invalid retreat worker {name}")
        roles.add(role)
    return roles
