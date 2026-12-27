"""Whether the army general's inputs lean one way in a game.

`general_inputs.compare_inputs` asks how much single cells differ, and has to allow what
the export samples every 5 s a wide limit. A small error that always has the same sign
passes there, and the general reads it at every decision: an enemy whose towers always
count for less looks weaker all game. Here the library's and the queries' inputs are summed
over the game with their signs, so that what differs by chance cancels out and what leans
stays.

Two things are judged. `CHANNELS` are the inputs in metal: the library's total against the
queries'. The facts are the sums of the two sides the general's network makes of its inputs
before it places the army (`FACTS`), in the network's own scale: one is as much as the fact
varies over the training's moments. They are computed with the nodes of the network's file
that make them (`load_facts`), so that a general trained with others is read as it is.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reason8.army import general

#: The inputs in metal, those of the enemy's reach among them.
CHANNELS = general.LOG_METAL_CHANNELS
#: The network's facts, in its order.
FACTS = (
    "own army against the enemy's seen and remembered",
    "own army against the enemy's seen",
    "own army and buildings against the enemy's",
    "own buildings against the enemy's",
    "own towers against the enemy's",
    "own army against the metal lost",
    "own army against the enemy's a while before",
    "share of the enemy's army that is remembered",
    "own army",
    "minute",
    "team's metal income",
    "share of the map in sight",
    "time out of sight",
    "enemy starts not cleared",
    "distance to the nearest of them",
    "enemy commanders",
    "enemy commanders at their starts",
    "own energy buildings against the enemy's",
    "own extractors against the enemy's",
    "own production against the enemy's",
    "own anti-air against the enemy's",
    "age of the remembered enemy",
    "remembered blips",
    "how far forward the own army stands",
    "metal in wrecks",
    "own army against the enemy's before and the metal lost",
    "own army against the enemy's second tier",
    "whether there is an own army",
)
#: How far a channel's total may lean, and a fact on average, in its own spread. In 18 saved
#: full games, whole and cut at 10, 15 and 20 minutes, no channel or fact but those of
#: `CHANNEL_LIMITS` and `FACT_LIMITS` passed 1.9% or 0.024. Six more, not used to set the
#: limits, kept within them.
CHANNEL_LIMIT = 0.025
FACT_LIMIT = 0.03
#: The fewest team-moments of a game that are judged: one of 10 minutes has about 290.
FEWEST_MOMENTS = 200
#: The limits, from the lowest to the highest lean, of what is known to lean further.
#:
#: The engine shows an enemy some buildings as another type (``decoyfor`` of its unit files):
#: a pop-up tower as a piece of wall, an armed extractor as a plain one. The library reads
#: what the engine shows, the training's queries the true type, so the library counts less:
#: up to 55% less of the seen towers by 15:00, 29% less of any in a full game. It never
#: counted more. These can go once the queries read what the engine shows. A decoy fusion
#: reactor leans the other way and is not allowed for: no saved game had one.
#: The library also reads wrecks before the export has written what was reclaimed of them.
CHANNEL_LIMITS = {
    **dict.fromkeys(
        (
            "enemy_structures",
            "enemy_seen_buildings_extractors",
            "enemy_seen_buildings_towers",
            "enemy_seen_buildings_antiair",
            "enemy_remembered_buildings_extractors",
            "enemy_remembered_buildings_towers",
            "enemy_remembered_buildings_antiair",
            "enemy_tower_reach",
            "enemy_local_tower_reach",
            "enemy_antiair_reach",
        ),
        (-0.60, CHANNEL_LIMIT),
    ),
    "wreck_metal": (-0.05, 0.05),
}
#: The same for the facts, with the most each leaned in those games. The first five compare
#: the own buildings with the enemy's and rise as the enemy's count for less. The age and the
#: number of remembered contacts vary with the radar's error, which each side draws anew.
FACT_LIMITS = {
    "own army and buildings against the enemy's": (-FACT_LIMIT, 0.10),  # 0.042
    "own buildings against the enemy's": (-FACT_LIMIT, 0.20),  # 0.091
    "own towers against the enemy's": (-FACT_LIMIT, 0.40),  # 0.272
    "own extractors against the enemy's": (-FACT_LIMIT, 0.20),  # 0.101
    "own anti-air against the enemy's": (-FACT_LIMIT, 0.20),  # 0.104
    "age of the remembered enemy": (-0.08, 0.08),  # 0.057
    "remembered blips": (-0.08, 0.08),  # 0.037
}
#: The initializer of the network's file that holds how much each fact varies.
FACTS_SPREAD = "m.std"


def load_facts(bundle: Path) -> Any:
    """An evaluator of the part of the general's network that turns ``inputs`` into its
    facts, None for a network without them. ValueError for a file that is no network."""
    import onnx
    from onnx.reference import ReferenceEvaluator

    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    path = bundle / manifest["general"]["file"]
    try:
        model = onnx.load(path)
    except Exception as error:  # what a damaged file raises depends on where it breaks
        raise ValueError(f"{path}: cannot be read: {type(error).__name__}: {error}") from error
    graph = model.graph
    scaled = [node for node in graph.node if node.op_type == "Div" and FACTS_SPREAD in node.input]
    counts = [list(value.dims) for value in graph.initializer if value.name == FACTS_SPREAD]
    if len(scaled) != 1 or counts != [[len(FACTS)]]:
        return None
    facts = scaled[0].output[0]
    needed, nodes = {facts}, []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            nodes.append(node)
            needed.update(node.input)
    part = onnx.helper.make_graph(
        nodes[::-1],
        "facts",
        [value for value in graph.input if value.name in needed],
        [onnx.helper.make_tensor_value_info(facts, onnx.TensorProto.FLOAT, None)],
        [value for value in graph.initializer if value.name in needed],
    )
    return ReferenceEvaluator(
        onnx.helper.make_model(part, opset_imports=model.opset_import, ir_version=model.ir_version)
    )


def facts_apart(network: Any, mine: np.ndarray, theirs: np.ndarray) -> list[float]:
    """Each fact of the library's grids (moments by channels by cells) less that of the
    queries', summed over the moments."""
    shape = (len(mine), len(general.CHANNELS), general.SIDE, general.SIDE)
    of_mine, of_theirs = (
        network.run(None, {"inputs": grids.astype(np.float32).reshape(shape)})[0]
        for grids in (mine, theirs)
    )
    return (of_mine.astype(np.float64) - of_theirs).sum(axis=0).tolist()


def over_game(by_team: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How the inputs lean over a game, from its teams' `general_inputs.signed_sums`: per
    channel the library's total over the queries', less one, and per fact the mean
    difference. A channel the queries leave empty has none."""
    moments = sum(team["moments"] for team in by_team)
    totals: dict[str, np.ndarray] = {}
    for team in by_team:
        for name, sums in team["channels"].items():
            totals[name] = totals.get(name, np.zeros(2)) + sums
    facts = [team["facts"] for team in by_team if team["facts"] is not None]
    return {
        "moments": moments,
        "channels": {
            name: float(library / queries) - 1
            for name, (library, queries) in totals.items()
            if queries
        },
        "facts": dict(zip(FACTS, (np.sum(facts, axis=0) / moments).tolist(), strict=True))
        if facts and moments
        else None,
    }


def errors(found: Mapping[str, Any]) -> list[str]:
    """The channels and facts of `over_game` that lean beyond their limits."""
    if found["moments"] < FEWEST_MOMENTS:
        return []
    failed = [
        f"{name} {lean:+.2%} (from {lowest:+.1%} to {highest:+.1%})"
        for name, lean in found["channels"].items()
        for lowest, highest in [CHANNEL_LIMITS.get(name, (-CHANNEL_LIMIT, CHANNEL_LIMIT))]
        if not lowest <= lean <= highest
    ]
    failed += [
        f"the fact '{name}' {lean:+.4f} (from {lowest:+.2f} to {highest:+.2f})"
        for name, lean in (found["facts"] or {}).items()
        for lowest, highest in [FACT_LIMITS.get(name, (-FACT_LIMIT, FACT_LIMIT))]
        if not lowest <= lean <= highest
    ]
    return [f"general inputs lean one way: {problem}" for problem in failed]


def notes(found: Mapping[str, Any], *, with_network: bool) -> list[str]:
    """What `errors` did not judge. `with_network` says whether the general's folder was there
    to take the facts from."""
    if found["moments"] < FEWEST_MOMENTS:
        return [
            f"general inputs, leaning one way: not judged, {found['moments']} team-moments are "
            f"fewer than {FEWEST_MOMENTS}"
        ]
    if found["facts"] is None:
        reason = (
            f"the network's file scales no {len(FACTS)} facts by {FACTS_SPREAD}"
            if with_network
            else "they take the general's folder (--general)"
        )
        return [f"general inputs, leaning one way: the facts are not judged, {reason}"]
    return []
