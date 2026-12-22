"""Decode ordered gestures from one pre-frame view with no replay answers as inputs."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from reason8.army import network
from reason8.policy.network import _mlp, _pool
from reason8.replays.replay import GAME_SPEED
from tools.raid_execution.data import (
    COMMANDS,
    QUEUE_COMMANDS,
    TARGET_COMMANDS,
    Example,
    Gesture,
    Scene,
)

WIDTH = 32
# Protect offline decoding from a model that never predicts the end of a frame.
MAX_GESTURES = 8
SCALE = network.DISTANCE_SCALE


@dataclass(frozen=True, kw_only=True)
class Scores:
    mode: Tensor
    command: Tensor
    units: Tensor
    targets: Tensor
    anchors: Tensor
    cell_query: Tensor
    places: Tensor


class Execution(nn.Module):
    def __init__(self, *, assigned: bool):
        super().__init__()
        self.assigned = assigned
        self.queue = nn.GRU(len(QUEUE_COMMANDS) + 1 + 3, WIDTH, batch_first=True)
        self.contact = _mlp(network.CLASSES + 1 + 8 + 6, WIDTH, WIDTH)
        self.unit = _mlp(network.CLASSES + 8 + 4 + 3 * WIDTH, WIDTH, WIDTH)
        self.start = nn.Linear(2 * WIDTH, WIDTH)
        self.sequence = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.mode = nn.Linear(WIDTH, 3)
        self.command = nn.Linear(WIDTH, len(COMMANDS))
        self.unit_key = nn.Linear(WIDTH, WIDTH)
        self.unit_bias = nn.Linear(WIDTH, 1)
        self.query = _mlp(2 * WIDTH, WIDTH, WIDTH)
        self.anchor_key = _mlp(8, WIDTH, WIDTH)
        self.cell = _mlp(WIDTH + 8, WIDTH, network.GRID**2)

    def forward(self, scene: Scene, steps: int) -> Scores:
        assignment = scene.assignment
        points = torch.tensor([u.point for u in scene.army], dtype=torch.float32)
        members = torch.tensor([u.key in assignment.members for u in scene.army])
        area = assignment.area if self.assigned else None
        origin = torch.tensor(area if area is not None else (0, 0), dtype=torch.float32)
        locations = _offsets(points, origin[None])[0]
        if area is None:
            # Keep absolute positions, but no direction or distance to an invented goal.
            locations[:, :4] = 0

        # A dummy row keeps pooling defined even with no contacts.
        contacts = scene.contacts
        seen = torch.tensor([c.sense == "sight" for c in contacts] + [False])
        relative = _offsets(torch.tensor([c.point for c in contacts] + [(0.0, 0.0)]), points)
        features = torch.tensor(
            [
                [
                    c.sense == "sight",
                    c.sense == "radar",
                    c.sense == "memory",
                    c.age / GAME_SPEED,
                    c.reach / SCALE,
                    c.extractor,
                ]
                for c in contacts
            ]
            + [[0.0] * 6]
        )
        roles = F.one_hot(torch.tensor([c.role + 1 for c in contacts] + [0]), network.CLASSES + 1)
        keys = self.contact(
            torch.cat([relative, torch.cat([features, roles], 1).expand(len(points), -1, -1)], 2)
        )
        context = _pool(keys, torch.arange(len(seen)).expand(len(points), -1) < len(contacts))
        own = F.one_hot(torch.tensor([u.role for u in scene.army]), network.CLASSES)
        state = torch.tensor(
            [
                [
                    u.health if math.isfinite(u.health) else -1,
                    u.queue is not None,
                    self.assigned and u.key in assignment.members,
                    area is not None,
                ]
                for u in scene.army
            ]
        )
        units = self.unit(torch.cat([own, locations, state, self._queues(scene), context], 1))
        pooled = _pool(units[None], torch.ones(1, len(points), dtype=torch.bool))
        initial = self.start(pooled)
        sequence, _ = self.sequence(initial.expand(steps, -1), initial)
        selection = sequence @ self.unit_key(units).T / math.sqrt(WIDTH) + self.unit_bias(units).T
        query = self.query(
            torch.cat(
                [sequence[:, None, :].expand(-1, len(points), -1), units.expand(steps, -1, -1)], 2
            )
        )
        targets = torch.einsum("sud,ucd->suc", query, keys) / math.sqrt(WIDTH)
        places = _places(scene)
        relations = _offsets(places, points)
        anchors = torch.einsum("sud,uad->sua", query, self.anchor_key(relations)) / math.sqrt(WIDTH)
        command = self.command(sequence)
        if not seen.any():
            for name in TARGET_COMMANDS:
                command[:, COMMANDS.index(name)] = network.NEGATIVE
        return Scores(
            mode=self.mode(sequence),
            command=command,
            units=selection.masked_fill(~members, network.NEGATIVE),
            targets=targets.masked_fill(~seen, network.NEGATIVE),
            anchors=anchors,
            cell_query=query,
            places=places,
        )

    def loss(self, example: Example) -> Tensor:
        scene, gestures = example.scene, example.gestures
        if example.excluded or len(gestures) > MAX_GESTURES:
            raise ValueError("Unsupported frame")
        scores = self(scene, len(gestures) + 1)
        modes = torch.tensor([1 + int(g.shift) for g in gestures] + [0])
        losses = [F.cross_entropy(scores.mode, modes, reduction="sum")]
        for step, g in enumerate(gestures):
            selected = torch.tensor([u.id in g.destinations for u in scene.army])
            members = torch.tensor([u.id in scene.members for u in scene.army])
            losses.append(
                F.binary_cross_entropy_with_logits(
                    scores.units[step, members], selected[members].float()
                )
            )
            losses.append(
                F.cross_entropy(scores.command[step], torch.tensor(COMMANDS.index(g.command)))
            )
            goals = [g.destinations[u.id] for u in scene.army if u.id in g.destinations]
            if g.command in TARGET_COMMANDS:
                indices = {c.id: i for i, c in enumerate(scene.contacts) if c.sense == "sight"}
                target = torch.tensor([indices[uid] for uid in goals])
                losses.append(F.cross_entropy(scores.targets[step, selected], target))
                continue
            places = scores.places.expand(len(goals), -1, -1)
            anchors, cells = network.place_labels(
                places, torch.ones(places.shape[:2], dtype=torch.bool), torch.tensor(goals)
            )
            losses.append(F.cross_entropy(scores.anchors[step, selected], anchors))
            points = torch.tensor([u.point for u in scene.army if u.id in g.destinations])
            logits = self._cells(scores.cell_query[step, selected], points, scores.places[anchors])
            losses.append(F.cross_entropy(logits, cells))
        return torch.stack(losses).sum()

    @torch.no_grad()
    def predict(self, scene: Scene) -> tuple[Gesture, ...]:
        return self.decode(scene, self(scene, MAX_GESTURES + 1))

    def decode(
        self, scene: Scene, scores: Scores, *, order_due: bool = False
    ) -> tuple[Gesture, ...]:
        # Compare complete sequences. Independent greedy modes can repeat
        # forever even when stopping now is the most probable sequence.
        log_probs = scores.mode.log_softmax(-1)
        values, modes = log_probs[:-1, 1:].max(-1)
        prefixes = F.pad(values.cumsum(0), (1, 0))
        sequence_scores = prefixes + log_probs[:, 0]
        if order_due:
            sequence_scores[0] = -torch.inf
        length = int(sequence_scores.argmax())
        gestures = []
        for step, shift in enumerate(modes[:length].tolist()):
            command = COMMANDS[int(scores.command[step].argmax())]
            logits = scores.units[step]
            chosen = logits > 0
            chosen[logits.argmax()] = True
            units = [u for u, keep in zip(scene.army, chosen.tolist(), strict=True) if keep]
            if command in TARGET_COMMANDS:
                indices = scores.targets[step, chosen].argmax(-1)
                goals = [scene.contacts[int(i)].id for i in indices]
            else:
                anchors = scores.places[scores.anchors[step, chosen].argmax(-1)]
                points = torch.tensor([u.point for u in units])
                cells = self._cells(scores.cell_query[step, chosen], points, anchors).argmax(-1)
                locations = anchors + network.cell_offset(cells)
                goals = [
                    tuple(p)
                    for p in locations.clamp(min=0).minimum(torch.tensor(scene.size)).tolist()
                ]
            gestures.append(
                Gesture(
                    command=command,
                    shift=bool(shift),
                    destinations={u.id: g for u, g in zip(units, goals, strict=True)},
                )
            )
        return tuple(gestures)

    def _cells(self, query, points, anchors):
        dx, dz = (anchors - points).T
        relation = network.offsets(dx[:, None], dz[:, None], -points / SCALE)
        return self.cell(torch.cat([query, relation[:, 0]], 1))

    def _queues(self, scene):
        queues = []
        for unit in scene.army:
            rows = []
            for command, point in unit.queue or ():
                x, z = point or unit.point
                rows.append(
                    [
                        *(command == name for name in QUEUE_COMMANDS),
                        command not in QUEUE_COMMANDS,
                        point is not None,
                        (x - unit.point[0]) / SCALE,
                        (z - unit.point[1]) / SCALE,
                    ]
                )
            queues.append(torch.tensor(rows or [[0.0] * (len(QUEUE_COMMANDS) + 4)]))
        encoded, _ = self.queue(pad_sequence(queues, batch_first=True))
        return encoded[range(len(queues)), [len(q) - 1 for q in queues]]


def _offsets(points, origins):
    dx, dz = (points[None] - origins[:, None]).unbind(-1)
    return network.offsets(dx, dz, -origins / SCALE)


def _places(scene):
    # Overlap the grids by one cell because place_labels excludes the outer edge.
    stride = 2 * network.HALF_GRID - network.CELL
    axes = [torch.arange(stride / 2, length + stride / 2, stride) for length in scene.size]
    return torch.cat([torch.tensor([u.point for u in scene.army]), torch.cartesian_prod(*axes)])
