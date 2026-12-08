"""The army model: how a team answers all its open threats at a moment, gesture after
gesture: which threat, which units go, where and how.

Inputs are the arrays of `reason8.army.samples`, padded (`reason8.army.training`). Every
entity of the six groups (own army, enemy seen, own units hurt, remembered enemy, allies'
army, open threats) is encoded on its own by a small two-layer network, its place given
relative to the most recent threat and to the player's base; each group is pooled by mean
and maximum, and with the moment's features, the team's vector and the place of the base
that gives the torso. There is no attention between entities and no memory across
decisions: the building blocks of the builders' policy (`reason8.policy.network`), so that
the bot's library can evaluate both.

The heads are decided one after the other:

``what``
    the answer: send army to a threat, pull army back, move army already there, another
    army order, or nothing (`samples.ANSWERS`); nothing ends the moment;
``threat``
    for a send, pull back or move in place, a pointer at the open threat it answers;
``units``
    one yes or no per own army unit, given the answer and the threat: a dot product of a
    query with a key per unit, the key holding the mean of the unit's kept group and the
    unit's place against the threat; a unit an earlier gesture of the moment took cannot
    go again;
``anchor``, ``cell``
    where: a pointer at an anchor (the threat's latest event, the player's base, the
    middle of the chosen units, the middle of their current orders, an own unit or
    structure hurt, an enemy seen, a remembered enemy), then one cell of a `GRID` x
    `GRID` grid of `CELL` map units around it, given the answer and the chosen units;
``command``
    a move or an attack-move.

In training the heads after ``what`` are given the player's answer, threat and units, and
``cell`` the anchor the place is labelled with (`place_labels`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional

from reason8.army import samples
from reason8.context.army_loader import CLASS_INDEX, ORDER_COMMANDS, THREAT_FEATURES, THREAT_KINDS
from reason8.policy.network import _mlp, _pool

DISTANCE_SCALE = 1000.0
NEGATIVE = -1e9
CLASSES = len(CLASS_INDEX)
ORDERS = len(ORDER_COMMANDS) + 2  # none, the commands, another
#: Places are an anchor plus a cell of a 16 x 16 grid of 64 map units (±512): around the
#: nearest anchor, it reaches 98% of the places of sends, 100% of moves in place and 83% of
#: pull backs (10 validation games).
GRID = 16
CELL = 64
HALF_GRID = GRID * CELL // 2
#: The anchors that are not entities: the threat's latest event, the player's base, the
#: chosen units' middle and the middle of their current orders.
ANCHOR_THREAT, ANCHOR_BASE, ANCHOR_UNITS, ANCHOR_ORDERS = range(4)
SPECIAL_ANCHORS = 4
#: The features of each open threat of a moment besides its place, kinds and whether it
#: was answered (`reason8.army.samples.THREAT_NUMBERS`).
THREAT_NUMBERS = ("members", *THREAT_FEATURES[1 + len(THREAT_KINDS) :])
#: The groups whose entities are anchors, in this order after the special ones.
ANCHOR_GROUPS = ("hurt", "enemies", "remembered")


@dataclass
class Shape:
    """The sizes of the network and the inputs it uses; recorded with its weights."""

    unit_types: int
    numeric: int
    categories: tuple[int, ...]
    threat: int
    entity: int = 64
    entity_hidden: int = 32
    type_embedding: int = 16
    class_embedding: int = 8
    vector: int = 128
    threat_hidden: int = 32
    torso: int = 192
    query: int = 32
    answer_embedding: int = 16
    cell_hidden: int = 64
    use_enemies: bool = True
    use_remembered: bool = True
    use_hurt: bool = True
    scaled_pointers: bool = False

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, document: Mapping) -> Shape:
        values = dict(document)
        values["categories"] = tuple(values["categories"])
        return cls(**values)

    def groups(self) -> tuple[str, ...]:
        """The groups of entities the network is shown."""
        return tuple(group for group in samples.GROUPS if getattr(self, f"use_{group}", True))

    def anchor_groups(self) -> tuple[str, ...]:
        return tuple(group for group in ANCHOR_GROUPS if group in self.groups())


def offsets(dx: torch.Tensor, dz: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """A place relative to the threat and to the base: offsets, distance, its logarithm.
    `dx`, `dz` (samples, entities) from the threat; `base` (samples, 2) the base's."""
    found = []
    x, z = dx.float() / DISTANCE_SCALE, dz.float() / DISTANCE_SCALE
    for ox, oz in ((x, z), (x - base[:, :1], z - base[:, 1:])):
        distance = torch.sqrt(ox * ox + oz * oz + 1e-12)
        found.append(torch.stack([ox, oz, distance, torch.log1p(distance * 10)], dim=-1))
    return torch.cat(found, dim=-1)


def place_labels(
    anchors: torch.Tensor, valid: torch.Tensor, place: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The anchor nearest to each place (by the larger axis distance) among the valid ones
    and the place's cell in its grid; -1 for both where no anchor's grid reaches it.
    `anchors` (samples, anchors, 2) and `place` (samples, 2) in map units."""
    apart = (anchors - place.unsqueeze(1)).abs().amax(-1)
    apart = apart.masked_fill(~valid, float("inf"))
    distance, anchor = apart.min(1)
    chosen = torch.gather(anchors, 1, anchor.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
    cell_xz = torch.floor((place - chosen + HALF_GRID) / CELL).long().clamp(0, GRID - 1)
    cell = cell_xz[:, 0] * GRID + cell_xz[:, 1]
    reached = distance < HALF_GRID
    return torch.where(reached, anchor, -1), torch.where(reached, cell, -1)


def cell_offset(cell: torch.Tensor) -> torch.Tensor:
    """The offset of a cell's centre from its anchor, in map units."""
    column = torch.div(cell, GRID, rounding_mode="floor")
    row = cell % GRID
    return torch.stack(
        [(column.float() + 0.5) * CELL - HALF_GRID, (row.float() + 0.5) * CELL - HALF_GRID],
        dim=-1,
    )


def order_has_place(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Whether each army unit's current order points at a place. The samples store an
    order without one (a stop, a state, most other commands) at the threat's own place,
    an offset of exactly zero that a real order hardly ever has."""
    return (batch["army_order"] >= 0) & (
        (batch["army_order_dx"] != 0) | (batch["army_order_dz"] != 0)
    )


def _health(health: torch.Tensor) -> torch.Tensor:
    health = health.int()
    known = health != samples.HEALTH_UNKNOWN
    value = torch.where(known, health.float() / 100, torch.zeros_like(health.float()))
    return torch.stack([value, known.float()], dim=-1)


def _flag(flags: torch.Tensor, bit: int) -> torch.Tensor:
    return ((flags.int() & bit) > 0).float().unsqueeze(-1)


class Encoders(nn.Module):
    """The per-entity networks of the five groups."""

    def __init__(self, shape: Shape, type_class: torch.Tensor) -> None:
        super().__init__()
        # the class of every type; the last two rows are radar blips and unknown types
        self.register_buffer("type_class", type_class.long())
        self.unit_type = nn.Embedding(shape.unit_types + 1, shape.type_embedding)
        self.unit_class = nn.Embedding(CLASSES + 1, shape.class_embedding)
        self.order = nn.Embedding(ORDERS, 4)
        typed = shape.type_embedding + shape.class_embedding + 8
        inputs = {
            "army": typed + 2 + 4 + 8 + 3 + 1 + 1,
            "enemies": typed + 2 + 2,
            "hurt": shape.class_embedding + 8 + 1 + 2,
            "remembered": typed + 1 + 1,
            "allies": typed + 2,
            "threats": len(THREAT_KINDS) + len(THREAT_NUMBERS) + 8 + 1,
        }
        self.networks = nn.ModuleDict(
            {
                group: _mlp(inputs[group], shape.entity_hidden, shape.entity)
                for group in shape.groups()
            }
        )

    def typed(self, batch, group: str, base: torch.Tensor) -> torch.Tensor:
        types = batch[f"{group}_type"].long()
        unknown = self.unit_type.num_embeddings - 1
        types = torch.where((types >= 0) & (types < unknown), types, unknown)
        classes = self.type_class[types]
        classes = torch.where(classes >= 0, classes, CLASSES)
        return torch.cat(
            [
                self.unit_type(types),
                self.unit_class(classes),
                offsets(batch[f"{group}_dx"], batch[f"{group}_dz"], base),
            ],
            dim=-1,
        )

    def forward(self, batch: Mapping[str, torch.Tensor], base: torch.Tensor) -> dict:
        found: dict[str, torch.Tensor] = {}
        for group in self.networks:
            if group == "army":
                order = batch["army_order"].long() + 1  # -1, none, is 0
                has_order = (order > 0) & (order <= len(ORDER_COMMANDS) + 1)
                has_place = order_has_place(batch)
                order_place = offsets(batch["army_order_dx"], batch["army_order_dz"], base)
                order_place = order_place * has_place.unsqueeze(-1).float()
                features = [
                    self.typed(batch, group, base),
                    _health(batch["army_health"]),
                    self.order(order.clamp(0, ORDERS - 1)),
                    order_place,
                    has_order.float().unsqueeze(-1),
                    has_place.float().unsqueeze(-1),
                    (batch["army_order_age"].float() / 60).unsqueeze(-1),
                    (batch["army_group"] >= 0).float().unsqueeze(-1),
                    batch["army_given"].float().unsqueeze(-1),
                ]
            elif group == "enemies":
                flags = batch["enemies_flags"]
                features = [
                    self.typed(batch, group, base),
                    _health(batch["enemies_health"]),
                    _flag(flags, samples.IN_SIGHT),
                    _flag(flags, samples.MOVES),
                ]
            elif group == "hurt":
                classes = batch["hurt_class"].long()
                flags = batch["hurt_flags"]
                features = [
                    self.unit_class(torch.where(classes >= 0, classes, CLASSES)),
                    offsets(batch["hurt_dx"], batch["hurt_dz"], base),
                    (batch["hurt_age"].float() / 30).unsqueeze(-1),
                    _flag(flags, samples.LOST),
                    _flag(flags, samples.MOVES),
                ]
            elif group == "remembered":
                features = [
                    self.typed(batch, group, base),
                    (batch["remembered_age"].float() / 30).unsqueeze(-1),
                    _flag(batch["remembered_flags"], samples.MOVES),
                ]
            elif group == "threats":
                kinds = batch["threats_kinds"].int()
                features = [
                    *[
                        ((kinds >> bit) & 1).float().unsqueeze(-1)
                        for bit in range(len(THREAT_KINDS))
                    ],
                    *[batch[f"threats_{name}"].float().unsqueeze(-1) for name in THREAT_NUMBERS],
                    offsets(batch["threats_dx"], batch["threats_dz"], base),
                    batch["threats_answered"].float().unsqueeze(-1),
                ]
            else:
                features = [self.typed(batch, group, base), _health(batch["allies_health"])]
            found[group] = self.networks[group](torch.cat(features, dim=-1))
        return found


def group_means(encoded: torch.Tensor, groups: torch.Tensor, present: torch.Tensor):
    """For every unit, the mean encoding of the units of its kept group (zeros for none)."""
    member = functional.one_hot(groups.long().clamp(min=0), samples.MAX_KEPT_GROUPS).float()
    member = member * ((groups >= 0) & present).unsqueeze(-1).float()
    sums = torch.einsum("bng,bne->bge", member, encoded)
    counts = member.sum(1).clamp(min=1.0).unsqueeze(-1)
    return torch.einsum("bng,bge->bne", member, sums / counts)


class ArmyModel(nn.Module):
    def __init__(self, shape: Shape, type_class: torch.Tensor | None = None) -> None:
        super().__init__()
        self.shape = shape
        if type_class is None:
            type_class = torch.full((shape.unit_types + 1,), -1, dtype=torch.long)
        self.register_buffer("numeric_mean", torch.zeros(shape.numeric))
        self.register_buffer("numeric_scale", torch.ones(shape.numeric))
        self.categorical = nn.ModuleList(
            [nn.Embedding(count + 1, min(8, max(4, count // 2))) for count in shape.categories]
        )
        categorical = sum(embedding.embedding_dim for embedding in self.categorical)
        self.vector = nn.Linear(shape.numeric, shape.vector)
        # the threat's features, the minute, the base's place and the vector's age and
        # whether there is one
        self.threat = nn.Linear(shape.threat + 1 + 4 + 2, shape.threat_hidden)
        self.encoders = Encoders(shape, type_class)
        torso_inputs = shape.vector + categorical + shape.threat_hidden
        torso_inputs += 2 * shape.entity * len(shape.groups())
        self.torso = nn.Sequential(
            nn.Linear(torso_inputs, shape.torso),
            nn.ReLU(),
            nn.Linear(shape.torso, shape.torso),
            nn.ReLU(),
        )
        self.what = nn.Linear(shape.torso, len(samples.ANSWERS))
        self.answer = nn.Embedding(len(samples.ANSWERS), shape.answer_embedding)
        self.given = nn.Linear(shape.torso + shape.answer_embedding, shape.torso)
        self.unit_query = nn.Linear(shape.torso, shape.query)
        self.unit_key = nn.Linear(2 * shape.entity, shape.query)
        self.unit_bias = nn.Linear(2 * shape.entity, 1)
        self.placed = nn.Linear(shape.torso + shape.entity, shape.torso)
        self.command = nn.Linear(shape.torso, len(samples.COMMANDS))
        self.special = nn.Parameter(torch.zeros(SPECIAL_ANCHORS, shape.entity))
        self.special_place = nn.Linear(8, shape.entity)
        self.anchor_query = nn.Linear(shape.torso, shape.query)
        self.anchor_keys = nn.ModuleDict(
            {
                group: nn.Linear(shape.entity, shape.query)
                for group in ("special", *shape.anchor_groups())
            }
        )
        self.cell = nn.Sequential(
            nn.Linear(shape.torso + shape.entity, shape.cell_hidden),
            nn.ReLU(),
            nn.Linear(shape.cell_hidden, GRID * GRID),
        )
        self.threat_query = nn.Linear(shape.torso, shape.query)
        self.threat_key = nn.Linear(shape.entity, shape.query)
        self.given_threat = nn.Linear(shape.torso + shape.entity, shape.torso)
        # a unit's place against the chosen threat, into its key and bias
        self.relation_key = nn.Linear(8, shape.query)
        self.relation_bias = nn.Linear(8, 1)

    def set_normalisation(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        self.numeric_mean.copy_(mean)
        self.numeric_scale.copy_(scale)

    def base(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([batch["base_dx"], batch["base_dz"]], dim=-1).float() / DISTANCE_SCALE

    def encode(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """The torso of each sample, and the encoded entities of each group."""
        has_vector = (batch["vector_index"] >= 0).float().unsqueeze(-1)
        numeric = (batch["numeric"].float() - self.numeric_mean) / self.numeric_scale
        parts = [self.vector(numeric * has_vector)]
        categorical = batch["categorical"].long()
        for column, embedding in enumerate(self.categorical):
            parts.append(embedding(categorical[:, column].clamp(0, embedding.num_embeddings - 1)))
        base = self.base(batch)
        base_distance = torch.linalg.vector_norm(base, dim=-1, keepdim=True)
        parts.append(
            functional.relu(
                self.threat(
                    torch.cat(
                        [
                            batch["threat"].float(),
                            (batch["frame"].float() / (60 * samples.SECOND) / 10).unsqueeze(-1),
                            base,
                            base_distance,
                            torch.log1p(base_distance * 10),
                            torch.log1p(batch["vector_age"].float().clamp(min=0)).unsqueeze(-1),
                            has_vector,
                        ],
                        dim=-1,
                    )
                )
            )
        )
        entities = self.encoders(batch, base)
        for group in self.shape.groups():
            parts.append(_pool(entities[group], batch[f"{group}_mask"]))
        return self.torso(torch.cat(parts, dim=-1)), entities

    def given_answer(self, torso: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
        return functional.relu(
            self.given(torch.cat([torso, self.answer(answer.long().clamp(min=0))], dim=-1))
        )

    def threats(self, given: torch.Tensor, entities: dict, batch) -> torch.Tensor:
        """The logit of each open threat being the one answered (samples, threats)."""
        keys = self.threat_key(entities["threats"])
        logits = torch.einsum("bq,bnq->bn", self.threat_query(given), keys)
        if self.shape.scaled_pointers:
            logits = logits * (self.shape.query**-0.5)
        return logits.masked_fill(~batch["threats_mask"], NEGATIVE)

    def threat_place(self, batch, threat: torch.Tensor) -> torch.Tensor:
        """The place of each sample's `threat` (an index), in map units from the centre."""
        places = torch.stack([batch["threats_dx"], batch["threats_dz"]], dim=-1).float()
        index = threat.long().clamp(min=0).view(-1, 1, 1).expand(-1, 1, 2)
        return torch.gather(places, 1, index).squeeze(1)

    def given_threat_state(
        self, given: torch.Tensor, entities: dict, threat: torch.Tensor
    ) -> torch.Tensor:
        """The state after the answer, given the threat it answers."""
        encoded = entities["threats"]
        index = threat.long().clamp(min=0).view(-1, 1, 1).expand(-1, 1, encoded.shape[-1])
        chosen = torch.gather(encoded, 1, index).squeeze(1)
        return functional.relu(self.given_threat(torch.cat([given, chosen], dim=-1)))

    def units(
        self, given: torch.Tensor, entities: dict, batch, threat_place: torch.Tensor
    ) -> torch.Tensor:
        """The logit of each own army unit going (samples, units), keyed by the units'
        places against the threat at `threat_place` (samples, 2) as well; those an earlier
        gesture of the moment took are left out."""
        army = entities["army"]
        present = batch["army_mask"]
        keyed = torch.cat([army, group_means(army, batch["army_group"], present)], dim=-1)
        keys = self.unit_key(keyed)
        bias = self.unit_bias(keyed).squeeze(-1)
        relation = offsets(
            batch["army_dx"].float() - threat_place[:, :1],
            batch["army_dz"].float() - threat_place[:, 1:],
            self.base(batch) - threat_place / DISTANCE_SCALE,
        )
        keys = keys + self.relation_key(relation)
        bias = bias + self.relation_bias(relation).squeeze(-1)
        present = present & (batch["army_given"] == 0)
        dot = torch.einsum("bq,bnq->bn", self.unit_query(given), keys)
        if self.shape.scaled_pointers:
            dot = dot * (self.shape.query**-0.5)
        logits = dot + bias
        return logits.masked_fill(~present, NEGATIVE)

    def anchors(
        self,
        batch,
        entities: dict,
        chosen: torch.Tensor,
        threat_place: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The anchors of each sample given the `chosen` units (samples, units; 0 or 1):
        their encodings, keys' inputs by group, places (map units from the threat) and
        whether each is there."""
        count = chosen.shape[0]
        device = chosen.device
        weight = chosen.float() * batch["army_mask"].float()
        total = weight.sum(1, keepdim=True)
        any_chosen = total.squeeze(1) > 0
        units = torch.stack([batch["army_dx"], batch["army_dz"]], dim=-1).float()
        middle = (units * weight.unsqueeze(-1)).sum(1) / total.clamp(min=1.0)
        has_order = order_has_place(batch).float() * weight
        orders = torch.stack([batch["army_order_dx"], batch["army_order_dz"]], dim=-1).float()
        ordered = has_order.sum(1, keepdim=True)
        orders_middle = (orders * has_order.unsqueeze(-1)).sum(1) / ordered.clamp(min=1.0)
        base = torch.stack([batch["base_dx"], batch["base_dz"]], dim=-1).float()
        special_places = torch.stack(
            [threat_place, base, middle, orders_middle], dim=1
        )  # (samples, 4, 2)
        special_valid = torch.stack(
            [
                torch.ones(count, dtype=torch.bool, device=device),
                torch.ones(count, dtype=torch.bool, device=device),
                any_chosen,
                ordered.squeeze(1) > 0,
            ],
            dim=1,
        )
        base_scaled = self.base(batch)
        special = self.special.unsqueeze(0) + self.special_place(
            offsets(special_places[..., 0], special_places[..., 1], base_scaled)
        )
        encodings = [special]
        places = [special_places]
        valid = [special_valid]
        for group in self.shape.anchor_groups():
            encodings.append(entities[group])
            places.append(torch.stack([batch[f"{group}_dx"], batch[f"{group}_dz"]], dim=-1).float())
            valid.append(batch[f"{group}_mask"])
        return (
            torch.cat(encodings, dim=1),
            torch.cat(places, dim=1),
            torch.cat(valid, dim=1),
            special,
        )

    def where(
        self,
        given: torch.Tensor,
        batch,
        entities: dict,
        chosen: torch.Tensor,
        threat_place: torch.Tensor,
    ) -> dict:
        """The anchor logits given the answer and the `chosen` units, with the state the
        cell and command heads take, and the anchors' encodings and places."""
        weight = chosen.float() * batch["army_mask"].float()
        pooled = (entities["army"] * weight.unsqueeze(-1)).sum(1) / weight.sum(
            1, keepdim=True
        ).clamp(min=1.0)
        placed = functional.relu(self.placed(torch.cat([given, pooled], dim=-1)))
        encodings, places, valid, special = self.anchors(batch, entities, chosen, threat_place)
        keys = [self.anchor_keys["special"](special)]
        for group in self.shape.anchor_groups():
            keys.append(self.anchor_keys[group](entities[group]))
        logits = torch.einsum("bq,baq->ba", self.anchor_query(placed), torch.cat(keys, dim=1))
        if self.shape.scaled_pointers:
            logits = logits * (self.shape.query**-0.5)
        return {
            "anchor": logits.masked_fill(~valid, NEGATIVE),
            "placed": placed,
            "anchor_encodings": encodings,
            "anchor_places": places,
            "anchor_valid": valid,
        }

    def cell_logits(self, placed: torch.Tensor, encodings: torch.Tensor, anchor: torch.Tensor):
        index = anchor.clamp(min=0).view(-1, 1, 1).expand(-1, 1, encodings.shape[-1])
        chosen = torch.gather(encodings, 1, index).squeeze(1)
        return self.cell(torch.cat([placed, chosen], dim=-1))

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Every head's logits, the heads after ``what`` given the player's answer and the
        player's units (``army_chosen``)."""
        torso, entities = self.encode(batch)
        given = self.given_answer(torso, batch["answer"])
        out = {"what": self.what(torso)}
        out["threat"] = self.threats(given, entities, batch)
        threat_place = self.threat_place(batch, batch["threat_label"])
        given = self.given_threat_state(given, entities, batch["threat_label"])
        out["units"] = self.units(given, entities, batch, threat_place)
        out |= self.where(given, batch, entities, batch["army_chosen"], threat_place)
        out["command"] = self.command(out["placed"])
        return out


def weights(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def multiply_adds(shape: Shape) -> int:
    """About how many multiply-adds one decision takes with every entity slot full: what
    the library would compute on a CPU."""
    model = ArmyModel(shape)
    total = 0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            total += module.in_features * module.out_features
    for group, network in model.encoders.networks.items():
        once = sum(m.in_features * m.out_features for m in network if isinstance(m, nn.Linear))
        total += once * (samples.LIMITS[group] - 1)
    total += model.threat_key.in_features * shape.query * (samples.MAX_THREATS - 1)
    total += (8 * shape.query + 8) * (samples.MAX_ARMY - 1)
    army = samples.MAX_ARMY
    total += (model.unit_key.in_features * model.unit_key.out_features + 2 * shape.entity) * (
        army - 1
    )
    for group in shape.anchor_groups():
        key = model.anchor_keys[group]
        total += key.in_features * key.out_features * (samples.LIMITS[group] - 1)
    anchors = SPECIAL_ANCHORS + sum(samples.LIMITS[group] for group in shape.anchor_groups())
    total += shape.query * (army + anchors)
    return total
