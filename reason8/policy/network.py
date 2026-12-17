"""The policy network: what to do, on what and where, for the orders of one batch.

Inputs are the arrays of `reason8.policy.samples`. Every unit, feature and metal spot is
encoded on its own by a small two-layer network (`EntityEncoder`) and each group is pooled
by mean and maximum; with the team's vector and the strategy that gives the torso. There
is no memory across decisions.

With `Shape.attention_layers` above zero the encoded entities attend to each other
(`EntityAttention`, a standard pre-norm transformer encoder) before they are pooled and
before the pointers read them: each entity's encoding becomes a mix of its own and of the
encodings of the entities it finds relevant. One more token, made from the team's vector
and the strategy (which hold the deciding builder), goes in with them so that what the
builder is shapes what is attended to. With `Shape.attention_nearest` above zero only that
many entities, the nearest to the builder of all three kinds, attend to each other (and
to the context); the others keep their own encoding, so that they are still pooled and can
still be pointed at, and the cost of a decision no longer grows with the entities it sees.
`Shape.attention_spots` of the K are the metal spots nearest to the builder: units and
features are many more and nearer, and would leave few spots among the nearest otherwise.
With no layers, as by default, no entity sees another.

The orders of a batch are decided one after the other. For order k the torso is combined
with the previous order of the batch (its answer and where it was) and gives:

``what``
    the answer, among the answers of the shared definition, masked to those the builder can give;
``target``
    for a job, a pointer at one of the units or features (a dot product of a query with a
    key per entity, plus a learned function of the entity's distance to the previous
    order);
``spot``
    for an extractor, a pointer at a metal spot;
``anchor``, ``cell``, ``facing``
    for any other structure, a pointer at an anchor (the builder, the previous order, a
    unit of the team or its allies, a spot), a cell of the grid around it and a facing;
``stop``
    whether this is the last order of the batch;
``area``, ``radius``
    with `Shape.area_heads`, for a reclaim, repair or resurrection whether it is given on
    an area rather than one target, and the area's radius as one of
    `samples.RADIUS_BINS`; its middle is a place, as a structure's.

With `Shape.memories` the enemy structures the team remembers and its own structures it
lost recently are encoded one by one as well and pooled as two more groups; they do not
attend and cannot be pointed at. With `Shape.spot_levels` a metal spot's encoding knows
the level of the extractor on it. The numbers of the vector listed in
`Shape.numeric_dropped` are set to their mean, so that a network can be trained without
some of the inputs of the samples.

The heads after ``what`` are given the answer (in training the player's, in the game the
one drawn), and ``cell`` the anchor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace

import torch
from torch import nn
from torch.nn import functional

from reason8.policy import samples

DISTANCE_SCALE = 1000.0  # map units: offsets are given in thousands
TASKS = 8  # `WORK_TASKS` and none
SPOT_STATES = 4
SPOT_LEVELS = 3  # none, an extractor, an upgraded one
MEMORY_GROUPS = ("remembered", "lost")
FACINGS = 4
NEGATIVE = -1e9
#: The squared distance of an entity that is not there, beyond every one that is.
#: Leaves 10 bits of headroom for the slot tie-breaker used by `_nearest_indices`.
FARTHEST = 1 << 50
#: Multiplier separating squared map distance from the slot index tie-breaker (> 544 slots).
SLOT_STRIDE = 1024


def _nearest_indices(distance: torch.Tensor, count: int) -> torch.Tensor:
    """Indices of the `count` smallest distances along dim 1, ties broken by lower slot."""
    slots = torch.arange(distance.shape[1], device=distance.device, dtype=torch.int64).unsqueeze(0)
    key = distance * SLOT_STRIDE + slots
    return torch.topk(key, count, dim=1, largest=False, sorted=True).indices


@dataclass
class Shape:
    """The sizes of the network; recorded with its weights."""

    answers: int
    unit_types: int
    roles: int
    numeric: int
    categories: tuple[int, ...]  # categories of each categorical input, unknown included
    entity: int = 64
    entity_hidden: int = 32
    type_embedding: int = 24
    answer_embedding: int = 32
    vector: int = 128
    strategy: int = 64
    torso: int = 192
    query: int = 32
    cell_hidden: int = 64
    use_entities: bool = True
    use_strategy: bool = True
    attention_layers: int = 0  # layers of attention between the entities
    attention_heads: int = 4
    attention_nearest: int = 0  # entities nearest to the builder that attend (0: all)
    attention_spots: int = 0  # of those, the metal spots nearest to the builder at least
    scaled_pointers: bool = False
    memories: bool = False
    spot_levels: bool = False
    area_heads: bool = False
    #: With an answer's index, whether the player leaves the builder as it is is a yes or
    #: no of its own (``leave``), and the answer is chosen only among orders.
    leave_answer: int | None = None
    numeric_dropped: tuple[int, ...] = ()

    def to_json(self) -> dict:
        document = asdict(self)
        # files of policies without these stay as they were
        for name in ("memories", "spot_levels", "area_heads"):
            if not document[name]:
                del document[name]
        if self.leave_answer is None:
            del document["leave_answer"]
        if not self.numeric_dropped:
            del document["numeric_dropped"]
        else:
            document["numeric_dropped"] = list(self.numeric_dropped)
        if self.attention_layers == 0:
            del document["attention_layers"], document["attention_heads"]
        if self.attention_nearest == 0:
            del document["attention_nearest"]
        if self.attention_spots == 0:
            del document["attention_spots"]
        return document

    def widened(self, width: float) -> Shape:
        """The shape with every hidden size multiplied by `width`.

        The sizes the samples fix (answers, unit types, inputs) stay; the library takes every
        size from the policy's file, so a wider policy needs no change there.
        """
        sizes = (
            "entity",
            "entity_hidden",
            "type_embedding",
            "answer_embedding",
            "vector",
            "strategy",
            "torso",
            "query",
            "cell_hidden",
        )
        return replace(self, **{name: round(getattr(self, name) * width) for name in sizes})

    @classmethod
    def from_json(cls, document: Mapping) -> Shape:
        values = dict(document)
        values["categories"] = tuple(values["categories"])
        values["numeric_dropped"] = tuple(values.get("numeric_dropped", ()))
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class Regularisation:
    """What training hides from the network at random so that it cannot learn a game by
    heart; none of it is part of the policy, which plays and is scored with all of it.

    `dropout` zeroes that share of the numbers going into and coming out of the torso
    and of each entity's encoding; `attention_dropout` that share of what each layer of
    attention adds to an entity. `entity_dropout` hides that share of the entities, and
    `group_dropout` all entities of a group (units, features, spots, remembered or lost
    structures) in that share of the samples, from the other entities' attention and
    from the group's summary; a hidden entity stays one the pointers can choose, so that
    every answer can still be given."""

    dropout: float = 0.0
    attention_dropout: float = 0.0
    entity_dropout: float = 0.0
    group_dropout: float = 0.0


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class EntityAttention(nn.Module):
    """One layer of self-attention between the entities of each sample, then a two-layer
    network on each entity, both added to what goes in and both after a layer norm (a
    pre-norm transformer encoder layer). Entities that are not there are not attended to."""

    def __init__(self, size: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if size % heads:
            raise ValueError(f"an entity size of {size} does not split into {heads} heads")
        self.heads = heads
        self.dropout = dropout
        self.attention_norm = nn.LayerNorm(size)
        self.query_key_value = nn.Linear(size, 3 * size)
        self.attended = nn.Linear(size, size)
        self.feedforward_norm = nn.LayerNorm(size)
        self.feedforward = _mlp(size, 4 * size, size)

    def forward(self, tokens: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        count, length, size = tokens.shape
        mixed = self.query_key_value(self.attention_norm(tokens))
        query, key, value = mixed.view(count, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attended = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=present[:, None, None, :]
        )
        added = self.attended(attended.transpose(1, 2).reshape(count, length, size))
        tokens = tokens + functional.dropout(added, self.dropout, self.training)
        added = self.feedforward(self.feedforward_norm(tokens))
        return tokens + functional.dropout(added, self.dropout, self.training)


def _offsets(dx: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    """An entity's place relative to the builder: offsets, distance and its logarithm."""
    x, z = dx.float() / DISTANCE_SCALE, dz.float() / DISTANCE_SCALE
    distance = torch.sqrt(x * x + z * z)
    return torch.stack([x, z, distance, torch.log1p(distance * 10)], dim=-1)


def _pool(encoded: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Mean and maximum over the entities that are there (zeros when there are none)."""
    weight = present.unsqueeze(-1).float()
    count = weight.sum(1).clamp(min=1.0)
    mean = (encoded * weight).sum(1) / count
    largest = encoded.masked_fill(~present.unsqueeze(-1), NEGATIVE).amax(1)
    largest = torch.where(present.any(1, keepdim=True), largest, torch.zeros_like(largest))
    return torch.cat([mean, largest], dim=-1)


class EntityEncoders(nn.Module):
    """The per-entity networks of units, features and spots, and their keys."""

    def __init__(self, shape: Shape) -> None:
        super().__init__()
        self.unit_type = nn.Embedding(shape.unit_types + 1, shape.type_embedding)
        self.side = nn.Embedding(3, 4)
        self.task = nn.Embedding(TASKS + 1, 4)
        self.spot_state = nn.Embedding(SPOT_STATES, 4)
        unit_inputs = shape.type_embedding + 8 + 4 + 7
        feature_inputs = shape.type_embedding + 4 + 3
        spot_inputs = 4 + 4 + 1 + (SPOT_LEVELS if shape.spot_levels else 0)
        self.units = _mlp(unit_inputs, shape.entity_hidden, shape.entity)
        self.features = _mlp(feature_inputs, shape.entity_hidden, shape.entity)
        self.spots = _mlp(spot_inputs, shape.entity_hidden, shape.entity)
        self.shape = shape
        if shape.memories:
            memory_inputs = shape.type_embedding + 4 + 1
            self.remembered = _mlp(memory_inputs, shape.entity_hidden, shape.entity)
            self.lost = _mlp(memory_inputs, shape.entity_hidden, shape.entity)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        flags = batch["units_flags"].int()
        present = (flags & samples.UNIT_PRESENT) > 0
        health = batch["units_health"].int()
        known = health != samples.HEALTH_UNKNOWN
        unit_numbers = torch.stack(
            [
                torch.where(known, health.float() / 100, torch.zeros_like(health.float())),
                known.float(),
                batch["units_build"].float() / 100,
                batch["units_age"].float() / 75,
                ((flags & samples.UNIT_FINISHED) > 0).float(),
                ((flags & samples.UNIT_IN_SIGHT) > 0).float(),
                ((flags & samples.UNIT_MOVES) > 0).float(),
            ],
            dim=-1,
        )
        units = torch.cat(
            [
                self.unit_type(batch["units_type"].long().clamp(min=0)),
                self.side(batch["units_side"].long().clamp(0, 2)),
                self.task(batch["units_task"].long() + 1),
                _offsets(batch["units_dx"], batch["units_dz"]),
                unit_numbers,
            ],
            dim=-1,
        )
        feature_present = batch["features_present"] > 0
        wreck = batch["features_wreck"].long()
        features = torch.cat(
            [
                self.unit_type(torch.where(wreck >= 0, wreck, self.unit_type.num_embeddings - 1)),
                _offsets(batch["features_dx"], batch["features_dz"]),
                torch.log1p(batch["features_metal"].float().clamp(min=0)).unsqueeze(-1) / 5,
                torch.log1p(batch["features_energy"].float().clamp(min=0)).unsqueeze(-1) / 5,
                (wreck >= 0).float().unsqueeze(-1),
            ],
            dim=-1,
        )
        spot_state = batch["spots_state"].long()
        spot_present = spot_state >= 0
        spot_parts = [
            self.spot_state(spot_state.clamp(min=0)),
            _offsets(batch["spots_dx"], batch["spots_dz"]),
            (batch["spots_metal"].float() * 0.5).unsqueeze(-1),
        ]
        if self.shape.spot_levels:
            spot_parts.append(
                functional.one_hot(
                    batch["spots_level"].long().clamp(0, SPOT_LEVELS - 1), SPOT_LEVELS
                ).to(spot_parts[1].dtype)
            )
        encoded = {
            "units": self.units(units),
            "units_present": present,
            "features": self.features(features),
            "features_present": feature_present,
            "spots": self.spots(torch.cat(spot_parts, dim=-1)),
            "spots_present": spot_present,
        }
        if self.shape.memories:
            for group in MEMORY_GROUPS:
                kind = batch[f"{group}_type"].long()
                there = kind >= 0
                age = batch[f"{group}_age"].float() / 60
                rows = torch.cat(
                    [
                        self.unit_type(kind.clamp(min=0)),
                        _offsets(batch[f"{group}_dx"], batch[f"{group}_dz"]),
                        torch.log1p(age).unsqueeze(-1),
                    ],
                    dim=-1,
                )
                encoded[group] = getattr(self, group)(rows)
                encoded[f"{group}_present"] = there
        return encoded


class Policy(nn.Module):
    def __init__(self, shape: Shape, regularisation: Regularisation | None = None) -> None:
        super().__init__()
        self.shape = shape
        self.regularisation = regularisation or Regularisation()
        self.register_buffer("numeric_mean", torch.zeros(shape.numeric))
        self.register_buffer("numeric_scale", torch.ones(shape.numeric))
        kept = torch.ones(shape.numeric)
        kept[list(shape.numeric_dropped)] = 0.0
        self.register_buffer("numeric_kept", kept, persistent=False)
        self.categorical = nn.ModuleList(
            [nn.Embedding(count + 1, min(16, max(4, count // 4))) for count in shape.categories]
        )
        categorical = sum(embedding.embedding_dim for embedding in self.categorical)
        self.vector = nn.Linear(shape.numeric, shape.vector)
        torso_inputs = shape.vector + categorical
        if shape.use_strategy:
            self.role = nn.Embedding(shape.roles + 1, 16)
            strategy_inputs = (samples.OPENING + samples.FACTORIES) * 16
            strategy_inputs += len(samples.STRATEGY_MINUTES) * (shape.roles + 1) + 2
            self.strategy = nn.Linear(strategy_inputs, shape.strategy)
            torso_inputs += shape.strategy
        if shape.use_entities:
            self.entities = EntityEncoders(shape)
            if shape.attention_layers > 0:
                self.context = nn.Linear(torso_inputs, shape.entity)
                self.attention = nn.ModuleList(
                    EntityAttention(
                        shape.entity,
                        shape.attention_heads,
                        self.regularisation.attention_dropout,
                    )
                    for _ in range(shape.attention_layers)
                )
                self.attention_norm = nn.LayerNorm(shape.entity)
            torso_inputs += 6 * shape.entity
            if shape.memories:
                torso_inputs += 2 * len(MEMORY_GROUPS) * shape.entity
        self.torso = nn.Sequential(
            nn.Linear(torso_inputs, shape.torso),
            nn.ReLU(),
            nn.Linear(shape.torso, shape.torso),
            nn.ReLU(),
        )
        # the orders of the batch
        self.answer = nn.Embedding(shape.answers + 1, shape.answer_embedding)
        self.position = nn.Embedding(samples.SEQUENCE, 16)
        self.previous = nn.Linear(shape.answer_embedding + 3 + 16, shape.torso)
        self.order = nn.Linear(shape.torso, shape.torso)
        self.what = nn.Linear(shape.torso, shape.answers)
        self.given = nn.Linear(shape.torso + shape.answer_embedding, shape.torso)
        self.stop = nn.Linear(shape.torso, 1)
        self.facing = nn.Linear(shape.torso, FACINGS)
        if shape.area_heads:
            self.area = nn.Linear(shape.torso, 1)
            self.radius = nn.Linear(shape.torso, samples.RADIUS_BINS)
        if shape.leave_answer is not None:
            self.leave = nn.Linear(shape.torso, 1)
        if shape.use_entities:
            self.target_query = nn.Linear(shape.torso, shape.query)
            self.spot_query = nn.Linear(shape.torso, shape.query)
            self.anchor_query = nn.Linear(shape.torso, shape.query)
            self.unit_key = nn.Linear(shape.entity, shape.query)
            self.feature_key = nn.Linear(shape.entity, shape.query)
            self.spot_key = nn.Linear(shape.entity, shape.query)
            self.special_anchors = nn.Parameter(torch.zeros(2, shape.entity))
            self.special_key = nn.Linear(shape.entity, shape.query)
            self.near_previous = _mlp(2, 8, 1)
            self.cell = nn.Sequential(
                nn.Linear(shape.torso + shape.entity, shape.cell_hidden),
                nn.ReLU(),
                nn.Linear(shape.cell_hidden, samples.GRID * samples.GRID),
            )

    def set_normalisation(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        self.numeric_mean.copy_(mean)
        self.numeric_scale.copy_(scale)

    def encode(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """The torso of each sample, and the encoded entities."""
        numeric = (batch["numeric"].float() - self.numeric_mean) / self.numeric_scale
        if self.shape.numeric_dropped:
            numeric = numeric * self.numeric_kept
        parts = [self.vector(numeric)]
        categorical = batch["categorical"].long()
        for column, embedding in enumerate(self.categorical):
            parts.append(embedding(categorical[:, column].clamp(0, embedding.num_embeddings - 1)))
        if self.shape.use_strategy:
            opening = batch["strategy_opening"].long()
            factories = batch["strategy_factories"].long()
            sequence = torch.cat([opening, factories], dim=1)
            roles = self.role(torch.where(sequence >= 0, sequence, self.shape.roles))
            had = batch["strategy_roles"].float()
            known = batch["strategy_known"].float()
            keep_opening = batch["keep_opening"].float()
            keep_counts = batch["keep_counts"].float()
            roles = roles * keep_opening[:, None, None]
            had = had * (known * keep_counts[:, None]).unsqueeze(-1)
            known_counts = known * keep_counts[:, None]
            strategy = torch.cat(
                [
                    roles.flatten(1),
                    torch.cat([had, known_counts.unsqueeze(-1)], dim=-1).flatten(1),
                    keep_opening.unsqueeze(-1),
                    keep_counts.unsqueeze(-1),
                ],
                dim=-1,
            )
            parts.append(self.strategy(strategy))
        entities: dict = {}
        if self.shape.use_entities:
            groups = ("units", "features", "spots")
            if self.shape.memories:
                groups = (*groups, *MEMORY_GROUPS)
            entities = self.entities(batch)
            seen = self.hide(entities, groups)
            if self.shape.attention_layers > 0:
                seen = self.attend(seen, torch.cat(parts, dim=-1), batch)
            for group in groups:
                parts.append(_pool(seen[group], seen[f"{group}_present"]))
                # the pointers choose among every entity there, hidden or not
                entities[group] = seen[group]
        dropout = self.regularisation.dropout if self.training else 0.0
        torso = self.torso(functional.dropout(torch.cat(parts, dim=-1), dropout))
        return functional.dropout(torso, dropout), entities

    def hide(self, entities: dict, groups: Sequence[str]) -> dict:
        """`entities` as training lets the network see them (`Regularisation`)."""
        rates = self.regularisation
        if not self.training:
            return dict(entities)
        seen = dict(entities)
        for group in groups:
            rows = functional.dropout(entities[group], rates.dropout)
            present = entities[f"{group}_present"]
            if rates.entity_dropout > 0:
                present = present & (torch.rand_like(rows[..., 0]) >= rates.entity_dropout)
            if rates.group_dropout > 0:
                shown = torch.rand_like(rows[:, :1, 0]) >= rates.group_dropout
                present = present & shown
            seen[group] = rows
            seen[f"{group}_present"] = present
        return seen

    def attend(
        self, entities: dict, context: torch.Tensor, batch: Mapping[str, torch.Tensor]
    ) -> dict:
        """`entities` after they attended to each other and to a token made of `context`,
        the torso's inputs other than the entities (the team's vector and the strategy);
        with `Shape.attention_nearest`, only that many, the nearest to the builder, with at
        least the `Shape.attention_spots` nearest metal spots among them."""
        groups = ("units", "features", "spots")
        rows = torch.cat([entities[group] for group in groups], dim=1)
        present = torch.cat([entities[f"{group}_present"] for group in groups], dim=1)
        nearest = self.shape.attention_nearest
        chosen = None
        if 0 < nearest < rows.shape[1]:
            # squared distances in whole map units, exact, and ties taken in slot order
            # (a stable sort), so that the library chooses the same entities
            dx = torch.cat([batch[f"{group}_dx"] for group in groups], dim=1).long()
            dz = torch.cat([batch[f"{group}_dz"] for group in groups], dim=1).long()
            distance = (dx * dx + dz * dz).masked_fill(~present, FARTHEST)
            spots = min(self.shape.attention_spots, nearest, entities["spots"].shape[1])
            if spots > 0:
                first = rows.shape[1] - entities["spots"].shape[1]
                spot_distance = distance[:, first:]
                ahead = torch.zeros_like(spot_distance, dtype=torch.bool)
                ahead = ahead.scatter(1, _nearest_indices(spot_distance, spots), True)
                ahead = ahead & entities["spots_present"]
                # the nearest spots go first, then the nearest of everything else
                distance = torch.cat(
                    [distance[:, :first], spot_distance.masked_fill(ahead, -1)], dim=1
                )
            chosen = _nearest_indices(distance, nearest)
            tokens = torch.gather(rows, 1, chosen.unsqueeze(-1).expand(-1, -1, rows.shape[-1]))
            attending = torch.gather(present, 1, chosen)
        else:
            tokens, attending = rows, present
        tokens = torch.cat([self.context(context).unsqueeze(1), tokens], dim=1)
        attending = torch.cat([torch.ones_like(attending[:, :1]), attending], dim=1)
        for layer in self.attention:
            tokens = layer(tokens, attending)
        if chosen is None:
            rows = tokens[:, 1:]
        else:
            index = chosen.unsqueeze(-1).expand(-1, -1, rows.shape[-1])
            rows = rows.scatter(1, index, tokens[:, 1:].to(rows.dtype))
        rows = self.attention_norm(rows)
        sizes = [entities[group].shape[1] for group in groups]
        attended = dict(entities)
        attended.update(zip(groups, rows.split(sizes, dim=1), strict=True))
        return attended

    def orders(
        self, torso: torch.Tensor, batch: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The state of each order of the batch (samples, orders, torso) given the orders
        before it, and of each order given its own answer as well."""
        what = batch["orders_what"].long()
        length = what.shape[1]
        previous_what = torch.cat(
            [torch.full_like(what[:, :1], self.shape.answers), what[:, :-1]], dim=1
        ).clamp(min=0)
        has = batch["orders_has_place"].float()
        dx = batch["orders_dx"].float() / DISTANCE_SCALE * has
        dz = batch["orders_dz"].float() / DISTANCE_SCALE * has
        previous_place = torch.stack([dx, dz, has], dim=-1)
        previous_place = torch.cat(
            [torch.zeros_like(previous_place[:, :1]), previous_place[:, :-1]], dim=1
        )
        positions = self.position(torch.arange(length, device=torso.device)).expand(
            what.shape[0], -1, -1
        )
        state = torso.unsqueeze(1) + self.previous(
            torch.cat([self.answer(previous_what), previous_place, positions], dim=-1)
        )
        state = functional.relu(self.order(functional.relu(state)))
        given = functional.relu(
            self.given(torch.cat([state, self.answer(what.clamp(min=0))], dim=-1))
        )
        return state, given

    def decode(
        self,
        torso: torch.Tensor,
        entities: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """The logits of every head for every order of the batch from pre-encoded
        `torso` and `entities`."""
        state, given = self.orders(torso, batch)
        out = {
            "what": self.what(state),
            "stop": self.stop(given).squeeze(-1),
            "facing": self.facing(given),
        }
        if self.shape.area_heads:
            out["area"] = self.area(given).squeeze(-1)
            out["radius"] = self.radius(given)
        if self.shape.leave_answer is not None:
            out["leave"] = self.leave(torso).squeeze(-1)
        if not self.shape.use_entities:
            return out
        units_key = self.unit_key(entities["units"])
        features_key = self.feature_key(entities["features"])
        spots_key = self.spot_key(entities["spots"])
        # targets: units then features, with a bias for being near the previous order
        keys = torch.cat([units_key, features_key], dim=1)
        present = torch.cat([entities["units_present"], entities["features_present"]], dim=1)
        target = torch.einsum("bkq,beq->bke", self.target_query(given), keys)
        if self.shape.scaled_pointers:
            target = target * (self.shape.query**-0.5)
        offsets = torch.cat(
            [
                torch.stack([batch["units_dx"], batch["units_dz"]], dim=-1),
                torch.stack([batch["features_dx"], batch["features_dz"]], dim=-1),
            ],
            dim=1,
        ).float()
        has = batch["orders_has_place"].float()
        previous = torch.stack([batch["orders_dx"], batch["orders_dz"]], dim=-1).float()
        previous = torch.cat([torch.zeros_like(previous[:, :1]), previous[:, :-1]], dim=1)
        previous_has = torch.cat([torch.zeros_like(has[:, :1]), has[:, :-1]], dim=1)
        apart = torch.linalg.vector_norm(offsets.unsqueeze(1) - previous.unsqueeze(2), dim=-1)
        near = torch.stack(
            [torch.log1p(apart / 100), previous_has.unsqueeze(-1).expand_as(apart)], dim=-1
        )
        target = target + self.near_previous(near).squeeze(-1) * previous_has.unsqueeze(-1)
        out["target"] = target.masked_fill(~present.unsqueeze(1), NEGATIVE)
        spot = torch.einsum("bkq,beq->bke", self.spot_query(given), spots_key)
        if self.shape.scaled_pointers:
            spot = spot * (self.shape.query**-0.5)
        out["spot"] = spot.masked_fill(~entities["spots_present"].unsqueeze(1), NEGATIVE)
        # anchors: the builder, the previous order, friendly units, spots, with the keys
        # of the targets and spots
        special = self.special_anchors.unsqueeze(0).expand(torso.shape[0], -1, -1)
        anchor_entities = torch.cat([special, entities["units"], entities["spots"]], dim=1)
        anchor_keys = torch.cat([self.special_key(special), units_key, spots_key], dim=1)
        anchor = torch.einsum("bkq,beq->bke", self.anchor_query(given), anchor_keys)
        if self.shape.scaled_pointers:
            anchor = anchor * (self.shape.query**-0.5)
        friendly = entities["units_present"] & (batch["units_side"] <= 1)
        anchor_valid = torch.cat(
            [
                torch.ones_like(friendly[:, :1]),
                torch.zeros_like(friendly[:, :1]),
                friendly,
                entities["spots_present"],
            ],
            dim=1,
        )
        anchor_valid = anchor_valid.unsqueeze(1).expand(-1, given.shape[1], -1).clone()
        anchor_valid[:, :, samples.ANCHOR_PREVIOUS] = previous_has > 0
        out["anchor"] = anchor.masked_fill(~anchor_valid, NEGATIVE)
        out["anchor_entities"] = anchor_entities
        out["given"] = given
        return out

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The logits of every head for every order of the batch, the player's answers
        given to the heads after ``what``, and the player's anchors to ``cell``."""
        torso, entities = self.encode(batch)
        return self.decode(torso, entities, batch)

    def cell_logits(
        self, given: torch.Tensor, anchor_entities: torch.Tensor, anchors: torch.Tensor
    ) -> torch.Tensor:
        """The cell logits of each order around the anchor at index `anchors` (samples,
        orders) of `anchor_entities`."""
        index = anchors.clamp(min=0).unsqueeze(-1).expand(-1, -1, anchor_entities.shape[-1])
        chosen = torch.gather(anchor_entities, 1, index)
        return self.cell(torch.cat([given, chosen], dim=-1))


def weights(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def multiply_adds(shape: Shape) -> int:
    """About how many multiply-adds one decision of one order takes, for every entity at
    the most the samples keep: what the library would compute on a CPU."""
    model = Policy(shape)
    total = 0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            total += module.in_features * module.out_features
    if shape.use_entities:
        encoders = model.entities
        per_entity = {
            "units": encoders.units,
            "features": encoders.features,
            "spots": encoders.spots,
        }
        counts = {
            "units": samples.MAX_UNITS,
            "features": samples.MAX_FEATURES,
            "spots": samples.MAX_SPOTS,
        }
        if shape.memories:
            # encoded each, read only by their summaries: no attention, no pointer
            per_entity |= {"remembered": encoders.remembered, "lost": encoders.lost}
            counts |= {"remembered": samples.MAX_REMEMBERED, "lost": samples.MAX_LOST}
        for group, network in per_entity.items():
            once = sum(m.in_features * m.out_features for m in network if isinstance(m, nn.Linear))
            total += once * (counts[group] - 1)
        keys = (model.unit_key, model.feature_key, model.spot_key)
        pointed = ("units", "features", "spots")
        for key, group in zip(keys, pointed, strict=True):
            total += key.in_features * key.out_features * (counts[group] - 1)
        # the dot products of the three pointers
        total += 3 * shape.query * (samples.MAX_UNITS + samples.MAX_FEATURES + samples.ANCHORS)
        if shape.attention_layers > 0:
            tokens = 1 + sum(counts[group] for group in pointed)
            if shape.attention_nearest > 0:
                tokens = 1 + min(shape.attention_nearest, tokens - 1)
            for layer in model.attention:
                once = sum(
                    m.in_features * m.out_features
                    for m in layer.modules()
                    if isinstance(m, nn.Linear)
                )
                total += once * (tokens - 1)
                total += 2 * tokens * tokens * shape.entity  # scores and the weighted sums
    return total
