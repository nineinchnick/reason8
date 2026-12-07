# The neural policy's file

The file the bot's library reads the neural policy of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
from, how the library evaluates it, and the test vectors that check it. The
network and its training are in
[`neural-policy.md`](../research/neural-policy.md); the code is
`reason8/policy/export.py` and `ai/native/Policy.h`.
[Machine-learning terms](architecture.md#the-terms).

```sh
# the file the bot plays: data/models/neural_policy_v2_no_strategy.r8policy
uv run reason8 policy export data/models/neural_policy_v2_no_strategy.pt

# the test vectors every build of the library checks (tests/models/)
uv run reason8 policy vectors
# the same for the trained policy, on 64 validation steps, next to its file
uv run reason8 policy vectors --model data/models/neural_policy_v2_no_strategy.pt
```

## The format

`reason8.neural-policy/1`, one binary file:

1. the 8 bytes `R8POLICY`;
2. the length of the header in bytes, a little-endian 32-bit number;
3. the header, JSON;
4. the numbers of every tensor, little-endian 32-bit floats, row-major, one
   tensor after the other.

The header holds:

`format`, `name`
: The format and the model's name.

`shape`
: The network's sizes (`reason8.policy.network.Shape`). The library evaluates
  only a policy with entities and without the strategy summary. `quantities`,
  the buckets of how many units a factory order queues, is 0 (or missing) for
  a policy without the factory queue's heads. `queue_slots`, the slots of a
  factory's queue the network reads, and `remove_classes`, the classes of
  `remove`, are 0 (or missing) for a policy without the factory visits' inputs
  and heads.

`factory_queue`
: Only with the factory queue's heads: `units`, the units the library queues
  for each quantity bucket
  ([`context-dataset.md`](context-dataset.md#how-many-units-a-factory-order-queued-and-repeat)).

`factory_visits`
: Only with the factory visits' heads: `poll_frames`, how often the library
  asks a busy factory whether to come back to it (300 frames, 10 s; the
  library refuses more than an hour); `queue_slots`, as in `shape`;
  `remove_units`, the units each class of `remove` takes off a slot of the
  queue, 0 for none and −1 for every unit of it
  ([`context-dataset.md`](context-dataset.md#coming-back-to-a-busy-factory)):
  `[0, 1, 2, 3, 5, 10, 15, 20, 100, -1]`.

`inputs`
: What the inputs are, in the order the network reads them: `answers` (the 561
  answers, `<unknown>` last), `numeric` (the names of the vector's numbers),
  `categorical` (each categorical input's name and categories), all as the
  definition of the inputs and answers has them
  ([`context-dataset.md`](context-dataset.md#the-inputs-and-answers-the-models-share)),
  `unit_types` (the entities' types, the radar blip's among them),
  `extractors`, `radar_blip` and `work_tasks`.

`settings`
: The sizes of a sample: 128 units, 256 features, 160 metal spots, 16 orders
  of a batch, a grid of 24 × 24 cells of 32 map units, offsets in thousands of
  map units. The library refuses a file whose sizes are not its own.
  `state_format` is the state format of the entities the policy was trained
  on, which `reason8 policy export` reads from the policy table the samples
  were made from: 8 when the table's training games have positions each
  second, else 7. The library gives the policy the entities of that format
  ([`in-game.md`](in-game.md#the-entities)). If the setting is missing, the
  reader uses format 7. It refuses formats the library cannot give.

`skill_quantiles`
: The skill quantiles of training, from the definition of the inputs and
  answers
  ([`context-dataset.md`](context-dataset.md#the-inputs-and-answers-the-models-share)):
  the bot is told the 0.9 quantile when the AI option `skill` is empty.

`training`
: When and from which code and samples it was trained, its weights and its
  multiply-adds a decision.

`tensors`, `floats`
: Every tensor's name (as PyTorch's `state_dict` names it), shape and offset
  in floats from the start of the numbers, and how many floats there are.

`neural_policy_v2_no_strategy.r8policy` is 2.26 MB: 554,631 floats (the
553,627 weights and the vector's normalisation) and a 39 KB header.

## Evaluating it

`ai/native/Policy.h` reads the file with BARb's jsoncpp for the header and
computes what `reason8/policy/network.py` computes, in 32-bit floats, without
a library:

1. `Encode`: the inputs of one decision, encoded as a sample (`PolicyInputs`),
   give the torso and every unit's, feature's and metal spot's encoding and
   keys, once per decision. A policy with the factory visits' heads also
   encodes each slot of the factory's queue (`queue_slot`, the answer's
   embedding and the units into the layers `queue.0` and `queue.2`), pools
   them as the entities and reads, after them, whether the factory is on
   repeat and the seconds since its last order;
2. in such a policy, from the torso: `Act` (the logit of coming back to the
   busy factory now), `Adds` (of that visit queueing a unit), `Remove` (the
   logits of each `remove` class for each slot of the queue: `remove.0`,
   `remove.2` over the torso and the slot's encoding) and `VisitRepeat`
   (`visit_repeat`, of the factory being on repeat when the visit ends);
3. for each order of the batch, one after the other: `Order` gives the state
   from the torso and the order before it, `What` the answer's logits; once
   the answer is chosen, `Given` the state the other heads read: `Stop`,
   `Facing`, `Targets` (the units' slots, then the features'), `Spots`,
   `Anchors` (the builder, the previous order, the units, the spots), `Cells`
   around one anchor, and for a factory's order `Quantity` (a logit for each
   bucket) and `Repeat`.

A logit that cannot be chosen (no entity in the slot, an enemy unit as an
anchor) is −10⁹, as in PyTorch. One file is read once per process and shared
by its AIs.

## Test vectors

`tests/models/policy_vectors.json` holds 4 decisions of a small network with
random weights, the factory queue's heads and the factory visits' heads
(`policy_vectors.r8policy`, 37 KB) on random inputs: units of every side, task
and flag, health known and not, wrecks and other features, metal spots of
every state, and batches of one to three orders with and without places,
factory queues of one to eight slots and the last decision's empty, of a
factory never given an order. Each decision has:

`inputs`
: The sample's arrays as `reason8.policy.samples` stores them, the entity
  arrays without their empty slots; the factory's queue as `queue_what` and
  `queue_units` (its present slots), `factory_repeat` and `factory_since`.

`act`, `adds`, `remove`, `visit_repeat`
: The logits of the factory visits' heads: one each for `act`, `adds` and
  `visit_repeat`, and for `remove` those of every class for each present slot,
  slot after slot.

`orders`
: For each order of the batch, given the orders before it: its `answer` and
  place (`dx`, `dz`, `has_place`), and the logits of `what`, `stop`, `facing`,
  `target`, `spot` and `anchors`, of `cell` around the `anchor` the network
  finds most likely, and with the factory queue's heads of `quantity` and
  `repeat`.

The library must reproduce every logit within `tolerance` (2 × 10⁻⁴ of the
value, at least of 1). `ai/native/test_policy.cpp` checks them on every build
of the library, for Linux and Windows, and reports what loading and deciding
take; the Python tests check that the committed file still gives the committed
logits. With `--model` the vectors are the first 64 steps of the validation
samples, written next to the model with its file.

For `neural_policy_v2_no_strategy`, all 74 orders of the 64 validation steps
are reproduced.

## In the bot

`reason8 bot build` copies the file to `reason8/policy.r8policy` in the AI
folder: by default `neural_policy_v2_no_strategy` from the data directory's
`models/`, another with `--policy`. It is the only model in the default build
([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md));
without the file the build stops. The library reads it, gathers its inputs
from the game as the samples hold them, masks and draws its answers, takes the
target, metal spot or place it scores highest among those the game allows, and
queues the later orders of a batch until its stop answer
([`in-game.md`](in-game.md#when-the-model-decides)).
