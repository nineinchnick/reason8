# The neural policy's file

The file the bot's library reads the neural policy of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
from, how the library evaluates it, and the test vectors that check it. The
network and its training are in
[`neural-policy.md`](../research/neural-policy.md); the code is
`reason8/policy/export.py` and `ai/native/Policy.h`.
[Machine-learning terms](architecture.md#the-terms).

```sh
# the file the bot plays: data/models/neural_policy_v4_attention_seed1.r8policy
uv run reason8 policy export data/models/neural_policy_v4_attention_seed1.pt

# the test vectors every build of the library checks (tests/models/)
uv run reason8 policy vectors
uv run reason8 policy vectors --attention
# the same for the trained policy, on 64 validation steps, next to its file
uv run reason8 policy vectors --model data/models/neural_policy_v4_attention_seed1.pt
```

## The format

`reason8.neural-policy/2`, one binary file:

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
  only a policy with entities and without the strategy summary. A policy whose
  entities attend to each other has `attention_layers` and `attention_heads`,
  and with `attention_nearest` only that many entities attend, the nearest to
  the builder, the `attention_spots` nearest metal spots among them; a policy
  without attention leaves these out. The library refuses a policy with
  attention but without `attention_nearest` (or with one as large as all 544
  entity slots): every entity attending would take many times the 5 ms a
  decision may take.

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

`neural_policy_v4_attention_seed1.r8policy` is 2.71 MB: 667,207 floats (the
666,203 weights and the vector's normalisation) and a 42 KB header.

Format 1 was the same without attention. The library still reads a file of
format 1, as one without attention; it refuses one that has attention.

## Evaluating it

`ai/native/Policy.h` reads the file with BARb's jsoncpp for the header and
computes what `reason8/policy/network.py` computes, in 32-bit floats, without
a library:

1. `Encode`: the inputs of one decision, encoded as a sample (`PolicyInputs`),
   give the torso and every unit's, feature's and metal spot's encoding and
   keys, once per decision. With attention, `Attend` chooses the entities that
   attend as PyTorch does: by their squared distance from the builder in whole
   map units, the nearest metal spots first, ties to the lower slot, with a
   partial sort. They and a token made of the vector and its categories attend
   to each other before the groups are pooled;
2. for each order of the batch, one after the other: `Order` gives the state
   from the torso and the order before it, `What` the answer's logits; once
   the answer is chosen, `Given` the state the other heads read: `Stop`,
   `Facing`, `Targets` (the units' slots, then the features'), `Spots`,
   `Anchors` (the builder, the previous order, the units, the spots) and
   `Cells` around one anchor.

A logit that cannot be chosen (no entity in the slot, an enemy unit as an
anchor) is −10⁹, as in PyTorch. One file is read once per process and shared
by its AIs.

## Test vectors

`tests/models/policy_vectors.json` holds 4 decisions of a small network with
random weights (`policy_vectors.r8policy`, 33 KB) on random inputs: units of
every side, task and flag, health known and not, wrecks and other features,
metal spots of every state, and batches of one to three orders with and
without places. `policy_attention_vectors.json` holds the same for a network
whose entities attend in two layers, the 24 nearest with the 6 nearest metal
spots among them: fewer than the inputs have, so that the choice is checked,
with 3 more decisions where it is hard (ties at the cut, fewer entities than
attend, every entity on the builder). Each decision has:

`inputs`
: The sample's arrays as `reason8.policy.samples` stores them, the entity
  arrays without their empty slots.

`orders`
: For each order of the batch, given the orders before it: its `answer` and
  place (`dx`, `dz`, `has_place`), and the logits of `what`, `stop`, `facing`,
  `target`, `spot` and `anchors`, and of `cell` around the `anchor` the
  network finds most likely.

The library must reproduce every logit within `tolerance` (2 × 10⁻⁴ of the
value, at least of 1). `ai/native/test_policy.cpp` checks them on every build
of the library, for Linux and Windows, and reports what loading and deciding
take; the Python tests check that the committed file still gives the committed
logits. With `--model` the vectors are the first 64 steps of the validation
samples, written next to the model with its file.

For `neural_policy_v4_attention_seed1`, all 74 orders of the 64 validation
steps are reproduced.

## In the bot

`reason8 bot build` copies the file to `reason8/policy.r8policy` in the AI
folder: by default `neural_policy_v4_attention_seed1` from the data
directory's `models/`, another with `--policy`. It is the only model in the
default build
([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md));
without the file the build stops. The library reads it, gathers its inputs
from the game as the samples hold them, masks and draws its answers, takes the
target, metal spot or place it scores highest among those the game allows, and
queues the later orders of a batch until its stop answer
([`in-game.md`](in-game.md#when-the-model-decides)).
