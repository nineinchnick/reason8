# The army model's file

The file the bot's library reads the army model of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
from, how the library evaluates it, and the test vectors that check it. The
network and its training are in [`army-model.md`](../research/army-model.md);
what the bot does with it in experiments is in
[`in-game.md`](in-game.md#answering-threats).
[Machine-learning terms](architecture.md#the-terms). The code is
`reason8/army/export.py`, `ai/native/Network.h` and `ai/native/ArmyModel.h`.

```sh
# export the optional army_v2 model using the samples it was trained on
uv run reason8 army export data/models/army_v2.pt --samples data/cache/army_samples_v2

# the test vectors every build of the library checks (tests/models/)
uv run reason8 army vectors
# the same for the trained model, on 64 validation points, next to its file
uv run reason8 army vectors --model data/models/army_v2.pt --samples data/cache/army_samples_v2
```

When exporting another trained file, pass the sample directory it used. The
current preparation command defaults to `data/cache/army_samples_v6`.

## The format

`reason8.army-model/2`, the layout of the
[policy's file](policy-file.md#the-format) under its own magic bytes:

1. the 8 bytes `R8ARMYMD`;
2. the length of the header in bytes, a little-endian 32-bit number;
3. the header, JSON;
4. the numbers of every tensor, little-endian 32-bit floats, row-major, one
   tensor after the other.

The header holds:

`format`, `name`
: The format and the model's name.

`shape`
: The network's sizes and which inputs it uses (`reason8.army.network.Shape`):
  a model trained without some groups of entities is read and evaluated as
  well.

`inputs`
: What the inputs are, in the order the network reads them: `answers` (send,
  pull back, move in place, another order, nothing), `commands` (move,
  attack-move), `threat_features` (the moment's features: gestures before,
  threats, threats open, seconds since the last moment), `threat_numbers`
  (each open threat's numbers besides its place, kinds and whether it was
  answered) and `threat_kinds`, `numeric` (the names of the team vector's
  numbers) and `categorical` (each category's name and values), `unit_types`
  with each one's class (`type_class`, an index of `classes`), `radar_type`
  and `order_commands` (the commands of a unit's current order).

`settings`
: The sizes of a sample: 64 own army units, 32 enemies, 24 hurt units, 24
  remembered enemies, 16 allied units, 8 open threats, 3 gestures a moment; a
  grid of 16 × 16 cells of 64 map units; 16 kept groups; remembered ages in
  units of 4 s; 4 special anchors and the groups whose entities are anchors.
  The library refuses a file whose sizes, answers or threat features are not
  its own. `state_format` is the state format of the entities the model was
  trained on, as in the policy's file
  ([`policy-file.md`](policy-file.md#the-format)): `reason8 army export` reads
  it from the policy table the army table was built on. A file without it is
  of format 7, as `army_v2`'s.

`skill_quantiles`
: The skill quantiles of training, from the definition of the inputs and
  answers whose team vector it shares
  ([`context-dataset.md`](context-dataset.md#the-inputs-and-answers-the-models-share)).

`training`
: When and from which code and samples it was trained, its weights and its
  multiply-adds a decision.

`tensors`, `floats`
: Every tensor's name (as PyTorch's `state_dict` names it), shape and offset
  in floats from the start of the numbers, and how many floats there are. The
  class of every unit type, an integer buffer of the network, is written as
  floats too.

`army_v2.r8army` is 2.03 MB: 501,116 floats (the 499,841 weights, the vector's
normalisation and the classes of the unit types) and a 22 KB header. A file of
format 1, such as `army_v1_converged.r8army`, the model that answered one
threat at a time, or one whose moment features or sizes are not the library's,
is refused when it is read.

## Evaluating it

`ai/native/ArmyModel.h` reads the file with the reader the policy uses
(`Network.h`, BARb's jsoncpp for the header) and computes what
`reason8/army/network.py` computes, in 32-bit floats, without a library, head
after head:

1. `Encode`: the inputs of one gesture of a moment, encoded as a sample
   (`ArmyInputs`), give the torso and every entity's encoding;
2. `What`: the answer's logits;
3. `Given`, once the answer is chosen: the state the other heads read;
   `Threats`, one logit per open threat, and `GivenThreat`, once it is chosen,
   the state after it;
4. `Units`: one logit per own army unit, from a key per unit that holds the
   mean of its kept group and the unit's place against the chosen threat, and
   a unit an earlier gesture of the moment took cannot be chosen;
5. `Where`, once the units are chosen: the anchors' logits (the chosen
   threat's latest event, the base, the units' middle, the middle of their
   current orders, then the hurt units, the enemy seen and the remembered
   enemy), their places, and the state `Cells` (around one anchor) and
   `Command` read.

A logit that cannot be chosen (no unit in the slot, no units chosen for their
middle, no current order with a place) is −10⁹, as in PyTorch. Every tensor's
shape is checked when the file is read: a file that is cut short, of another
kind, or whose tensors do not fit what the evaluation reads fails the load,
and the bot then plays without the army model, saying so in its log. One file
is read once per process and shared by its AIs.

## Test vectors

`tests/models/army_vectors.json` holds 5 decisions of a small model with
random weights (`army_vectors.r8army`, 31 KB) on random inputs: entities of
every group, unknown types and health, current orders with and without a
place, kept groups, a point without a team vector, open threats, units and
threats an earlier gesture of the moment took, and a threat named and not.
Each decision has:

`inputs`
: The sample's arrays as `reason8.army.samples` stores them, the entity arrays
  without their empty slots.

`what`, `answer`, `threats`, `threat`, `units`, `chosen`
: The answer's logits; the answer the later heads are given (the sample's when
  it moves units, else a send); the threats' logits given it and the threat
  the later heads are given (the sample's, else the most likely); the units'
  logits; the units given to `Where` (the sample's, else those the network
  gives more than an even chance).

`anchors`, `anchor`, `cell`, `command`
: The anchors' logits given the units, the most likely anchor, and the logits
  of the cells around it and of the command.

The library must reproduce every logit within `tolerance` (2 × 10⁻⁴ of the
value, at least of 1) and the most likely anchor. `ai/native/test_army.cpp`
checks them on every build of the library, for Linux and Windows, and that
malformed files are refused; the Python tests check that the committed file
still gives the committed logits. With `--model` the vectors are the first 64
points of the validation samples, written next to the model with its file.

For `army_v2`, all 64 validation points are reproduced. Reading the file takes
7 ms; a gesture (the encoding and every head once) 0.48 ms on one core of the
development machine, built with `-O2`, beside 7 game simulations.
