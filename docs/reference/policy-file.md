# The neural policy's file

The file the bot's library reads the neural policy of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
from, how the library evaluates it via ONNX Runtime
([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)),
and the test vectors that check it. The network and its training are in
[`neural-policy.md`](../research/neural-policy.md); the code is
`reason8/policy/export.py`, `ai/native/OnnxPolicy.h`,
`ai/native/OnnxPolicy.cpp` and `ai/native/Policy.h`.
[Machine-learning terms](architecture.md#the-terms).

```sh
# the ONNX Runtime bundle the bot plays: data/models/neural_policy_v4_attention_stage2_opt1_v4.r8onnx
uv run reason8 policy export data/models/neural_policy_v4_attention_stage2_opt1_v4.pt

# the test vectors every build of the library checks (tests/models/)
uv run reason8 policy vectors
uv run reason8 policy vectors --attention
uv run reason8 policy vectors --factory
# the same for the trained policy, on 64 validation steps, next to its file
uv run reason8 policy vectors --model data/models/neural_policy_v4_attention_stage2_opt1_v4.pt
```

## The ONNX Runtime bundle (`.r8onnx`)

`reason8.neural-policy-onnx/1`, or `/2` for a policy that also answers about a
[factory's queue](#answers-about-a-factorys-queue), one binary file:

1. the 8 bytes `R8ONNX01`;
2. the length of the header in bytes, a little-endian 32-bit number;
3. the header, JSON;
4. four serialized ONNX graphs (opset 18), concatenated back-to-back:
   `encode`, `order`, `heads` and `cell`.

The graphs carry none of the exporter's debug text (`doc_string`,
`metadata_props`), which holds paths of the exporting machine.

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
  decision may take. `factory_change`, `factory_replace` and `factory_repeat`
  say which answers about a factory's queue the policy has. A file of format
  `/1` leaves them out.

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

`weights`, `model_bytes`, `models`
: Total parameter count, concatenated ONNX payload size in bytes, and the byte
  `offset` and `size` of each subgraph (`encode`, `order`, `heads`, `cell`).

## Evaluating it

Splitting the policy into four subgraphs preserves the bot's decision flow:

1. `encode` runs once per builder decision: the inputs of one decision,
   encoded as a sample (`PolicyInputs`), give the torso and every unit's,
   feature's and metal spot's encoding, keys and validity masks;
2. `order` runs per order of a batch (`torso` + previous order → order state
   and `what` logits);
3. `heads` runs per tried answer (`state` + chosen answer → `given`, `stop`,
   `facing`, `target`, `spot` and `anchor` logits);
4. `cell` runs per tried anchor (`given` + chosen anchor encoding → 24 × 24
   grid logits).

### Answers about a factory's queue

A policy with these answers has the format `/2`, so that a library that cannot
carry them out refuses the file. The flags of the header's `shape` name the
answers the file has. The library and the exporter's checks refuse a file
whose format, flags and graphs do not agree. Each answer is one more output, a
logit that a sigmoid turns into the probability of a yes:

`change`, from `encode`
: Whether the player changes the queue of the factory now. Asked only about a
  factory that runs on repeat.

`replace`, from `heads`
: Whether the look's orders replace the queue instead of joining it.

`repeat`, from `heads`
: Whether the look leaves the factory on repeat.

`replace` and `repeat` are read for the last order of a look at the factory.
When the bot asks each of them is in
[`in-game.md`](in-game.md#factories-on-repeat).

### In the library

`ai/native/OnnxPolicy.cpp` loads ONNX Runtime's pure C API (`OrtGetApiBase()`)
dynamically via `dlopen` (`libonnxruntime.so.1` on Linux) or `LoadLibraryW`
(`onnxruntime.dll` on Windows) from the directory of `libSkirmishAI.so` /
`SkirmishAI.dll`. Dynamic loading keeps the Linux library link-compatible with
the engine's glibc 2.17 sysroot, avoids C++ ABI issues with MinGW on Windows,
and finds the bundled runtime library next to the AI library regardless of the
engine's working directory. Sessions load directly from memory
(`CreateSessionFromArray`), use `ORT_ENABLE_ALL` graph optimizations and
single-threaded execution (1 intra-op and 1 inter-op thread) so many AIs in
one process do not oversubscribe CPU cores. One file is read once per process
and shared by its AIs.

For `neural_policy_v4_attention_seed1` (same 666,203-weight architecture as
the shipped `neural_policy_v4_attention_stage2_opt1_v4`), the `.r8onnx` bundle
is 3.23 MB, loads in 0.05 s, reproduces all 74 orders of the 64 validation
steps within 2 × 10⁻⁴, and decides in 1.31 ms per decision.

## Test vectors

`tests/models/policy_vectors.json` holds 4 decisions of a small network with
random weights (`policy_vectors.r8onnx`) on random inputs: units of every
side, task and flag, health known and not, wrecks and other features, metal
spots of every state, and batches of one to three orders with and without
places. `policy_attention_vectors.json` holds the same for a network whose
entities attend in two layers, the 24 nearest with the 6 nearest metal spots
among them: fewer than the inputs have, so that the choice is checked, with 3
more decisions where it is hard (ties at the cut, fewer entities than attend,
every entity on the builder). `policy_factory_vectors.json` holds 4 decisions
of a network that also answers about a factory's queue. Each decision has:

`inputs`
: The sample's arrays as `reason8.policy.samples` stores them, the entity
  arrays without their empty slots.

`orders`
: For each order of the batch, given the orders before it: its `answer` and
  place (`dx`, `dz`, `has_place`), and the logits of `what`, `stop`, `facing`,
  `target`, `spot` and `anchors`, and of `cell` around the `anchor` the
  network finds most likely. A policy with the answers `repeat` and `replace`
  has their logits too.

`change`
: The logit of a policy with this answer.

The library must reproduce every logit within `tolerance` (2 × 10⁻⁴ of the
value, at least of 1). `ai/native/test_policy.cpp` checks them on every build
of the library, for Linux and Windows, and reports what loading and deciding
take; the Python tests check that the committed bundle still gives the
committed logits. With `--model` the vectors are the first 64 steps of the
validation samples, written next to the model with its file.

For `neural_policy_v4_attention_seed1`, all 74 orders of the 64 validation
steps are reproduced.

## In the bot

`reason8 bot build` copies the policy file to `reason8/policy.r8onnx` in the
AI folder, and bundles `libonnxruntime.so.1` (Linux) or `onnxruntime.dll`
(Windows) next to `libSkirmishAI.so` / `SkirmishAI.dll`. By default it
installs `neural_policy_v4_attention_stage2_opt1_v4` from the data directory's
`models/`, or another with `--policy`. It is the only model in the default
build
([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md));
without the file the build stops. The library reads `reason8/policy.r8onnx`,
gathers its inputs from the game as the samples hold them, masks and draws its
answers, takes the target, metal spot or place it scores highest among those
the game allows, and queues the later orders of a batch until its stop answer
([`in-game.md`](in-game.md#when-the-model-decides)).
