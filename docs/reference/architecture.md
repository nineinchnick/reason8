# Architecture, from the outside in

Four levels, each a closer look at one box of the level before: what Reason8
is among the things around it, the parts it is made of, what is inside the two
largest parts, and the network that decides. Each level links the docs that
hold its detail; this page holds none of its own beyond a rounded cost per
step of level 3a. [The terms](#the-terms) at the end explains the
machine-learning and project words the docs, issues and pull requests use.

## Level 1: Reason8 and what is around it

```mermaid
flowchart LR
    players["players' public replays"]
    reason8["Reason8"]
    game["Beyond All Reason<br/>(engine and game)"]
    barb["BARb,<br/>the game's own AI"]
    human["a human player<br/>in a lobby game"]

    players -- "what people did" --> reason8
    reason8 -- "plays as a Skirmish AI" --> game
    barb -- "opponent in evaluation;<br/>its library is what we build on" --> reason8
    human -- "plays with or against" --> game
```

Reason8 learns from replays of human team games and plays in the game as a
Skirmish AI, under limits a person has
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md),
[ADR 0004](../decisions/0004-play-under-human-like-limits.md)). BARb has two
roles: the opponent every version is measured against, and the code base the
bot is built on
([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)).

## Level 2: the parts

```mermaid
flowchart TB
    subgraph offline["Offline, on the development machines"]
        data["Data pipeline<br/>(Python, DuckDB)"]
        training["Training<br/>(Python, PyTorch, GPU)"]
        harness["Evaluation harness<br/>(Python, headless engine)"]
    end
    subgraph ingame["In the game's process"]
        bot["The bot<br/>(C++ library, AngelScript)"]
    end
    store[("data directory:<br/>replays, state, tables,<br/>samples, models")]

    data --> store
    store --> training
    training -- "model file" --> bot
    harness -- "starts games" --> bot
    bot -- "event file, replay, state" --> harness
    harness --> store
```

Data pipeline
: Turns replays into what a model learns from: the orders players gave, the
  state of the game before each, and the samples made of both.

Training
: Fits a model to predict players' orders and writes it as a file the bot
  reads.

The bot
: Our build of BARb's library with our scripts, installed as the Skirmish AI
  `Reason8`. It evaluates the model file itself; no Python runs in a game.

Evaluation harness
: Plays headless games between Reason8 and stock BARb and compares them
  ([`evaluation.md`](evaluation.md)).

The same headless engine serves two parts: the data pipeline plays replays
back in it to recover the game state, and the harness plays new games in it.

## Level 3a: the data pipeline and training

```mermaid
flowchart LR
    replays[("replays")]
    orders[("tables of orders")]
    state[("game state,<br/>per replay")]
    table[("policy table")]
    definition[("inputs and answers")]
    samples[("samples")]
    model[("model, .pt")]
    file[("policy file,<br/>.r8onnx")]

    replays -- "download, parse" --> orders
    replays -- "re-simulate<br/>headlessly" --> state
    orders --> table
    state --> table
    table -- "SQL views of<br/>what the team knew" --> samples
    definition --> samples
    samples -- "train" --> model
    model -- "export" --> file
```

Replays and orders
: A replay stores the players' commands, not the game. The games learned from
  are chosen by
  [ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md) and parsed
  into tables ([ADR 0011](../decisions/0011-parse-replays-into-tables.md),
  [`replay-format.md`](replay-format.md)).

Game state
: A sample of the replays is played again in the engine without graphics,
  where a widget writes down the units, the resources and what each team could
  see
  ([ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md)).
  This is the costly step: minutes of an engine per game, which is why only a
  sample is re-simulated.

Policy table and samples
: Every order a player gave a unit with build power is one step: the state
  just before it and the order as the answer
  ([ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md),
  [`context-dataset.md`](context-dataset.md)). What the team knew at each step
  is computed in DuckDB SQL
  ([ADR 0022](../decisions/0022-compute-what-teams-knew-with-duckdb-sql.md)).
  Games are split by match into training, validation and test
  ([ADR 0016](../decisions/0016-evaluate-on-held-out-games.md)).

Training and export
: The network that decides builders' and factories' orders (the policy) is
  trained by predicting players' orders. The definition of its inputs and
  answers lives at `data/models/whole_game/inputs_and_answers_v2.json` in the
  default data directory
  ([inputs and answers](context-dataset.md#the-inputs-and-answers-the-models-share)).
  The policy is scored on games held out from training
  ([`results.md`](../results.md)); the export writes the weights and the
  vocabularies into one file, with test vectors every build of the library
  checks ([`policy-file.md`](policy-file.md)).

The army has the same chain with its own table, samples and model
([`army-dataset.md`](army-dataset.md),
[`army-model-file.md`](army-model-file.md)). Commands for each step:
[`workflows.md`](workflows.md).

### What each step costs

Rounded, for 1,000 games on the main host. Re-simulation takes nearly all of
the time, which is why only a sample of the replays is played again. The
samples take most of the disk.

| step                             | time   | with                      | on disk |
| -------------------------------- | ------ | ------------------------- | ------- |
| download the replays             | 20 min | one a second, by choice   | 4 GB    |
| parse them into tables of orders | 15 min | 4 processes               | 1.5 GB  |
| re-simulate for the game state   | 25 h   | 10 engines, 6 GB RAM each | 7 GB    |
| decision and policy tables       | 15 min | 6 processes               | 6 GB    |
| policy samples                   | 15 min | 6 processes               | 27 GB   |
| train the policy, 10 epochs      | 20 min | one GPU                   | 3 MB    |
| army table                       | 25 min | 6 processes               | 2 GB    |
| threat responder's samples       | 50 min | 4 processes, on request   | 7 GB    |

The exported policy file is 3 MB. The first three steps count replays, the
others the games built into tables. `reason8 workflow plan` gives the time and
disk of a run on the games at hand. The measurements:
[parsing](replay-format.md), [re-simulation](machines.md) and
[an engine's memory](../research/state-extraction.md),
[tables and samples](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild),
[training](../research/policy-on-whole-games.md).

## Level 3b: the bot in a game

```mermaid
flowchart TB
    engine["the engine"]
    subgraph library["our build of BARb's library"]
        live["live state:<br/>what the team knows"]
        inputs["model inputs,<br/>as the samples hold them"]
        policy["policy evaluation"]
        orders["own orders:<br/>places, targets, commands"]
        governor["command governor:<br/>action budget, reaction delays"]
        rules["rules on top:<br/>sharing builders"]
        army["army general:<br/>places and pushes"]
        barbarmy["BARb's military manager<br/>(off by default)"]
        armymodel["army model<br/>(off by default)"]
        events["event file"]
    end

    engine -- "units, sightings, idle units" --> live
    live --> inputs --> policy --> orders --> governor
    inputs --> army --> governor
    rules --> governor
    barbarmy -.-> governor
    armymodel -.-> governor
    governor -- "commands" --> engine
    policy --> events
    orders --> events
    army --> events
```

When the player acts
: The [default bot](in-game.md#when-the-model-decides) assigns the next batch
  when a builder or factory is idle. The approved
  [construction design](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)
  learns the timing and recipients of commands across the team. The player can
  move a group before choosing a site, add work to a running queue, switch
  groups or give no new order. This design is being tested on replays.

Live state and inputs
: The library keeps what the team has seen and gathers from it the same inputs
  the samples hold. `bot check` compares the two on a recorded game; a
  difference here is a fault the model cannot be blamed for.

Policy evaluation
: Plain C++ reading the policy file; every size comes from the file
  ([`policy-file.md`](policy-file.md)). The neural policy decides when a
  builder or factory goes idle.
  [ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
  and
  [ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md).

Own orders
: Turns a decision into the engine's commands and follows it until it is done,
  stuck or lost.

Command governor
: Holds every command to a strong player's action budget and delays reactions
  as people do
  ([ADR 0004](../decisions/0004-play-under-human-like-limits.md)).

Rules on top
: Few and small: giving second-tier builders to teammates
  ([ADR 0021](../decisions/0021-share-second-tier-builders-and-pay-for-them.md)).
  Team map pings now come from the army general's learned heads
  ([ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md)).

The army
: The army general commands it: a second network that places each class of
  unit on the map and decides when to push at an enemy start
  ([Placing the army by class](in-game.md#placing-the-army-by-class)). With
  `army_control=barb` BARb's military manager commands it instead. An army
  model that answers threats exists and is off: it does not command the army
  as well as BARb does
  ([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)).

Event file
: What the bot decided and what became of it, for the harness and for checks
  ([ADR 0018](../decisions/0018-report-through-an-event-file.md),
  [`event-file.md`](event-file.md)).

## Level 4: the policy network

```mermaid
flowchart LR
    vector["numbers and categories:<br/>builder, time, economy,<br/>order history"]
    entities["128 units, 256 features,<br/>every metal spot,<br/>relative to the builder"]
    encoders["a small network<br/>per entity"]
    attention["the 96 nearest<br/>attend to each other"]
    pooled["mean and maximum<br/>per group"]
    torso["torso:<br/>two layers"]
    what["what:<br/>unit, building or job"]
    where["on what and where:<br/>target, metal spot,<br/>anchor, cell, facing"]
    stop["another order<br/>of the batch?"]

    vector --> torso
    entities --> encoders --> attention --> pooled --> torso
    torso --> what --> where --> stop
    attention -. "keys the pointers<br/>choose among" .-> where
    stop -. "next order" .-> what
```

Inputs
: A vector about the builder and its team, and three groups of entities placed
  relative to the builder: the nearest units, the nearest features (wrecks and
  the like) and the map's metal spots.

Body
: Each entity is encoded on its own by a small network; the 96 entities
  nearest to the builder, the 24 nearest metal spots among them, then attend
  to each other in two layers; each group is pooled by mean and maximum; the
  pooled groups and the vector go through a torso of two layers.

Heads
: First what to do. Then, given that: for a job, a pointer at a unit or
  feature; for an extractor, a pointer at a metal spot; for any other
  structure, a pointer at an anchor, a cell of a grid around it and a facing.
  Last, whether another order of the same batch follows, which is decided the
  same way from the previous one. A pointer is a dot product of a query from
  the torso with a key per entity.

What it does not have
: Nothing is kept from one decision to the next. Only the 96 entities nearest
  to the builder see each other, with attention
  ([`policy-file.md`](policy-file.md#evaluating-it)); the others are each read
  on their own.

The measured sizes, the training settings and what each part adds:
[`neural-policy.md`](../research/neural-policy.md) and
[`policy-on-whole-games.md`](../research/policy-on-whole-games.md).

## The terms

In plain words, in the order a reader meets them.

Model
: Anything trained from data that turns a situation into an answer. Reason8's
  default build plays two, one for builders and factories and one for the
  army.

Neural network
: A model made of layers of numbers (weights) that are adjusted during
  training. The policy, the experimental army model and the army general are
  neural networks.

Policy
: The usual name for a model that picks actions. Here "the policy" is the
  neural network that decides what each builder and factory does next: what,
  where and on what.

Army model
: The neural network that answers threats: which army units go where, and when
  they pull back. It can be enabled for experiments.

Army general
: The neural network that predicts what share of each army unit class's metal
  belongs in each map cell sixty seconds ahead. It can also decide when to
  push at an enemy start. A matching assigns units to those cells. It commands
  the army in the default build.

Boosted decision trees
: A sequence of small yes/no decision trees whose leaf scores add up to a
  probability; used for the learned retreat trigger that estimates whether a
  hit unit will die within twenty seconds if it stays.

Entity, encoding, pooling
: An entity is an individual thing in the game, such as a unit, wreck or metal
  spot. Encoding turns its properties into a list of numbers the network can
  use. Pooling combines those lists into a summary for a group, for example by
  taking the mean and largest value in each column.

Tensor, logit
: A tensor is an array of numbers in one or more dimensions. A logit is a raw
  score for an answer, before converting the scores into probabilities.

Weights, size, width
: The weights are the numbers a network learns; their count is its size. Width
  is how many numbers each layer holds: twice the width is about four times
  the weights and four times the work per decision.

Body and heads
: The body is the part of a network that reads the situation; a head is a part
  on top of it that gives one kind of answer (what to build, which metal spot,
  which army answer).

Attention
: A way for a network to let each unit take the other units into account,
  instead of looking at each on its own. Each of several heads weighs the
  others by how well they match a question it asks for the unit, and mixes in
  what the best matches carry.

Layer norm
: A step that rescales a unit's numbers to a common average and spread before
  the next layer reads them, so that training stays stable as layers are
  stacked.

Bottleneck block
: A step of a network that narrows each cell's numbers before mixing them with
  the neighbouring cells', then widens them again. Mixing is the costly part,
  so the same map is read for a fraction of the arithmetic.

Dropout
: Leaving out a random share of a network's inner results at each training
  step, so that it cannot rely on any one of them to memorise its examples.
  Nothing is left out in a game.

Sample
: One example a model learns from: what a team knew at a moment, and what the
  player did then.

Clean game
: A game whose players all played it as a normal game: nobody stopped, idled
  for minutes, let a widget decide the builds or took over a stopped
  teammate's army. Army samples require a clean game.

Clean player
: A player who passed the individual checks in a game that passed the replay
  header checks. Builder samples keep that player's orders even when another
  player failed.

Decision tree
: A series of questions about the inputs, such as how long a queue has been
  empty. Each answer leads to another question or a final prediction called a
  leaf. Several trees can work together, each correcting part of the earlier
  trees' error.

Training, epoch
: Training adjusts the weights so the model predicts the samples better. One
  epoch is one pass over all training samples.

Seed
: The number that fixes the random choices of a training or a game. Two
  trainings alike but for the seed show how much chance alone changes.

Loss
: How wrong the model's predictions are, as one number; lower is better.
  Training lowers it.

Training, validation and test games
: Games are split three ways. The model learns from the training games; the
  validation games are used to compare versions while working; the test games
  are scored once, for the reported result. The last two are the "held-out"
  games.

Underfitted, overfitted
: Underfitted: the model is too small or trained too briefly for its data, and
  a larger or longer-trained one predicts held-out games better. Overfitted:
  it has memorised its training games and predicts held-out games worse.

Top-1, top-3
: The share of moments where the model's most likely answer is what the player
  did (top-1), or where the player's answer is among its three most likely
  (top-3).

Log-loss, nat
: A score that penalises a model more when it gives the right answer a low
  probability. Lower is better. A nat is the unit when using the natural
  logarithm to compute that penalty.

KL divergence, KL anchor
: A measure (in nats) of how far one model's predicted probabilities have
  moved from another's. A KL anchor adds a small penalty during fine-tuning
  that keeps the new policy close to the starting imitation policy so it does
  not forget how to play normal situations.

Outcome weighting, action leverage weighting
: Re-weighting training examples during fine-tuning so the model learns more
  from players who won and out-built others in the same map position (outcome
  weighting) and more from high-leverage choices such as fighters, defences,
  extractors and factories than from automated clicks or excess construction
  turrets (action leverage weighting).

Bootstrap interval
: A range showing how much a result could vary across sets of games. Resample
  the measured games with replacement and recompute the score on each draw,
  then take the middle 95% of the scores for a 95% interval.

Classifier, AUC, Jaccard
: A classifier assigns an example to a category. AUC measures how well its
  scores rank positive examples ahead of negative ones across all thresholds.
  Jaccard measures agreement between two sets, for example which units went to
  a threat. Divide the number picked by both by the number picked by either.

Baseline, n-gram, gradient-boosted trees
: A baseline is a simple rule or an earlier model to compare against. An
  n-gram predicts the next order by counting what followed short sequences of
  orders in training. Gradient-boosted trees combine many branching rules
  trained in succession to correct earlier prediction errors.

Recurrent network, LSTM
: A model that keeps a running summary of earlier observations inside a hidden
  state vector. Long Short-Term Memory (LSTM) is a common recurrent
  architecture that gates what to keep or forget at each step; its compressed
  hidden state is harder to inspect than attending directly over a window of
  recent steps.

ONNX (Open Neural Network Exchange)
: A portable file format for trained neural networks. Reason8 exports PyTorch
  models to ONNX and runs them inside the game library on CPU with ONNX
  Runtime, without running Python in a game.

Mask, ablation, rollout
: A mask excludes impossible answers before the model picks one. An ablation
  removes an input or a part of a model to measure what it contributes. A
  rollout lets a model make successive decisions from its own earlier answers,
  as it would in the game.

Behaviour cloning, fine-tuning, value head
: Behaviour cloning is another name for training by imitation. Fine-tuning
  continues training a model that has already learned from other examples or a
  different objective. A value head is the part of a network that estimates
  how well a position or decision will turn out.

Imitation
: Training a model to do what players did. It copies the average player and
  does not know what wins.

Learning from own games
: Training a model from the outcomes of the bot's own games, so it prefers
  what works. Also called reinforcement learning.

Re-simulation
: Playing a replay again in the engine without graphics to write down the
  state of the game, which a replay does not store.

Strategy input, "no strategy"
: An optional input of the policy: a summary of a player's choices in a game.
  The bot plays a policy trained without it.

Stop rule
: The result, named before an experiment, that would end it.
