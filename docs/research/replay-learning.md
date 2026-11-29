# Learning a policy from replays, then improving it by play

What the closest prior work says about learning a real-time strategy policy
from human replays and then improving it by playing, and what Reason8's next
model
([ADR 0006](../decisions/0006-one-policy-decides-what-where-and-on-what.md))
should take from it.

**How it was read.** Every claim links its source. Papers were read in full
text unless marked otherwise; AlphaStar's supplementary files
(`detailed-architecture.txt`, `pseudocode.zip`) were read from the
[Nature article's supplementary data](https://www.nature.com/articles/s41586-019-1724-z#Sec27);
code was read at the commits linked. All figures are the sources' own.
Statements marked *(our inference)* are our conclusions or estimates, not
something a source says.

## Summary

Nobody has learned a strong RTS policy from replays with compute like ours,
and nobody has done it for one player of a team game; but the pieces Reason8
needs have been tried, and the cheap ones work. Behaviour cloning alone gives
a policy that beats the game's own good bot: AlphaStar's supervised agent
reached the top 16% of human players, and AlphaStar Unplugged's beat StarCraft
II's `very_hard` bot 84 to 88% of the time. That took hundreds of thousands of
games or more and, where stated, over a hundred GPU-days; the projects that
ran the same recipe on one PC (DI-star's small baseline, mini-AlphaStar) beat
only the weakest built-in bots, and not reliably. Learning from outcomes on
top worked offline only when it kept the policy close to the cloned one, and
online only at a scale we cannot afford. Our data is about 2% of Unplugged's
games, but our policy decides far less: only builders' orders, not every
click.

What to use:

- **Inputs and outputs** in AlphaStar's form, much smaller: a vector of the
  team's totals and the strategy, a set of entities (units, features, metal
  spots) near the builder, and outputs drawn one after the other: what, then a
  pointer at a target entity or a place, then whether another order follows. A
  place is a pointer at an anchor (the builder, a structure, a metal spot)
  plus a cell of a small grid around it, not a cell of a grid over the whole
  map.
- **A network of under a million weights** with a per-entity encoder and
  pointer heads, no recurrent memory: Unplugged's memoryless agent beat its
  LSTM agent, and AlphaStar's 55 million weights in play ran on "a single
  high-end consumer GPU" per agent, where ours has a millisecond of a CPU.
- **Decide per batch**: one decision gives a builder its whole batch of
  orders, as a sequence ended by a stop answer, the way AlphaStar's head picks
  up to 64 units one by one.
- **A strategy statistic in AlphaStar's form**, the opening and what was
  built, dropped at random in training and drawn from players of the same map
  and position in the game.
- **Training in this order**: behaviour cloning on all games with skill as an
  input; fine-tuning on the best games; a value head that predicts the team's
  result, used first to pick among sampled orders; online play against BARb
  only after that, with a penalty for leaving the cloned policy.
- **The evaluation protocol of Unplugged** on top of ADR 0003's paired games:
  a cheap fixed opponent during training, a panel of fixed references at the
  end, an Elo anchored at stock BARb, and robustness as the worst result
  against the panel.

The recommendations settle four points ADR 0006 leaves open; they are listed
at the end, not recorded, until the maintainer decides.

## The sources

```mermaid
flowchart LR
    j17["Justesen & Risi 2017<br/>what to build, MLP"]
    as19["AlphaStar 2019<br/>imitation + league"]
    unp["AlphaStar Unplugged 2023<br/>imitation + offline RL"]
    tsx["TStarBot-X 2020<br/>league at 1/30 scale"]
    dis["DI-star 2021<br/>reimplementation"]
    mas["mini-AlphaStar 2021<br/>one machine"]
    roa["ROA-Star 2023<br/>league, opponent model"]

    j17 --> as19
    as19 --> unp
    as19 --> tsx
    as19 --> dis
    as19 --> mas
    as19 --> roa
```

Justesen & Risi 2017
: A network that decides what a StarCraft: Brood War bot builds next, trained
  on 2,005 replays and played inside an existing bot
  ([arXiv:1707.03743](https://arxiv.org/abs/1707.03743)). The closest in scope
  to the trees Reason8 plays today.

AlphaStar
: StarCraft II at grandmaster level: supervised learning on 971,000 replays,
  then a league of agents trained by reinforcement learning for 44 days
  ([Vinyals et al. 2019](https://www.nature.com/articles/s41586-019-1724-z),
  read in the
  [preprint](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)
  and the supplementary data).

AlphaStar Unplugged
: The same game learned from replays only: behaviour cloning and offline
  reinforcement learning on 1.4 million games, with an evaluation protocol and
  open code ([arXiv:2308.03526](https://arxiv.org/abs/2308.03526);
  [google-deepmind/alphastar at `700b1e7`](https://github.com/google-deepmind/alphastar/tree/700b1e74364ed5dfc66f6cd2574c5ffac2fa474e),
  `alphastar/unplugged/` and `alphastar/architectures/`).

TStarBot-X, DI-star, mini-AlphaStar
: Reimplementations of AlphaStar with less compute: Tencent's at about a
  thirtieth of the scale
  ([arXiv:2011.13729](https://arxiv.org/abs/2011.13729)), SenseTime's with a
  baseline for one PC
  ([opendilab/DI-star at `12b1c69`](https://github.com/opendilab/DI-star/tree/12b1c69350ad41e17895c602a66a52d98dd58452)),
  and one for "a single common commercial server machine"
  ([arXiv:2104.06890](https://arxiv.org/abs/2104.06890),
  [liuruoze/mini-AlphaStar at `be7e68b`](https://github.com/liuruoze/mini-AlphaStar/tree/be7e68b95bdae8df904ec9fedb6dda41b2eaab48)).

SC2Tools
: A toolset for turning StarCraft II replays into datasets
  ([arXiv:2509.18454](https://arxiv.org/abs/2509.18454)). It trains no policy;
  what it adds is a way to anonymise players' names, which Reason8 already
  handles by never publishing replays or tables.

Also read
: ROA-Star, a league for StarCraft II with an opponent model, on 64 GPUs per
  agent
  ([NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/file/94796017d01c5a171bdac520c199d9ed-Paper-Conference.pdf));
  OpenAI Five, for how one network plays each member of a team
  ([arXiv:1912.06680](https://arxiv.org/abs/1912.06680)); RAISocketAI and
  Gym-µRTS, for microRTS
  ([arXiv:2402.08112](https://arxiv.org/abs/2402.08112),
  [arXiv:2105.13807](https://arxiv.org/abs/2105.13807)); Liu et al.'s
  StarCraft II agent on one machine
  ([arXiv:2209.11553](https://arxiv.org/abs/2209.11553)); and two critiques of
  AlphaStar's fairness ([arXiv:2108.03452](https://arxiv.org/abs/2108.03452),
  [arXiv:1903.07008](https://arxiv.org/abs/1903.07008)).

LLM agents
: TextStarCraft II and SwarmBrain play StarCraft II with a language model
  choosing macro actions and scripts doing the rest
  ([arXiv:2312.11865](https://arxiv.org/abs/2312.11865),
  [arXiv:2401.17749](https://arxiv.org/abs/2401.17749)). Most language models
  tested beat the built-in bot the paper calls level 5 ("Harder"), and a
  fine-tuned small model lost all 10 games to a grandmaster (TextStarCraft II,
  Tables 1, 3, 5); SwarmBrain cites more than 20 s for one 2,000-token GPT-4
  answer and hands fast reactions to a state machine (section 1). At those
  levels and latencies they do not bear on a policy evaluated in a
  millisecond, and are not discussed further.

## 1. What the model sees and decides

### What the sources did

**AlphaStar's inputs** come in three kinds (Extended Data Table 1 and
`detailed-architecture.txt`):

Entities
: Up to 512 units, each with its type, owner, health, shields, energy, build
  progress, position, order queue and about 40 more fields; anything past 512
  is dropped. A transformer of 3 layers reads them, and their mean is the
  summary of the set.

Map
: Seven 128×128 planes (height, visibility, creep, owners, alerts, pathable,
  buildable), plus the camera and the entities scattered onto the grid,
  downsampled to 16×16 by three strided convolutions and read by 4 residual
  blocks.

Scalars
: Resources and supply, races, upgrades, time, the counts of each unit type,
  which actions are available, the strategy statistic `z`, the player's MMR
  (fixed at 6200 outside supervised learning), and the previous action and
  delay.

**AlphaStar's outputs** are drawn one argument after the other, each
conditioned on the ones before: action type, delay, queued, the units that
act, then either a target unit or a target location
(`detailed-architecture.txt`; Extended Data Table 2):

| head           | how it chooses                                                          |
| -------------- | ----------------------------------------------------------------------- |
| action type    | 16 residual blocks, logits gated by scalar context                      |
| delay          | one of 128 game steps to wait before the next observation               |
| queued         | 2 logits: queue behind the current order or replace it                  |
| selected units | a pointer over the entities, drawn up to 64 times, with an end token    |
| target unit    | a pointer over the entities                                             |
| location       | the map features upsampled to a 256×256 grid, masked by the action type |

A place is a cell of a grid over the whole map; a target is a pointer into the
entity list. No action takes both. The pointer heads are masked to the units
that can carry out or receive the action; Unplugged's code leaves the action
type unmasked
([`heads.py`](https://github.com/google-deepmind/alphastar/blob/700b1e74364ed5dfc66f6cd2574c5ffac2fa474e/alphastar/architectures/standard/heads.py);
see
[`builder-model-prior-work.md`](builder-model-prior-work.md#3-action-masking)).

**What the parts were worth.** In AlphaStar's ablation (Fig. 3F), the
supervised agent's win rate against the built-in Elite bot rose from 0% for a
baseline to 7% with action delays, 36% with the pointer network, 71% with the
transformer over entities and 87% with the scatter connections between
entities and map. The camera interface, which limits what it sees in detail,
cost 87% against 96% without (Fig. 3H).

**Unplugged** kept the three inputs (vectors, units with 43 features each,
eight 128×128 planes) and the seven arguments (function, delay, queued,
repeat, unit tags, target unit, world point), sampled in that order (section
4.2, appendix A.1). Its open `full` configuration has streams of 1,024
(vector) and 256 (units) wide, and a `lite` one of 128 and 32 that "is still
good enough to get non-trivial win rates against 'easy' bot"
([architectures README](https://github.com/google-deepmind/alphastar/blob/700b1e74364ed5dfc66f6cd2574c5ffac2fa474e/alphastar/architectures/README.md)).
Halving the width lowered the win rate against `very_hard` from 83% to 76%;
halving the depth barely changed it, 82% (section 5.7). It did not report its
parameter count. AlphaStar had 139 million weights, 55 million of them used in
play (Methods, Architecture); TStarBot-X 20 million, 17.25 million in the
policy ([arXiv:2011.13729](https://arxiv.org/abs/2011.13729), Table 1 and
introduction).

**Justesen & Risi** decided only what to build: 210 numbers (own units,
buildings, technologies and upgrades, what is under construction and its
progress, the enemy units seen, supply) into four fully connected layers of
128, out to 58 build types (section IV.B). Leaving out the enemy raised the
top-1 error from 54.6% to 58.2%; leaving out what is under construction, to
58.0% (Table I). The bot that played it placed buildings with its own code.

### What transfers

- Reason8's answers map onto AlphaStar's heads one to one *(our inference)*:
  the answer (a unit, a job or wait) is the action type; the builder that
  needs an order is the selected unit, given rather than chosen; a job's
  target and an extractor's metal spot are pointers into the entities; a
  structure's place is the location; shift is the queued head.
- The policy table already gives AlphaStar's three inputs in kind
  ([`policy-table.md`](policy-table.md)): the team's totals (the decision
  table's groups), the entities near the builder with their type, side, place,
  health, build progress and task, and the metal spots with who holds them.
  What it lacks is the map planes.
- A grid over the whole map is the costly part. AlphaStar's location head is a
  stack of transposed convolutions up to 256×256; at a millisecond per
  decision on a CPU it is out of reach *(our inference)*. Places in BAR are
  near something: a structure is a median 285 map units from a commander that
  gets the order and 475 from a construction unit (90% within 1,200 and
  1,660), and the nearest of the team's structures is a median 204 to 238 away
  ([`policy-table.md`](policy-table.md#baselines)). A place relative to an
  anchor that exists covers that with a small grid.
- Pointers fit what players do with jobs better than nearest-first rules: the
  nearest feature is the reclaimed one for 1.7% of the orders, the median rank
  139 of 2,382 ([`policy-table.md`](policy-table.md#baselines)).

### The smallest useful subset for BAR *(our inference)*

Inputs
: The vector of the decision table (time, economy, wind, the team's units by
  type, build power, the builder's type, skill) plus the strategy; up to 128
  units and 64 features nearest the builder and the map's metal spots, each
  with its place relative to the builder. No map planes at first; the entities
  carry the places.

Outputs
: What (the 489 answers of today's trees plus wait, masked to what the builder
  can do), then by the kind of answer: a pointer at a unit, feature or spot;
  or a place as a pointer at an anchor (the builder itself, one of the team's
  structures, a metal spot) plus one cell of a 16×16 grid of 32 map units
  around it (±256) plus the facing; then "another order in this batch" or
  stop.

Left out
: The units that act (the bot knows which builder it decides for), the delay
  (the bot decides when a builder is idle, under ADR 0004's reaction delay),
  repeat, and army orders.

## 2. Which replays, and a strategy to follow

### What the sources did

**Filtering.** AlphaStar trained on games with MMR above 3500, the top 22%, of
game versions 4.8.2 to 4.8.6, one policy per race (Methods, Supervised
Learning). Unplugged kept the same cut on versions 4.8.2 to 4.9.2: 1.4 million
games, 2.8 million episodes, one per player, from about 5 million (section
3.1). It notes that the version could be an input, but ignored the differences
between its two balance patches. TStarBot-X used 309,571 Zerg against Zerg
games where at least one player had MMR 3500 or more, on seven versions
(section 4.4, Table 4). DI-star's large run used 160,000 games above MMR 4000
(its
[small-scale guide](https://github.com/opendilab/DI-star/blob/12b1c69350ad41e17895c602a66a52d98dd58452/docs/guidance_to_small_scale_training.md)).
Its replay decoder keeps only the winning side of each game (same guide).

**Fewer, better games lose; all games then the best ones win.** In Unplugged
(Table 2), training on 2,776,466 episodes above MMR 3500 gave 84% against
`very_hard`; on the 64,894 above 6000, 65%; on their 32,447 wins, 51%;
training on all and then fine-tuning on the 21,836 wins above 6200 gave 89%.
AlphaStar fine-tuned on 16,000 winning games above 6200, which raised its win
rate against the Elite bot from 87% to 96% in Protoss against Protoss
(Methods). TStarBot-X fine-tuned on 1,500 games above MMR 6200 to reach 90%
against the Elite bot (section 4.4).

**Weighting actions.** TStarBot-X found that sampling replays as they come
gave 68% against the Elite bot, and that reweighting the abilities gave 85%:
no-ops kept at a rate of 0.2, the "smart" click at 0.25, and abilities that
appear less than once per replay on average upsampled by the number of replays
over their count, up to 10 times. With an LSTM the weights apply to whole
trajectories (section 4.4).

**Skill as an input.** AlphaStar feeds the MMR of the imitated player in
supervised learning and fixes it at 6200 everywhere else
(`detailed-architecture.txt`, Scalar Encoder). Unplugged does the same and
sets it to the highest value in play, without an experiment that varies it
(section 4.2). Unplugged's conditioning on the game's result was ignored by
the agent (section 5.12).

**The strategy statistic `z`.** From each replay AlphaStar takes the player's
first 20 buildings and units and a boolean vector of the units, buildings,
effects and upgrades present in the game (Methods). The build order goes in
with the places where each entity was built, read by a small transformer
(`detailed-architecture.txt`, `beginning_build_order`). In supervised learning
the paper sets `z` to zero 10% of the time; the pseudocode keeps the build
order with probability 0.8 and the unit vector with probability 0.5,
independently (`supervised.py`). In reinforcement learning `z` is drawn from
human games of the same map and races, and pseudo-rewards pay for following
it: the edit distance to its build order, the Hamming distance to its units,
upgrades and effects, each active in a quarter of the games, halved after 8
and 16 minutes and stopped after 24 (`detailed-architecture.txt`, losses).

What `z` bought, as measured:

- In AlphaStar's ablation of how human data is used in reinforcement learning
  (Fig. 3E), the test Elo was 149 with no human data, 936 for the supervised
  agent, 1,020 starting from it, 1,400 with the KL penalty towards it, and
  1,540 with the statistics `z` as well.
- The supervised agents "are qualitatively diverse from game to game" and can
  build every unit (Methods; Extended Data Fig. 4).
- TStarBot-X's supervised agent beat the Elite bot 90% of the time either with
  `z` set to zero or drawn from 174 human `z`s; it played humans half with
  zero and half with one of the 25 best `z`s of each agent (sections 1 and
  5.1.1).

ROA-Star clustered human `z`s by the edit distance of their build orders into
a set of 193; its main agent draws one per game (zero 10% of the time), and
its exploiters keep one fixed `z` each, chosen either among those the main
agent loses to most or among those it follows worst (section 3.1, appendices
A.1, A.3). It played humans with no `z` (section 5).

### What transfers

- Our slice is already filtered to lobbies above each map's median skill
  ([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md)). Unplugged
  says to train on all games and fine-tune on the best rather than filter
  hard; with 2,991 games we have nothing to spare *(our inference)*.
- "The best games" have to mean something else in a team game. A winning team
  of 8 has weak players and a losing team strong ones, so the win alone says
  little about a player's orders *(our inference)*.
  [`play-quality.md`](play-quality.md) is where a score of how well a player
  played belongs.
- The reweighting of TStarBot-X is a cheap fix for our most common answers:
  long drags of wind turbines and walls, and widgets' reclaims of areas, are
  many orders of one decision ([`policy-table.md`](policy-table.md)). Deciding
  per batch (section 3) removes most of it at the source.
- `strategies.parquet` holds a statistic of `z`'s kind for every player: the
  first ten units, the team's factories in order, and its finished units by
  role at minutes 5, 10, 15 and 20
  ([`context-dataset.md`](../reference/context-dataset.md#strategies)). It
  tells positions apart, but within a position players differ: the nearest
  other player by units at minute 10 is of the same map and position for 28%
  of players ([`policy-table.md`](policy-table.md#a-strategy-per-player)).
- `z` is taken from the future of the same game, so a model given the true `z`
  scores better on held-out games than it will play; it has to be scored with
  a `z` drawn from other players of the position too, as
  [`builder-model-prior-work.md`](builder-model-prior-work.md#what-transfers)
  already says.

## 3. Several orders at once

### What the sources did

AlphaStar and Unplugged observe the game only when the player acted, and the
policy decides how long to wait before the next observation: Unplugged's
episodes are 12 times shorter than the game's steps that way (section 3.1).
The delay is one of 128 values, sampled without temperature
(`detailed-architecture.txt`, Delay Head). A queued order is one action with
the queued flag set; each needs its own observation and step. The repeat
argument issues the same action up to 4 times in one step, "mainly useful for
building lots of Zerg units quickly" (Unplugged appendix A.1). Selecting units
is the one argument that is a sequence: a pointer drawn up to 64 times, each
time masking the units already chosen, until an end token
(`detailed-architecture.txt`, Selected Units Head).

TStarBot-X's NOOP head plays the delay's role (Table 3). An earlier version of
it acted like a human interface, selecting in one step and ordering in the
next, and its supervised agent reached an EPM/APM ratio of only about 0.5
(section 4.3). AlphaStar's monitoring layer allows at most 22 non-duplicate
actions per five seconds (Methods, APM limits).

In Justesen & Risi's bot the network decided one build at a time whenever the
production queue needed one (section IV.D); their bot did not queue ahead.

### What transfers

- None of the sources has BAR's drag: many orders sent in one frame by one
  gesture. In BAR 51% of orders are not the first of their batch, 92% of
  structure orders are shift-queued, and a structure batch has 4.0 orders on
  average, 8 at the 90th percentile and 60 at the 99th
  ([`policy-table.md`](policy-table.md#batches-and-queues)).
- AlphaStar's selection head is the model for producing a variable number of
  things in one decision: draw, condition on what was drawn, stop with an end
  token *(our inference)*. The same loop over places gives a drag; over
  features, a run of reclaims.
- ADR 0004 already counts a drag as one action, and asks that one look give a
  builder as much work as players give at once; ADR 0016 scores one step per
  drag. A decision per batch is the same unit *(our inference)*.
- The delay head is the bot's reaction delay and the "wait" answer of ADR
  0006: the bot does not need to learn when to look, only whether to give work
  now.

## 4. How much data and compute imitation needed

### What the sources did

| project                  | human games (episodes)  | trained on                     | supervised result                                       |
| ------------------------ | ----------------------- | ------------------------------ | ------------------------------------------------------- |
| Justesen & Risi 2017     | 2,005 (789,571 actions) | not stated                     | 68% against the built-in Terran bot, inside UAlbertaBot |
| AlphaStar 2019           | 971,000                 | 128-core TPUv3 learner per run | MMR 3,699, top 16%; fine-tuned 87% → 96% against Elite  |
| TStarBot-X 2020          | 309,571                 | 144 GPUs, 43 hours             | 85% against Elite; 90% fine-tuned                       |
| ROA-Star 2023            | 120,938                 | 5 days, hardware not stated    | 90% against Elite                                       |
| DI-star, large           | 160,000                 | 56 A100, 2 days                | 87% against Elite; 97% fine-tuned                       |
| DI-star, small           | 9,000                   | one PC, RTX 3070 8 GB          | about 40% against level 3 of 10                         |
| mini-AlphaStar v1.09     | 90                      | one server with a GPU          | 85% against level 1                                     |
| AlphaStar Unplugged (BC) | 1.4 million (2.8 M)     | 10¹⁰ observations              | 84% against `very_hard`, 88% at temperature 0.8         |

Sources: Justesen & Risi section V; AlphaStar Methods and `supervised.py`;
TStarBot-X sections 4.3–4.4; ROA-Star appendix A.1; DI-star's small-scale
guide and its result plot (`docs/guidance/sl_exp_result.png`, read off the
curve); mini-AlphaStar's README; Unplugged sections 3.1, 5.3 and Table 4.
StarCraft II's built-in bots run from level 1 to 10, `VeryHard` being 7 and 8
to 10 the cheating ones
([`sc2api.proto`](https://github.com/Blizzard/s2client-proto/blob/master/s2clientprotocol/sc2api.proto));
TStarBot-X calls the Elite bot level 7, and Unplugged calls `very_hard` the
strongest bot without unfair advantages (footnote 6), so the two names are the
same bot as far as we can tell.

How results grew with data and training in Unplugged:

- With 10¹⁰ observations, the win rate rose logarithmically with the number of
  observations trained on (Fig. 6a).
- With 10% of the episodes the win rate was "close to the best one"; with
  fewer it fell markedly, from overfitting, and the paper reports the peak
  during training for those (Fig. 6b).
- More observations per update was better: 70% with 8,192 per batch, 84% with
  32,768 (Table 1).
- A transformer memory over past steps overtook the memoryless agent only when
  trained on twice the data, 89% against 84%; an LSTM was worse, 70% (Table
  3).

mini-AlphaStar's README warns that "we can hardly train mini-AS on a laptop"
and recommends "a commercial server with a GPU card plus large memory and disk
space"; its 2021 paper said the final performance "is not ideal"
([arXiv:2104.06890](https://arxiv.org/abs/2104.06890), section 1).

### What it implies at our scale *(our inference)*

| measure                   |      Unplugged |                 Reason8 |
| ------------------------- | -------------: | ----------------------: |
| players' games (episodes) |      2,800,000 |                  47,537 |
| decisions                 |  3,500,000,000 |       35,500,000 orders |
| decisions, first of batch |              — |        about 17,600,000 |
| observations trained on   | 10,000,000,000 | 350,000,000 (10 epochs) |

Reason8's batches are the validation split's ratio (1.36 million batches of
2.74 million orders) applied to all orders.

- We have under 2% of Unplugged's episodes and about 1% of its decisions (0.5%
  counting batches), below where Unplugged saw its own agent drop. But each of
  our decisions is narrower: what one builder does next, with places and
  targets, not every click of a whole game; the trees already reach 61.8%
  top-1 on it. More games help a network more than they helped the trees (ADR
  0006), and re-simulation costs about $0.006 a game
  ([ADR 0013](../decisions/0013-re-simulate-in-bulk-on-spot-instances.md)):
  10,000 more games are cheap next to their download, which is limited to
  about one replay a second.
- A network of the size recommended below costs a few million operations per
  decision forward, about three times that to train. Ten epochs over 17.6
  million batches is then about 10¹⁵ to 10¹⁶ operations: hours on one cloud
  GPU, a day or two on a desktop CPU. The loader, at 0.5 ms per order and
  about 30,000 orders a second with 16 processes
  ([`policy-table.md`](policy-table.md#storing-the-entities)), feeds one epoch
  of 35.5 million orders in about 20 minutes on 16 cores.
- AlphaStar's or TStarBot-X's networks (20 to 139 million weights) are out of
  reach twice: we could not train them on 47,537 episodes without overfitting,
  and the library could not evaluate them in a millisecond.

## 5. After behaviour cloning

### What the sources did

**Offline, Unplugged** (section 4, Table 5, Table 4):

| agent                           | robustness |   Elo | against `very_hard` |
| ------------------------------- | ---------: | ----: | ------------------: |
| behaviour cloning               |        25% | 1,380 |                 88% |
| fine-tuned behaviour cloning    |        36% | 1,485 |                 95% |
| offline actor-critic            |        43% | 1,548 |                 98% |
| emphatic offline actor-critic   |        43% | 1,563 |                 97% |
| MuZero supervised, MCTS in play |        50% | 1,578 |                 95% |
| AlphaStar Final (online)        |       100% | 2,968 |                100% |

The first four win rates are those of Table 4 at a sampling temperature of
0.8; at 1.0 they are 3 to 5 points lower. What made each work:

Fine-tuned behaviour cloning
: The cloned agent trained on another 10⁹ observations from the wins above MMR
  6200, with a learning rate of 10⁻⁵ (appendix A.3.2).

Offline actor-critic
: A cloned agent trained with a value head that predicts the game's result (10
  × the squared error plus the cloning loss), then a policy-gradient update
  with that value as the critic, held fixed: with the critic of the improving
  policy the win rate rose, then fell, and the policy diverged from the data
  (section 5.9, Fig. 7). Only the action type and delay were updated; the
  other arguments stayed the cloned ones (section 4.4). It needed rollouts of
  64 steps (appendix A.3.3). The value function guessed the winner's sign
  right on 72% of the steps.

MuZero supervised with search
: A cloned policy and a value function trained together through a learned
  model, and Monte Carlo tree search over a few sampled actions at play time
  only; search during training collapsed the policy onto a few actions with
  overestimated values (sections 4.5, 5.10).

What failed (section 5.12): offline Q-learning (0% against `very_hard`), and
CRR, BCQ, CWP and R-BVE with a Q-value on the action type, around 83–84%, no
better than cloning; advantage-weighted regression and PPO, no better; the
return-conditioned cloning, ignored. The paper's reading: all its successful
methods are "one-step": estimate the players' policy and its value, then
improve on it once, staying close to it (sections 1 and 6). It names the weak
signal: "the winner of a game between two low-skilled players would
consistently lose to the loser of a game between two professional players"
(section 6).

**Online, AlphaStar**: the league trained from the supervised agent with the
game's result as reward, a KL penalty towards the supervised policy, `z`
pseudo-rewards and, for the first four minutes, extra distillation of the
action type when following a `z` (`detailed-architecture.txt`, Distillation
Loss). Each agent ran 16,000 games at once on 32 TPUs for 44 days (Methods,
Infrastructure). TStarBot-X ran a reduced copy at about a thirtieth of
AlphaStar's consumption: its main agent converged on one of two early rushes
within days, and it needed new kinds of exploiters, distillation towards rules
and a stabilised policy update to keep diverse (section 1). DI-star's guide
says that training from the supervised model "is too slow and nearly
impossible to catch up the current league" at a late phase, citing TStarBot-X.

ROA-Star, at 64 V100 GPUs and 4,600 CPU cores per agent, trained its main
agent for 50 days, 4.4 × 10¹⁰ steps against AlphaStar's 1.9 × 10¹¹; its
supervised start took 5 days on 120,938 games and beat the Elite bot 90% of
the time, and every agent but one exploiter kept a distillation loss towards
the supervised model (Table 1, appendices A.1, A.2, A.6). It drew 10–10, 12–8
and 10–10 against three professional players over 20 games each, its win rate
falling as they adapted (section 5.4, Fig. 7).

At small scale, outcome-driven training was done without human replays or with
very few. Liu et al. trained against the built-in bot on one machine with 4
GPUs and 48 CPU cores, 2 to 3 days a run, with macro actions mined from
replays; they dropped imitation because plain RL was enough, and beat level 10
94% of the time, on one small map with two unit types (sections 3.3, 4.1;
Table 8). The mini-AlphaStar recipe on the same 48 cores (supervised on 90
replays, then RL, 3 days) beat level 1 74% and level 7 never (Table 6). In
microRTS, RAISocketAI won the 2023 competition after 70 GPU-days of PPO with
no imitation; a later version cloned scripted bots for 23 GPU-days (71%) and
gained to 88% with 49 GPU-days of PPO, though PPO made the cloned policy worse
on the largest map, where the author suggests a KL term towards it
([arXiv:2402.08112](https://arxiv.org/abs/2402.08112), sections III–V,
appendix G).

### What transfers *(our inference)*

- **Fine-tuning on the best games** costs one more training run and nothing
  from the pipeline but a filter. It needs a notion of "best" for a player in
  a team game (section 2).
- **A value head** needs only the team's result per game, which every replay
  records (`winners` in the parsed tables,
  [`replay-format.md`](../reference/replay-format.md)), and the state, which
  the policy table has. The re-simulations stop at 20 minutes while games go
  on, so the head predicts the end from the first 20 minutes; an earlier,
  denser target ADR 0005 names is the economy against the enemy team at fixed
  minutes, which the state tables already hold.
- **Choosing with the value head at play time**, Unplugged's best agent in
  spirit without the search: sample a few candidate orders from the cloned
  policy and play the one the value head likes best, or weight them by it.
  That is ADR 0005's "ranking candidate orders with a model of who wins", it
  changes nothing in training, and it can be switched off. Its risk is the one
  Unplugged saw: values for orders players rarely gave are guesses, so
  candidates should come from the policy at its usual temperature, not from
  anywhere.
- **Offline actor-critic** needs the same value head held fixed, and rollouts:
  the orders of one player in sequence with their states, which the policy
  table can give in order (`decision_index`). It is the next step only if
  choosing with the value head works.
- **Online fine-tuning** needs what the second stage of ADR 0005 already
  plans: the bot's own games in the same tables. Its games produce replays,
  and re-simulating them gives the same state tables as for human games, so
  the policy table can be built from them unchanged; the bot has to log the
  probabilities it sampled from, for the off-policy correction. Thousands of
  games are affordable and millions are not; AlphaStar's league is millions.
  With that budget the reward has to be dense: the economy against BARb at
  fixed minutes, which ADR 0003 measures anyway, and `z`'s pseudo-reward, with
  a KL penalty towards the cloned policy so that it stays human.

## 6. Evaluation

### What the sources did

AlphaStar Unplugged's protocol (section 3.3, appendix A.2):

- During training, only games against the `very_hard` built-in bot, as the
  validation measure for tuning and for dropping unpromising runs.
- Finished agents play a fixed panel of seven opponents (`very_hard` and six
  reference agents) on all maps and races.
- **Elo** over that panel, with the panel's ratings fixed.
- **Robustness**: one minus the lowest win rate against any reference agent.
- A loss value alone is "the easiest to compute — and least informative".
- One model per setting, because of the cost; "the consistency of the
  conclusions leads us to believe that the results are significant" (section
  5).

AlphaStar grounded its internal Elo by setting the built-in Elite bot to 0
(Methods, Metrics); measured "forgetting" as the lowest win rate against all
past versions of an agent (Fig. 3C, D); kept 17 "validation agents" fixed to
hand-picked strategies to test the league against; and played humans on
Battle.net from fresh accounts, 30 games for the supervised agent (Methods,
Evaluation). Justesen & Risi played 100 games per setting against the built-in
bot and tested the difference with a Wilcoxon signed-rank test (section V.B).

Temperature mattered: Unplugged's agents won 3 to 5 points more at 0.8 than at
1 (Table 4); DI-star found 0.8 helped only after fine-tuning, 1.0 being better
before (small-scale guide). Justesen & Risi's bot won 68% sampling from the
network and 53% always taking its most likely build (Table II).

### What transfers *(our inference)*

ADR 0003's paired games against stock BARb are already the harness. The
sources add three things:

- **A cheap opponent during training**: a few paired seeds against stock BARb
  on Supreme Isthmus, economy at 10:00 only, for every candidate; the full
  comparison only for the finalists.
- **A fixed panel at the end**: stock BARb, `BARbLimited`, the bot with the
  trees of ADR 0007, and the first cloned policy, each kept as it is. Elo with
  stock BARb at 0, and robustness as the worst result against any of them.
  Losing to an older version of itself is the forgetting AlphaStar measured.
- **Temperature as a setting of the evaluation**, tried at 1.0 and 0.8, next
  to the 10% threshold the trees use.

## 7. Human-like limits, and what critics still found

### What the sources did

AlphaStar's limits were set "in consultation with professional StarCraft II
players and Blizzard employees" (Methods, Game and Interface):

Camera
: A view of 32×20 game units; enemy units outside it show only owner, type and
  position, and some actions, such as building, can target only inside it. It
  cost win rate: 87% against 96% for the supervised agent.

Actions
: At most 22 non-duplicate actions in any five seconds. In its ablation (Fig.
  3G) the Elo with no limit was lower than with AlphaStar's, which the authors
  think is because the agent then "spends more effort refining micro-tactics
  than learning diverse strategies". The supervised agent's win probability
  did not change at the limit (Extended Data Fig. 1).

Delays
: About 110 ms from observation to action in real-time play (113 ms on
  average), and 370 ms on average between observations, chosen by the agent
  (Extended Data Fig. 2).

Under those limits AlphaStar Final's APM averaged 200 to 259 by race, with the
99.9th percentile at 537 to 823 and the maximum at 621 to 1,192, against human
players' 234 to 317 average and maxima up to 4,199 (Extended Data Fig. 1).
TStarBot-X reports 232 average and 609 peak APM for itself (Table 1).

The criticism that remained:

- **Effective actions.** Liu points out that most of the agent's actions are
  effective: averaged over AlphaStar Final's Protoss games its APM was 200
  against the players' 247, but its EPM (actions that change something) 182
  against 154; in one moment a player's APM was twice AlphaStar's while its
  EPM was a quarter. He proposes limiting effective actions instead
  ([Rethinking of AlphaStar, arXiv:2108.03452](https://arxiv.org/abs/2108.03452),
  section 3.3, Table 2).
- **The raw interface.** It hands the agent a list of entities and lets it
  select units anywhere without moving a camera or a mouse; the paper itself
  says the agent can target outside the camera more precisely than humans and
  select sets of units "anywhere, which humans can do less flexibly", but that
  "the agent does not seem to exploit these extra capabilities" because of the
  human prior (Methods). Liu argues this makes the comparison "not so fair",
  and that the agent makes no wrong clicks and pays nothing for moving the
  mouse (arXiv:2108.03452, sections 3.1, 3.5).
- **Fine control.** Canaan et al. sum up the main criticism of the first
  AlphaStar as being "too efficient at controlling multiple units at once" and
  propose judging fairness along perception, output, experience and knowledge,
  not speed alone
  ([Leveling the Playing Field, arXiv:1903.07008](https://arxiv.org/abs/1903.07008)).

### What transfers *(our inference)*

- ADR 0004 already counts actions as BAR's own gadget does, with windows of 1,
  10 and 60 seconds and the average, so bursts are limited too, where
  AlphaStar had one five-second window.
- The critics' remaining point applies to Reason8 as well: a bot that reads an
  entity list and gives orders by id loses nothing to mouse movement or
  misclicks. ADR 0004's third step, one point of attention that costs to move,
  is the answer to it, and the camera ablation (96% to 87%) is a warning that
  it will cost strength.
- AlphaStar's finding that a looser limit gave a weaker league is a reason to
  keep the limits on while learning by playing, as ADR 0004 already says.

## Team play

None of the StarCraft II work plays a team game. OpenAI Five is the closest:
five heroes of Dota 2 against five
([arXiv:1912.06680](https://arxiv.org/abs/1912.06680)).

- **One network, one copy per hero.** Each hero is played by a replica of the
  same network with its own memory; the inputs are nearly the same, since a
  team shares its sight, plus the hero being controlled; a small part of each
  replica's features is max-pooled across the five (section 3.1, appendix H).
- **Team spirit.** Each hero's reward is a blend of its own and the team's
  mean: (1 − τ) times its own plus τ times the mean, τ raised from 0.3 to 1.0
  during training, because individual rewards give less noisy gradients early
  on (appendix G).
- **Targets and places.** The target unit is chosen by attention over the
  units' embeddings, masked per action; a place is an offset on a 9 × 9 grid
  around the caster or the target unit (appendix F, Fig. 18).
- **Limits.** It acts every fourth frame (7.5 times a second) and reacts in
  167 to 267 ms, 217 ms on average (sections 1 and 4).
- **No human data** but the items heroes buy (appendix F), and 770 ± 50
  PFLOPs/s·days of compute over 10 months; a rerun from scratch took about a
  fifth of that (section 4).

What transfers *(our inference)*: Reason8 is one player of eight, playing with
seven other players, not seven copies of itself, so OpenAI Five's shared
weights apply to the bot's own builders (one network decides for each), and
its allies are part of the state, as ADR 0006 says. A place as an offset
around a unit is OpenAI Five's choice too. Team spirit is the answer to a
question Reason8 will meet in the second stage: rewarding a player for the
team's result alone is noisy, and a blend with what the player itself built is
the dense signal that section 5 asks for.

## Recommendations for Reason8's first neural policy

All of it is our inference from the sections above, not something a source
tested on a game like BAR.

```mermaid
flowchart LR
    vec["team's totals,<br/>builder, skill"]
    z["strategy z"]
    ents["units, features,<br/>metal spots near the builder"]
    torso["vector torso"]
    what["what"]
    ptr["target pointer"]
    place["anchor pointer<br/>+ cell + facing"]
    more["another order?<br/>(loop)"]

    vec --> torso
    z --> torso
    ents -- "per-entity MLP, pooled" --> torso
    torso --> what
    what --> ptr
    what --> place
    ents -. "keys" .-> ptr
    ents -. "keys" .-> place
    ptr --> more
    place --> more
```

**Inputs.** The decision table's vector for the builder's team (time, economy,
wind, units by type, build power, builder type, skill); the strategy `z`; and
as entities the 128 units and 64 features nearest the builder and all of the
map's metal spots, each with its type, side, place relative to the builder,
health, build progress, task and, for features and spots, metal and who holds
them. These are what the policy table's loader already pads (512 units and 256
features), cut shorter for speed. No map planes until the entities are shown
to miss something.

**Outputs.** In order: what (the trees' answers and wait, masked to what the
builder can do, as ADR 0007 masks); for a job, a pointer at a unit or feature,
for an extractor a pointer at a metal spot; for any other structure a pointer
at an anchor (the builder, a structure of the team, a spot) plus a cell of a
16×16 grid of 32 map units around it plus one of four facings; then whether
another order follows in the same batch, with the orders drawn so far as
input. A queued answer says whether the first order replaces what the builder
is doing or goes behind it; the rest queue.

**Network shape.** A two-layer MLP per entity (to 64 numbers), pooled by mean
and max per group; with the vector and `z` into a torso of two layers of 256;
heads as small MLPs, the pointers as dot products between a query from the
torso and the answer and a key per entity. No transformer over entities and no
recurrent memory at first: Unplugged's memoryless agent did better than its
LSTM one, and a memory adds the copycat risk of
[`builder-model-prior-work.md`](builder-model-prior-work.md#1-drift). With
those sizes the network has about half a million weights and a decision costs
a few million multiply-adds, well within a millisecond in plain C++ on one
core, as a data file the library evaluates itself
([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)).
A single attention layer from the builder over the entities is the first thing
to add if the pooled set loses too much; its cost grows with the entities, not
with their square.

**Per batch, not per order.** One decision per batch, as one step of ADR 0016
and one action of ADR 0004; the "another order" loop produces drags and runs
of reclaims, capped at 16 orders. Area jobs stay one order with a centre
feature and a radius class. Scoring: the first order of the batch as today,
plus how many orders and where.

**Strategy.** `z` = the first ten units of the opening (as AlphaStar's build
order, with the place of each relative to the start position), the team's
factories in order, and which roles the team had at minute 10 and 20 as
booleans. Drop the opening and the counts independently in training, as
AlphaStar's pseudocode does (kept with probability 0.8 and 0.5). In the game,
draw `z` from players of the same map and position. The places of the
opening's structures are not in `strategies.parquet` yet; the policy table has
them. Score held-out games with their own `z` and with drawn ones.

**Order of training methods.**

1. Behaviour cloning on all 2,991 games (and every new one), skill and `z` as
   inputs, the loss of each head only where it applies. Compare with the trees
   on held-out games, then in paired games.
2. Fine-tuning on the best players' games, once a measure of "best" in a team
   game exists.
3. A value head predicting the team's result and economy, trained with the
   cloning loss; then choosing among a few sampled orders by its value in the
   game, against the plain sample, in paired games.
4. Offline actor-critic with that value held fixed, only if 3 helps.
5. Online fine-tuning against BARb under the limits, with dense rewards
   (economy at fixed minutes, `z` pseudo-rewards) and a KL penalty towards the
   cloned policy; a league only if strategies collapse onto one, as
   TStarBot-X's did.

## What ADR 0006 leaves open, and what this proposes

ADR 0006 lists four points as "to be settled by trying". This doc proposes an
answer to each; none is recorded until the maintainer decides:

- **How a place is chosen**: a pointer at an anchor that exists plus a cell of
  a small grid around it, not a grid over the whole map.
- **The shape of the network**: per-entity MLP, pooled, pointer heads, no
  memory, about half a million weights.
- **How a strategy is summarised**: AlphaStar's `z` from `strategies.parquet`,
  dropped at random in training.
- **How often the policy is consulted**: once per batch, with a loop for the
  orders of the batch.

## Limits of this study

- Nothing here was trained or run; the sizes and costs for Reason8 are
  estimates from the sources' numbers and the policy table's measurements.
- The StarCraft II results are for 1v1 on a game with far more clicks per
  decision than BAR's builders; how they carry to a builder of an 8v8 team is
  not tested by any source.
- DI-star's small-scale result is read off a training plot, not stated as a
  number. mini-AlphaStar's 85% against level 1 is from its README.
- Unplugged's paper states neither its parameter count nor its hardware.

## Sources not read in full

- AlphaStar's Nature article was read in the preprint; its supplementary data
  in full.
- OpenAI Five, ROA-Star, RAISocketAI, Gym-µRTS, Liu et al. and the LLM papers
  were read for the questions above, not end to end.
- *Not read:* the code of DI-star and TStarBot-X beyond the files linked, the
  Lux AI competitions' solutions, and the AlphaStar blog posts and forum
  discussions of fairness.
