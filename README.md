<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="docs/assets/reason8-banner-dark.svg">
    <img alt="Reason8: Beyond All Reason, within reason."
         src="docs/assets/reason8-banner-light.svg" width="860">
  </picture>
</p>

# Reason8

An AI for
[Beyond All Reason](https://github.com/beyond-all-reason/Beyond-All-Reason)
(BAR) that learns to play team games from replays of human games.

## What it is for

BAR ships an AI, BARb, that plays from hand-written rules and tables. It is a
useful opponent, but it has no strategy to speak of, and it acts faster and on
more information than any person. Reason8 is meant to be a different kind of
opponent and teammate: a bot that challenges human players while playing under
the constraints they have, tries to win, and is interesting for the strategies
it uses. It is to be a player of its own, not BARb with a learned start.

It plays under human limits: only what its team can see, no more actions a
minute than a strong player takes, and as long to notice an idle unit as
people take ([ADR 0004](docs/decisions/0004-play-under-human-like-limits.md)).

It learns in two stages
([ADR 0005](docs/decisions/0005-start-from-human-replays-then-learn-by-playing.md)):
first it learns to predict players' orders from public replays, then it uses
the results of its own headless games to improve what it does. Success is
judged in games against stock BARb
([ADR 0003](docs/decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).

## Where it stands

Reason8 plays one position in an 8v8 game and commands its own army. Against
BARb at full strength it
[won 17 of 48 full games](docs/reference/evaluation.md#phase-3-against-stock-barb)
and lost one. The other 30 were draws after 45 minutes. The next goal is to
win half of them.

Two neural networks (models trained on examples of human play) give its
orders:

- **Builders and factories.** A network called the policy chooses the unit or
  structure to build and where, or a job such as repair or reclaim and its
  target
  ([ADR 0006](docs/decisions/0006-one-network-decides-building-and-the-army.md),
  [ADR 0007](docs/decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)).
  It reads the team's economy and single units, features and metal spots.
- **The army.** A second network, the army general, places the whole army on
  the map and decides when to push at an enemy start. The AI option
  `army_control=barb` gives the army back to BARb.

Our build of BARb's library evaluates the networks in the game and gives the
commands itself. The goal is to hold expansions and win with Reason8 in
control of both.

Start with the [player summary](docs/README.md) for what happens in a game,
[the evaluation](docs/reference/evaluation.md) for live results and
[the replay scores](docs/results.md) for how closely the model predicts
players' orders.

## How it works

```mermaid
flowchart LR
    replays[("human replays")]
    tables[("orders,<br/>as tables")]
    state[("game state")]
    table[("decision table")]
    model["model"]
    bot["Reason8 in a game"]
    eval["paired games<br/>against BARb"]
    own["learning from<br/>its own games"]

    replays -- "parse" --> tables
    replays -- "re-simulate headlessly" --> state
    tables --> table
    state --> table
    table -- "train" --> model
    model --> bot
    bot --> eval
    bot -.->|"next"| own
    own -.-> model
```

Replays
: A replay stores the players' commands, not the game. Replays of recent
  ranked 8v8 games on three maps are downloaded politely and parsed into
  tables of orders
  ([ADR 0009](docs/decisions/0009-choose-the-games-to-learn-from.md),
  [ADR 0011](docs/decisions/0011-parse-replays-into-tables.md)).

Game state
: Each replay is played again in the engine without graphics, and a widget
  writes down what the game looked like: resources, units, what each team
  could see
  ([ADR 0012](docs/decisions/0012-re-simulate-replays-headlessly-for-game-state.md)).

Decision table
: Every order a player gave a builder becomes a row: the state just before it,
  and the order as the answer
  ([ADR 0015](docs/decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)).
  Models are compared on games held out from training
  ([ADR 0016](docs/decisions/0016-evaluate-on-held-out-games.md)).

The bot
: Reason8 is a Skirmish AI built on BARb's library. Our build of the library
  evaluates the model in the game, computes its inputs from the live game, and
  holds the bot to the action budget
  ([ADR 0008](docs/decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)).

Evaluation
: Reason8 and stock BARb play headless games, every seed twice with the sides
  swapped. The comparison uses the metal value of completed units and
  structures still standing at 10:00 and 20:00
  ([`evaluation.md`](docs/reference/evaluation.md)).

## Playing against the bot

Once a version ships, its
[GitHub release](https://github.com/nineinchnick/reason8/releases) has a
ready-made AI folder for Linux and for Windows, with the trained models and
the steps to install it. A release works only with the engine version it
names.

To build it yourself, build the AI into a test copy of the game's data with
the same engine and game version as your BAR install. Then copy the folder
over by hand. The AI shows up in the lobby as `Reason8`, next to BARb.
`reason8 bot build` writes to the directory you specify and builds BARb's
library for Linux or, from WSL, Windows. After an engine update, build and
copy again.
[`workflows.md`](docs/reference/workflows.md#playing-a-lobby-game-with-the-bot)
has the commands.

The default build needs two models: the neural policy, which decides what
builders and factories do, and the army general, which commands the army. Both
are trained from players' data and are published only inside the archives of a
tagged release, never in this repo. `reason8 bot build` stops when either is
missing. To build without the general and let BARb command the army, pass
`--army-general none`.

## Getting started

You need [uv](https://docs.astral.sh/uv/getting-started/installation/); it
installs the right Python for you. Install `lua5.1` to run the widget tests
locally. CI installs it alongside `shfmt`.

```sh
git clone https://github.com/nineinchnick/reason8.git && cd reason8
uv sync                       # create .venv with all dependencies
uv run pre-commit install     # run the checks on every commit
uv run pytest                 # run the tests
uv run reason8 --help         # every command
```

Getting a first sample of data (into the git-ignored `data/`, or
`$REASON8_DATA_DIR`):

```sh
uv run reason8 download --limit 100   # match dumps, then 100 replays of the slice
tools/fetch-parser.sh                 # once: the pinned replay parser
uv run reason8 parse                  # data/replays -> data/tables
```

[`workflows.md`](docs/reference/workflows.md) shows the commands of each usual
task in order, from getting replays to
[shipping a new model](docs/reference/workflows.md#shipping-a-new-model), and
[`commands.md`](docs/reference/commands.md) lists every command.
[`AGENTS.md`](AGENTS.md) has the conventions for commits, docs and code, for
people and coding agents alike.

## Roadmap

The four phases have separate goals. We can test army control while checking
production because both draw on the same games and neither requires changing
the other model. Full games still decide whether the player can win. Lobby
polish stays parked.

The same two learning methods apply across the phases
([ADR 0005](docs/decisions/0005-start-from-human-replays-then-learn-by-playing.md)):

1. **Copy players (imitation).** Train a model to predict what players did in
   replays. This teaches human openings and unit choices, but only up to an
   average player's level and with no sense of what wins.
2. **Learn from the bot's own games (reinforcement learning).** Improve the
   model from outcomes of headless games it plays itself, whole or continued
   from a moment of one, using a value head (a network output estimating who
   is ahead). Move an area here as soon as copying players stops paying off.

### Phase 1: Match BARb's economy and stop collapsing past 10:00 *(completed)*

Goal
: Keep growing from 10:00 to 20:00 without starving builders behind BARb's
  army spam, leaving factories idle, overflowing metal storage or losing
  builders on the way to expansions.

Key work
: Fixed the C++ execution bottlenecks (command governor priority and refill
  math, builder/commander retreat under fire, factory repeat/idle delays),
  closed train/play input mismatches (radar blips, dying units, extractors),
  and applied Stage 2 outcome- and action-weighted fine-tuning with a 0.05
  forward KL anchor on top of the attention policy.

Exit gate (20 games on Supreme Isthmus with default options)
: Passed the
  [economy, storage and fighter production checks](docs/reference/evaluation.md#the-phase-1-policy-against-barb).

### Phase 2: Supply the army across all three maps *(completed)*

Goal
: Give the player enough units to fight on Supreme Isthmus, All That Glitters
  and Rosetta, including the sea and front positions.

Exit gate (one build, default limits, balanced starts against stock BARb)
: - At 10:00, the metal cost of finished units and buildings still standing is
    at least **95%** of BARb's.
  - By 20:00, factories have finished combat units worth at least **85%** of
    BARb's combat production in metal. Units lost in combat still count.
  - Pass all live action limits with no individual decision over 50 ms. Record
    how readily a test can distinguish the player's openings from human ones.

Read the
[results by map and faction](docs/reference/evaluation.md#phase-2-production).
The thresholds apply to combined totals. A good total can hide a late army or
a front that lost its extractors.

### Phase 3: Command the army and win full games *(current)*

Goal
: Replace BARb's military manager. Learn when the player starts an attack,
  reinforces, protects an expansion or pulls back. Test the consequences in
  games, starting with what happens after a group reaches the enemy. The
  experimental threat responder stays off by default.

Milestones (commander victory, default limits, all three maps)
: - Win at least **50%** against `BARbLimited` over at least 40 games, with
    the lower end of the 95% confidence interval above 40%. *Passed* by the
    general that places the whole army
    ([results](docs/reference/evaluation.md#phase-3-against-barblimited)).
  - Win at least **35%** against stock BARb. *Passed*, exactly on the line, by
    a general that also decides when to push: 17 of 48 starts
    ([results](docs/reference/evaluation.md#phase-3-against-stock-barb)).
  - Count every start in both milestones, including games stopped at the time
    limit.

Exit gate (BARb's military manager off, default limits, all three maps)
: - Win at least **50%** of starts against stock BARb.
  - Against `BARbLimited`, which is BARb under the same human-like limits,
    match or beat its share of combat value destroyed and lose no more
    extractors per threat than it does. Check both in `eval fights` and in 8v8
    mid-game branches: real games between AIs, continued from a chosen moment
    ([ADR 0019](docs/decisions/0019-check-fixed-situations-with-scripted-scenarios.md)).

### Phase 4: Human-like lobby play, team coordination and upkeep

Goal
: Play convincingly alongside and against human players in real 8v8 lobbies.

Key work
: Tune action-budget priority and reaction realism, answer teammate pings and
  coordinate raids/unit sharing, and run automated periodic retraining after
  major balance patches.

Exit gate
: - Finished-build human-likeness classifier **≤ 60% accuracy** (near the 50%
    indistinguishable mark).
  - Measurable positive effect of team ping responses in 8v8 games.
  - One automated end-to-end post-patch retrain verified.

### Parked until earlier phases pass

To avoid spending compute and engineering time on polish while core play is
below BARb parity, the following stay parked until their phase is active:
extra team-coordination rules (pings beyond what exists, sharing non-builder
units), bulk re-simulation of thousands more replays while existing format-8
data is under-used, chasing small (< 2 point) offline replay-accuracy gains
without an in-game hypothesis, and pure-imitation army tweaks.

PvE modes (Scavengers, Raptors) and free-for-all games remain out of scope.
See [the player summary](docs/README.md) and
[current measurements](docs/reference/evaluation.md).

## Read more

- [`docs/README.md`](docs/README.md): a map of the docs and a reading order.
- [`docs/decisions/`](docs/decisions/README.md): what is decided and why.
- [`docs/reference/`](docs/reference/): how things work and how to run them.
- [`docs/research/`](docs/research/): the measurements behind the decisions.

Related work: BARb is built on
[CircuitAI](https://github.com/rlcevg/CircuitAI);
[Apex](https://github.com/apexearth/bar-ai) is a BARb fork with small neural
nets trained on AI-vs-AI games; AlphaStar learned StarCraft II from human
replays first. [`related-work.md`](docs/research/related-work.md) compares
Apex with Reason8, and
[`replay-learning.md`](docs/research/replay-learning.md) what AlphaStar and
the work after it teach.

## Being a good citizen

- Replays are downloaded politely, one at a time, about one a second, and
  never twice: BAR's storage is community-funded. `reason8 download` stops
  when the server answers 429 or 503. Ask BAR's maintainers before bulk
  downloads or publishing derived datasets.
- Replays hold player names, which are personal data: raw replays and the
  tables made from them are never published.
- BAR repos have an AI usage policy (`AI_POLICY.md`); follow it if
  contributing upstream.

## Layout

```
reason8/              # the Python package and the `reason8` command (cli.py)
  data/               #   match dumps and the slice, downloads, the S3 bucket, sync
  replays/            #   reading .sdfz files, parsing them into tables, reading the tables
  game/               #   game versions and balance patches, map metadata, positions
  headless/           #   headless engine runs, the state export widget, start scripts
  cloud/              #   re-simulating replays on spot instances
  openings/           #   openings, first contact, the opening dataset
  context/            #   the decision table and what the state adds
  models/             #   counting baselines and how models are scored
  policy/             #   the neural policy: its samples, network, training, scores
  army/               #   the army's tables, samples and models
  workflow/           #   planning and running a whole build, step by step
  jobs/               #   the job queue across the development machines
  bot/                #   building and checking the Reason8 AI
  evaluation/         #   paired games between the AIs and their comparison
  analysis/           #   measurements behind the research docs
ai/Reason8/           # the AI's files on top of BARb's (AngelScript, Lua, JSON)
ai/native/            # our changes to BARb's library (C++)
tools/                # the replay parser's download, release archives, training of the army general
tests/                # mirrors reason8/; fixtures/ holds an anonymised replay
notebooks/            # exploration of the match dumps
docs/                 # decisions, reference and research; see docs/README.md
data/                 # local data, git-ignored
```

## License

GPL-2.0-or-later, the same as Beyond All Reason's code: you can use it under
version 2 of the GNU General Public License or any later version. The licence
text is in [LICENSE](LICENSE); see
[ADR 0002](docs/decisions/0002-license-the-project-gpl-2-0-or-later.md).
