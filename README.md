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
first it learns to predict players' orders from public replays. The next
method uses the results of its own headless games to improve what it does.
Success is judged in games against stock BARb
([ADR 0003](docs/decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).

## Where it stands

Reason8 plays one position in an 8v8 game. One neural network, the policy,
decides what each idle builder and factory does next. It chooses the unit or
structure to build and where, or a job such as repair or reclaim and its
target
([ADR 0006](docs/decisions/0006-one-network-decides-building-and-the-army.md),
[ADR 0007](docs/decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)).
It reads the team's economy and single units, features and metal spots. Our
build of BARb's library evaluates it and gives the commands itself; BARb still
controls the army.

Over whole human games held out from training, the shipped policy
(`neural_policy_v4_attention_stage2_opt1_v4`) predicts 68.2% of players' next
orders — 0.6 points below its imitation-only starting checkpoint (68.8%)
because outcome- and action-weighted fine-tuning steers it toward winning
build paths rather than average replay clicks. In the 20-game confirmation
against stock BARb under the default options (human-like limits on, 16-order
batch cap), Reason8 cleared all four Phase 1 exit gates: **102.1%** of BARb's
built metal at 10:00, **124.4%** at 20:00 (with 98.4% at 5:00 and 114.9% at
15:00), **7.53%** metal full-storage time in minutes 15–20, and **85.2%** of
BARb's fighter metal made at 20:00 (fighter K/D 1.39). Start with
[`docs/README.md`](docs/README.md) for a plain-English summary of how it plays
and what holds Phase 2 back; [`results.md`](docs/results.md) holds the replay
scores and
[`evaluation.md`](docs/reference/evaluation.md#the-shipped-policy-against-barb)
is the single source of truth for in-game numbers.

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

Build the AI into a test copy of the game's data with the same engine and game
version as your BAR install. Then copy the folder over by hand. The AI shows
up in the lobby as `Reason8`, next to BARb. `reason8 bot build` writes to the
directory you specify and builds BARb's library for Linux or, from WSL,
Windows. After an engine update, build and copy again.
[`workflows.md`](docs/reference/workflows.md#playing-a-lobby-game-with-the-bot)
has the commands.

Building a bot that plays needs the neural policy's file, the model that
decides the bot's orders. It is trained from players' data and is not
published, so a playing bot cannot be built from this repo alone:
`reason8 bot build` stops without it.

## Getting started

You need [uv](https://docs.astral.sh/uv/getting-started/installation/); it
installs the right Python for you.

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

[`AGENTS.md`](AGENTS.md) has the conventions for commits, docs and code, for
people and coding agents alike. [`commands.md`](docs/reference/commands.md)
lists every command, and [`workflows.md`](docs/reference/workflows.md) shows
the commands of each usual task in order.

## Roadmap

Work moves through four sequential phases with explicit **exit gates**. Each
phase has a clear goal in BAR terms and measurable numbers that decide when it
is done; features from later phases stay parked until the current gate passes.

The same two learning methods apply across the phases
([ADR 0005](docs/decisions/0005-start-from-human-replays-then-learn-by-playing.md)):

1. **Copy players (imitation).** Train a model to predict what players did in
   replays. This teaches human openings and unit choices, but only up to an
   average player's level and with no sense of what wins.
2. **Learn from the bot's own games (reinforcement learning).** Improve the
   model from outcomes of headless games and scenarios it plays itself, using
   a value head (a network output estimating who is ahead). Move an area here
   as soon as copying players stops paying off.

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

Exit gate (default options, 20 interleaved games on Supreme Isthmus)
: - Built metal **≥ 95% of stock BARb at 10:00** and **≥ 85% at 20:00** —
    **passed at 102.1% / 124.4%** (95% intervals 97.2%–107.2% and
    103.4%–149.6%).
  - Metal full-storage time **< 10%** in minutes 15–20 — **passed at 7.53%**.
  - Fighter metal built **≥ 85% of BARb's** at 20:00 — **passed at 85.2%**
    (standing fighters 97.2%, fighter K/D 1.39).

### Phase 2: Win full games across all three maps *(current)*

Goal
: Close out full games to victory against `BARbLimited` and stock BARb on
  Supreme Isthmus, All That Glitters and Rosetta — not just survive to 20:30.

Key work
: Add full-game win-rate mode to the evaluation harness (removing
  `deathmode=neverend` with a 45–60 minute cap), evaluate on all three maps
  including sea starts, fix >50 ms frame stalls in the native library, prune
  hand-written override rules that fight the policy, and measure
  human-likeness on the neural policy.

Exit gate (full games to win/loss, default options, all three maps)
: - **≥ 50% win rate vs `BARbLimited`** (at least 40 games, 95% lower bound
    above 40%).
  - **≥ 35% win rate vs stock BARb**.
  - Zero bot-side decision stalls above 50 ms.
  - Human-likeness score measured and recorded in
    [`evaluation.md`](docs/reference/evaluation.md).

### Phase 3: Own army control and learning from the bot's own games

Goal
: Turn off BARb's military manager so Reason8 commands its own army, holds its
  expansions, and improves from its own games rather than pure imitation.

Key work
: Add a value head estimating win probability / economy lead, apply
  outcome-weighted or advantage-weighted updates anchored to human play, and
  train army decisions in fast scripted scenarios and full games where combat
  trades and survival give direct feedback.

Exit gate (BARb military manager off, default options, all three maps)
: - **≥ 50% win rate vs stock BARb** under human-like limits.
  - Fight exchange share and extractors lost per threat **at least as good as
    BARb's** in `eval fights` and scripted scenarios.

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
Current measurements live in [`docs/README.md`](docs/README.md) and
[`evaluation.md`](docs/reference/evaluation.md).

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
  bot/                #   building and checking the Reason8 AI
  evaluation/         #   paired games between the AIs and their comparison
  analysis/           #   measurements behind the research docs
ai/Reason8/           # the AI's files on top of BARb's (AngelScript, Lua, JSON)
ai/native/            # our changes to BARb's library (C++)
tools/                # fetch-parser.sh: the pinned sdfz-demo-parser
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
