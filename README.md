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
first it is trained to predict what players did in hundreds of thousands of
public replays, which gives it human strategies; then it is to improve from
its own headless games, so that it prefers what wins. Success is judged in the
game, against stock BARb, not by how well it predicts replays
([ADR 0003](docs/decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).

## Where it stands

An early version plays whole 8v8 games. A neural policy decides, for each of
its builders that has nothing to do, what it does next, where and on what: a
unit or building to make and its place, or a job such as repair or reclaim and
its target
([ADR 0006](docs/decisions/0006-one-network-decides-building-and-the-army.md),
[ADR 0007](docs/decisions/0007-play-trees-that-decide-each-builders-next-order.md)).
It reads the team's economy and single units, features and metal spots. Our
build of BARb's library evaluates it and gives the commands itself; BARb still
controls the army.

The honest numbers:

- On held-out human games the policy the bot plays predicts 67.1% of players'
  next orders over whole games, the gradient-boosted trees it replaced 65.2%;
  over the first 20 minutes the trees get 61.8% against 50.8% for the best
  counting baseline ([`results.md`](docs/results.md)). The bot no longer plays
  the trees.
- That does not make a good player. In paired games against stock BARb on
  Supreme Isthmus, with the human-like limits off and its orders carried out
  as a player's, the first policy has built 100% of BARb's metal value at
  10:00 and 56% at 20:00, where the trees built 96% and 44%
  ([`evaluation.md`](docs/reference/evaluation.md#orders-carried-out-as-a-players)).
  Its front positions fall once BARb's army comes, and its army, BARb's to
  command, stays at home.
- Whether what it builds looks human, the classifier of
  [ADR 0003](docs/decisions/0003-set-the-goal-and-judge-it-in-the-game.md),
  has not been measured on the model's games.
- Under the limits it keeps every window of a strong player's action budget
  and loses no command
  ([`command-governor.md`](docs/research/command-governor.md)).

With batches of several orders a decision the policy builds long rows of wind
turbines, metal makers and dragon's teeth
([`evaluation.md`](docs/reference/evaluation.md#orders-carried-out-as-a-players)).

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
: Reason8 and stock BARb play paired headless games, every seed twice with the
  sides swapped, and their economy is compared at fixed minutes
  ([`evaluation.md`](docs/reference/evaluation.md)).

## Playing against the bot

You build the AI on your machine and copy it into your BAR install; it then
shows up in the lobby as the skirmish AI `Reason8`, next to BARb. Our tools
never write into the real install: `reason8 bot build` builds the AI, with our
build of BARb's library (Linux, or Windows from WSL), into a test copy of the
game's data with the same engine and game version, and you copy the folder
over by hand. After an engine update, build and copy again.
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
the commands of each usual task in order. What is being worked on is in the
[issues](../../issues).

## Roadmap

The work is in three areas of play. They are not steps: each is worked on when
it is what holds the bot back, and the same two methods apply to all of them.

The methods
([ADR 0005](docs/decisions/0005-start-from-human-replays-then-learn-by-playing.md)):

1. **Copy players.** A model is trained to predict what players did in
   replays. This gives human strategies, but only as good as the average
   player, and with no sense of what wins.
2. **Learn from the bot's own games.** The model is improved from the outcomes
   of headless games it plays itself, under the same limits. An area moves to
   this method when copying players is not enough.

The areas:

Building: what to build, where, and on what to work
: *Goal:* an economy at least as large as stock BARb's at 10:00 and 20:00.
  *Now:* a network trained by copying players decides every builder's and
  factory's order; it is level with BARb early and behind later.

The army: react to the enemy and win fights
: *Goal:* the bot keeps what it builds and holds its expansions against stock
  BARb. *Now:* BARb's own code commands the army. A model that copies players'
  answers to threats loses more than BARb's army does, so this area is moving
  to learning from the bot's own games.

The map and the team
: *Goal:* choosing which areas to hold, and playing with teammates: answering
  help requests, joining raids, following the captain. *Now:* not started,
  apart from sharing builders with teammates and map pings.

One network is to decide all of it, with a part of its own for each area
([ADR 0006](docs/decisions/0006-one-network-decides-building-and-the-army.md)).
The measures and the current numbers are in
[`evaluation.md`](docs/reference/evaluation.md).

PvE modes (Scavengers, Raptors) and free-for-all games are out of scope for
now.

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
  models/             #   counting baselines, the builders' trees, their evaluation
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
