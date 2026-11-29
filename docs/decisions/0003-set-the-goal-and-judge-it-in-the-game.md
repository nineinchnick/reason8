# 0003. Set the goal: a challenging player of its own, judged in the game

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Beyond All Reason ships an AI, BARb, that plays from hand-written rules and
tables ([`barb.md`](../research/barb.md)). It is a useful opponent for
practice, but it has no strategy to speak of, and it acts faster and on more
information than a person can. Hundreds of thousands of public replays of
human games exist, with every decision of every player in them
([`dataset.md`](../reference/dataset.md)).

How well a model predicts what players did in held-out replays is quick to
measure, but it is not how well the bot plays. The whole-game model predicts
61.8% of players' next orders against 56.9% for the model of the openings, and
the bot playing it built less, not more: 83% of stock BARb's metal value at
10:00 against 91% ([`whole-game-model.md`](../research/whole-game-model.md),
[`evaluation.md`](../reference/evaluation.md#the-models-bot-with-and-without-the-limits)).

Measures in the game are noisy and games are costly. Apex, a BARb fork, found
that telling a 10% change in game score apart takes about 1,100 paired games,
against 28 pairs for the metal produced by minute 16
([`related-work.md`](../research/related-work.md)). Our A/A test, stock BARb
against itself in paired 8v8 games, found that 3 seeds find a 10% difference
in built metal and up to 11 in energy income and units
([`evaluation.md`](../reference/evaluation.md#the-aa-test)). An 8v8 game of 20
minutes takes about six minutes of a core and 6 GB of RAM
([ADR 0013](0013-re-simulate-in-bulk-on-spot-instances.md)).

## Decision

Reason8 is a bot for Beyond All Reason team games that challenges human
players while playing under the constraints they have
([ADR 0004](0004-play-under-human-like-limits.md)), tries to win, and is
interesting for the strategies it uses. It is a player of its own, not BARb
with a learned start. Team games come first; PvE modes and free-for-all games
are out of scope for now
([ADR 0006](0006-one-policy-decides-what-where-and-on-what.md)).

Whether it succeeds is judged in the game, against stock BARb, in paired
headless games: every seed played twice with the sides swapped, so that each
team is compared with the opponent's team on the same start position.

- **Economy at fixed minutes** decides between versions of the bot: the value
  of what each team has built and its metal and energy income, at the same
  game time for both, today at 10:00, 15:00 and 20:00. Measured at each team's
  first contact instead, a bot that meets the enemy later is measured later
  and looks stronger than it is. A comparison is 10 to 30 seeds, which the A/A
  test shows to be enough for a 10% difference.
- **Win rate** is the goal measure. It needs whole games and many more of
  them, so it is reported when the bot plays games to the end, and it is what
  learning by playing optimises
  ([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)).
- **Human-likeness**: a classifier trained on what the bot builds and on what
  players at the same position build should do no better than chance on games
  it has not seen. It compares what gets built, not the orders given, because
  people queue orders ahead to save attention.

With the human-like limits on, the fair opponent is BARb under the same limits
(`BARbLimited`); with the limits off, stock BARb shows what the decisions
alone are worth.

Prediction of players' orders on held-out replays is a development measure
([ADR 0016](0016-evaluate-on-held-out-games.md)): it compares models quickly
and picks those worth playing, but it is not the goal.

## Consequences

- Every model that is a candidate for the bot is played in the game, not only
  scored on replays; the paired games and their report
  ([`evaluation.md`](../reference/evaluation.md)) are the harness.
- Each game is checked from its engine log and replay before its result is
  used, because a broken AI leaves its team standing still while the game runs
  on.
- Today the bot does not meet the measures: it has built 85% of stock BARb's
  metal value at 10:00 and 37% at 20:00 with the limits off
  ([`evaluation.md`](../reference/evaluation.md#the-bots-own-commands)), and
  when it played human openings a classifier still told its builds from human
  ones 84 to 92% of the time; the model's games have not been classified yet.
- Games are only played on Supreme Isthmus so far; other maps test how far the
  bot carries.
- Revisit when win rate can be measured cheaply enough to decide on, or when
  economy at fixed minutes stops telling better bots from worse.
