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
10:00 against 91% for the openings' model with BARb taking over at first
contact
([`whole-game-model.md`](../research/whole-game-model.md#the-models-bot-with-and-without-the-limits)).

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
([ADR 0006](0006-one-network-decides-building-and-the-army.md)).

Whether it succeeds is judged in the game, against stock BARb, in headless
games: every seed played twice with the sides swapped, so that each AI plays
every start position with each faction. The games are not pairs: neither BARb
nor the bot plays a seed the same way twice, so every game is an independent
draw and two runs are compared by their games' means.

- **Economy at fixed minutes** decides between versions of the bot: the metal
  value of what the bot's teams have built against BARb's in the same game at
  10:00 and at 20:00, measured at the same game time for both. A change must
  not be worse at either. At 10:00 alone a bot can look close to BARb and
  still lose what it built: the policy on whole games had 87% of BARb's built
  metal at 10:00 and 49% at 20:00 (and 37% in an earlier run), and its own
  built metal fell after 15:00. Measured at each team's first contact instead,
  a bot that meets the enemy later is measured later and looks stronger than
  it is. Built metal at 15:00 and the incomes are reported for information.
  The games part further with time: between two versions of the bot at 20:00
  even 40 games find only a ratio of 1.25, so 20:00 mostly catches a change
  that makes the late game worse.
- **Fights at threats** decide, with built metal at 10:00 and 20:00, between
  versions of the bot's army: the share of the value destroyed at its threats
  that was the enemy's, and the value and extractors it lost per threat. The
  army that came to its threats shows that an army change acts.
- **A comparison** is 20 games a run: 10 seeds, each played from both sides,
  to 20:30. That finds a ratio of 1.10 in built metal at 10:00 and 10% to 20%
  in the fights. The run without the change is played in the same batch as the
  run with it.
- **A candidate model is trained at least twice**, from different seeds, and
  each training is played as a run of its own. Trainings of one recipe that
  score the same on held-out replays play as far apart as the changes being
  measured, so one training says little about the recipe. The training that is
  shipped is the one that played best, confirmed against the bot before it on
  game seeds it was not chosen on: the best of several runs on one batch owes
  part of its lead to chance. The policy the bot plays,
  `neural_policy_v4_attention_seed1`, was shipped without a second training
  and against runs of the bot before it played the day before, not in the same
  batch: the maintainer's call on 2026-12-08, because its one training was
  ahead at every minute judged in both setups and 1.8 points ahead on the
  held-out test replays. The trainings of seeds 0 and 2 are played with it in
  one batch afterwards, as the check this rule asks for.
- **Win rate** is the goal measure. It needs whole games and many more of
  them, so it is reported when the bot plays games to the end, and it is what
  learning by playing optimises
  ([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)).
- **Human-likeness**: a classifier trained on what the bot builds and on what
  players at the same position build should do no better than chance on games
  it has not seen. It compares what gets built, not the orders given, because
  people queue orders ahead to save attention.

A change is compared against stock BARb in two setups, and the shares of one
are not comparable with the other's. With the human-like limits off and one
order a decision, the games show what the decisions alone are worth. With the
bot's default options, the limits on and several orders a decision, they show
the bot as a player in the lobby meets it. Under the limits, the opponent that
shows what the limits cost is BARb under the same limits (`BARbLimited`).

Prediction of players' orders on held-out replays is a development measure
([ADR 0016](0016-evaluate-on-held-out-games.md)): it compares models quickly
and picks those worth playing, but it is not the goal.

## Consequences

- Every model that is a candidate for the bot is played in the game, not only
  scored on replays; the paired games and their report
  ([`evaluation.md`](../reference/evaluation.md)) are the harness.
- Fixed situations (a raid, a push, the commander in danger) are checked with
  scripted scenarios next to the comparison
  ([ADR 0019](0019-check-fixed-situations-with-scripted-scenarios.md)); they
  do not decide.
- Each game is checked from its engine log and replay before its result is
  used, because a broken AI leaves its team standing still while the game runs
  on.
- Today the bot does not meet the measures; its current numbers are in
  [`evaluation.md`](../reference/evaluation.md), and the classifier has not
  been run on the games of the model's bot.
- Comparisons are played on Supreme Isthmus; All That Glitters and Rosetta
  were played once, to see how far the bot carries
  ([`policy-on-whole-games.md`](../research/policy-on-whole-games.md)).
- Two runs of 10 games of the same build ended 18 points apart in built metal
  at 20:00, as far apart as any army change measured; `reason8 eval fights`
  compares two runs, and a run against its repeat is the null test
  ([`measuring-fights.md`](../research/measuring-fights.md)).
- Three trainings of the policy on whole games, alike but for the seed, scored
  67.1% to 67.2% on held-out replays and built ×0.92, ×1.03 and ×1.07 of the
  metal of the policy before them at 10:00; on fresh game seeds and two more
  maps the order of the best two turned round
  ([`policy-on-whole-games.md`](../research/policy-on-whole-games.md)).
- Revisit when win rate can be measured cheaply enough to decide on, or when
  economy at fixed minutes stops telling better bots from worse.
